"""Nautilus paper-trading strategy (plan T3 / §4.3).

Ports ``sim_nautilus.strategy.SignalBracketStrategy`` but, for the T3 vertical slice, submits
plain MARKET orders driven by the *same* ``decide_action`` logic the recording backend uses
(§9.4 comparability) — no bespoke accounting. Sizing comes from
``core.risk.sizing.size_with_capacity`` + ``floor_to_step``; fills are bridged to ube
``LedgerEvent``s (the ``EventLedger`` is the single source of truth, §4.6).

Risk exits (TP/SL/ATR/trailing/chandelier/time) fire from the same
``core.risk.exits`` pure functions as the backtest (§4.7 §9.4): "touched" exits fill
at the exit's own level price (optimistic, zero slippage), "close"-triggered and
time exits fill at the bar close; the slice otherwise exits on the signal
(``exit_reason="signal"``).
"""

from __future__ import annotations

from typing import Any, cast

import numpy as np
from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.model.objects import Price, Quantity
from nautilus_trader.trading.strategy import Strategy

from ube.core.cost import fill_cost, slipped_price
from ube.core.data import MarketData
from ube.core.errors import DataShapeError
from ube.core.execution import ExecutionTiming, first_risk_check_bar
from ube.core.ledger import EventType, LedgerEvent
from ube.core.risk.aux import atr_from_aux, resolve_vol_for_sizing
from ube.core.risk.exits import (
    ATRStop,
    ChandelierExit,
    Exit,
    TimeExit,
    TouchedLevel,
    TrailingStop,
    exit_atr_config,
    exit_level,
    exit_triggered,
    first_reached_exit,
    level_in_force_at_open,
    open_precedence_exit,
    scale_out_fraction,
    touched_fill_price,
)
from ube.core.risk.sizing import floor_to_step, size_with_capacity
from ube.papertrading.core import decide_action
from ube.papertrading.state import ExitSeed

from .bridge import (
    cash_movement_event,
    commission_event,
    fill_event,
    position_change_event,
)
from .runtime import get_ready_event
from .signals import SIGNAL_REGISTRY


class UbePaperConfig(StrategyConfig):  # type: ignore[misc]
    """Configuration for :class:`UbePaperStrategy`."""

    instrument_id: str = ""
    bar_type: str = ""
    sizing: Any = None  # ube SizeModel (frozen)
    cost_model: Any = None  # ube CostModel | None
    no_short: bool = False
    on_opposite_signal: str = "reverse"
    balance: float = 0.0
    leverage: float = 1.0
    multiplier: float = 1.0
    exits: tuple[Any, ...] = ()
    funding_rate: float = 0.0
    borrow_rate: float = 0.0
    funding_interval_ns: int = 0
    open_position: Any = None
    exit_seed: Any = None  # ube ExitSeed — seeds trailing/ATR exits on resume (issue C)
    bar_period_ns: int = 0  # median bar period for seeding synthetic timestamps (issue 1)
    last_funding_ns: int | None = None  # persisted funding clock (issue 2)
    aux_data: dict[str, Any] | None = None  # PaperState.aux_data — ATR/vol series (§5.2)
    window_bars: int = 0  # bars in this step's window; precomputed aux arrays align to it (§5.2)
    #: §6.1 execution timing. ``same_close`` acts on the bar that carries the signal;
    #: ``next_open`` / ``next_close`` act one bar later, filling at that bar's open / close.
    execution_timing: str = "next_open"
    #: Bars between the decision bar and the bar the strategy acts on (0 or 1).
    decision_bar_offset: int = 0
    #: A decision taken on the previous step's final bar, waiting for this step's first
    #: bar to execute it (§6.1). Persisted in ``PaperState.pending_decision`` so a live
    #: poll that delivers one new bar at a time never drops the decision.
    pending_decision: dict[str, Any] | None = None


class UbePaperStrategy(Strategy):  # type: ignore[misc]
    """Submits MARKET orders from the per-bar ``decide_action`` and bridges fills."""

    def __init__(self, config: UbePaperConfig) -> None:
        super().__init__(config)
        self._instrument: Instrument | None = None
        # The Nautilus ``InstrumentId`` is venue-qualified (e.g. ``BTC-USDT.SIM``); it is used
        # only for cache/venue lookups. The ube ``EventLedger`` is keyed by the **canonical
        # bare symbol** (``BTC-USDT``) — the same id every other ube path uses — so we tag
        # every ``LedgerEvent`` with ``_iid`` (bare). Mismatching the two was the bug that
        # made ``trades``/``trade_table`` raise "instrument_id has no Instrument entry".
        self._venue_iid = config.instrument_id
        self._iid = InstrumentId.from_str(config.instrument_id).symbol.value
        self._bar_type = BarType.from_str(config.bar_type) if config.bar_type else None
        # Bars are published to the sandbox with live-clock timestamps (so the sandbox's
        # own execution clock advances past the read-only live order timestamps and matches
        # each order to its own bar — we cannot override the order clock in nautilus 1.221).
        # The ube ledger must stay on the *historical* (test-clock) timeline, so every
        # ``LedgerEvent`` is tagged with the historical ts looked up from ``SIGNAL_REGISTRY``
        # (keyed by the bar's live ts). ``_hist_ts`` is that historical ts for the bar
        # currently being processed.
        self._hist_ts = 0
        #: Previous bar's historical ts — the decision bar for next_open/next_close.
        self._prev_hist_ts: int = 0
        self._execution_timing = str(getattr(config, "execution_timing", "next_open"))
        self._decision_offset = int(getattr(config, "decision_bar_offset", 0) or 0)
        #: §6.1 decision carried from the previous bar. ``next_*`` executes it on the
        #: following bar, which may arrive in a later ``step`` call, so it is persisted in
        #: ``PaperState.pending_decision`` between calls.
        self._pending: dict[str, Any] | None = (
            dict(config.pending_decision) if config.pending_decision else None
        )
        #: Per-order fill-price overrides for the open leg (next_open fills at the bar's
        #: open; the sandbox would otherwise book the bar close).
        self._open_prices: dict[Any, float] = {}
        # Fill-bar ts override for an open whose sandbox fill lands a bar after it was
        # priced (the deferred reverse leg). Keyed by client order id, popped on fill.
        self._open_hist_ts: dict[Any, int] = {}
        self._sim_side = config.open_position.side if config.open_position else 0
        self._sim_qty = float(config.open_position.quantity) if config.open_position else 0.0
        # Qty of the most recent ``_submit_open`` order — used as a fallback for close
        # qty when ``_sim_qty`` is stale (fill lag on async reversals, §9.6).
        self._pending_open_qty: float = self._sim_qty
        self._last_close: float | None = None
        self._entry_order_ids: set[Any] = set()
        self._close_order_ids: set[Any] = set()
        self._events: list[LedgerEvent] = []
        self._quote = "USDT"
        self._leverage = float(getattr(config, "leverage", 1.0) or 1.0)
        self._multiplier = float(getattr(config, "multiplier", 1.0) or 1.0)
        self._overrides: dict[str, Any] = dict(getattr(config, "overrides", None) or {})
        self._exits: tuple[Exit, ...] = tuple(getattr(config, "exits", ()))
        self._funding_rate = float(getattr(config, "funding_rate", 0.0) or 0.0)
        self._borrow_rate = float(getattr(config, "borrow_rate", 0.0) or 0.0)
        self._funding_interval_ns = int(getattr(config, "funding_interval_ns", 0) or 0)
        # In-flight close cash legs (§4.6). A close order submitted against bar *N*
        # fills on bar *N+1* (one-bar sandbox fill lag), so between submission and fill
        # the journal still carries the closed position's ENTRY cash leg (e.g.
        # ``+notional`` for an opened short). Sizing an opposite entry in that window
        # against ``_current_balance`` would double-count the notional — the observed
        # ~11x-sized positions on a risk-exit flip (and the "capital must be
        # non-negative" crash for a long->short flip). The anticipated close cash leg is
        # reserved here (keyed by order id) so ``_current_balance`` reflects post-close
        # equity, and released the moment the close fill books the real leg in
        # ``on_order_filled``. Covers same-bar signal reversals *and* cross-bar flips
        # following a risk exit (a unified replacement for the old same-bar-only
        # ``_pending_credit``).
        self._inflight_close_legs: dict[Any, float] = {}
        # A risk exit that triggered before its entry fill landed (the sandbox delivers
        # the open fill one bar after submission). Stashed as
        # ``(exit_reason, fraction, level_price)`` and applied the moment that fill
        # arrives, so the exit still books on the bar that triggered it instead of being
        # silently dropped and re-evaluated on a later bar.
        # (reason, fraction, execution price, trigger ts) of a risk exit detected while
        # the entry order is still in flight; applied once its fill lands.
        self._pending_risk_exit: tuple[str, float, float, int] | None = None
        # A signal close/reverse decided on a bar whose entry fill is still in flight
        # (the sandbox lags the open by one bar). The close and the flip's open both
        # execute at that bar's open, but the entry must book first so the ledger stays
        # causal. Stashed here and applied in ``on_order_filled`` when the entry lands:
        # ``{"desired": int, "price": float, "ts": int, "gap_reason": str | None}``.
        self._pending_reverse: dict[str, Any] | None = None
        # Bar history for exit level computation (vectorized, §8). Stored as
        # raw Bar objects to rebuild MarketData for exit_triggered.
        self._bars: list[Bar] = []
        # Synthetic resume-seed bars at the front of _bars (issue 1/issue C). Precomputed
        # aux arrays align to the step window, not to these — _resolve_exit_atr pads them.
        self._n_seed_bars: int = 0
        # For resumed positions, entry bar is 0 relative to the new slice's bar buffer;
        # trailing exits will be approximate until enough bars accumulate. For full
        # fidelity, PaperState would need to persist the bar history (Point 9).
        self._entry_bar: int | None = 0 if config.open_position else None
        self._entry_price: float | None = (
            float(config.open_position.entry_price) if config.open_position else None
        )
        # Aux data for ATR-based exits (from PaperState.aux_data, backtest parity §5.2).
        # The engine must consume the *same* aux ATR series as the vectorbt/backtrader
        # backends (``atr_from_aux`` over the full aux MarketData, timestamp-aligned), not
        # an ATR re-derived from the strategy's short incremental bar history — otherwise
        # the same config/aux produces different ATR-stop levels per engine (cross-engine
        # ledger parity).
        self._aux_data: dict[str, Any] = dict(config.aux_data or {})
        # Length of this step's data window — precomputed aux arrays must match it (§5.2).
        self._window_bars: int = int(getattr(config, "window_bars", 0) or 0)
        # Funding: track last funding timestamp to avoid double-counting. Persisted in
        # PaperState.last_funding_ns so a resume continues from the exact saved point
        # (issue 2) — not from bar spacing, which would be contaminated by synthetic seed bars.
        _lf = getattr(config, "last_funding_ns", None)
        self._last_funding_ns: int | None = int(_lf) if _lf is not None else None
        self._bar_period_ns: int = int(getattr(config, "bar_period_ns", 0) or 0)
        # Exit seed (issue C): on resume, the persistence layer writes the minimal exit
        # statistics (running extreme price + ATR warmup window) so trailing / ATR exits are
        # not degenerate on the first bars after a restart.
        self._seed: ExitSeed | None = config.exit_seed
        self._seeded: bool = False
        # A persisted seed may carry only an ATR warmup and no extreme price (no trailing
        # exit configured — ``exit_seed()`` writes ``extreme_price=None`` then), so the
        # presence of a seed must not imply a numeric extreme.
        self._extreme_price: float | None = (
            float(config.exit_seed.extreme_price)
            if config.exit_seed and config.exit_seed.extreme_price is not None
            else None
        )
        self._atr_window: list[list[float]] = []
        self._atr_period = self._max_atr_period()

    @property
    def _current_balance(self) -> float:
        """Derived cash balance: starting balance + all cash movements."""
        balance = float(self.config.balance)
        for e in self._events:
            if e.event_type == EventType.CASH_MOVEMENT and e.amount is not None:
                balance += float(e.amount)
            elif (
                e.event_type in (EventType.COMMISSION, EventType.FUNDING_PAYMENT)
                and e.amount is not None
            ):
                balance -= float(e.amount)
        return balance + sum(self._inflight_close_legs.values())

    def _max_atr_period(self) -> int:
        """Largest ``period`` among configured ATR-style exits; 0 if none."""
        period = 0
        for cfg in self._exits:
            atr_cfg = exit_atr_config(cfg)
            if atr_cfg is not None:
                period = max(period, int(atr_cfg.period))
        return period

    def exit_seed(self) -> ExitSeed | None:
        """The current exit seed for the backend to persist (issue C).

        Returns ``None`` when flat or no path-dependent exit needs seeding, so a resumed run
        only carries the minimal statistics an actual exit requires. The extreme price is
        tracked since entry; the ATR window holds the last ``period + 1`` real bars.
        """
        if self._sim_side == 0:
            return None
        extreme = self._extreme_price
        if not self._has_trailing_exit():
            extreme = None
        window: list[list[float]] | None = None
        if self._atr_period > 0 and self._atr_window:
            window = [[float(high), float(low), float(c)] for high, low, c in self._atr_window]
        if extreme is None and window is None:
            return None
        return ExitSeed(extreme_price=extreme, atr_window=window)

    def _has_trailing_exit(self) -> bool:
        """Whether any configured exit needs the persisted running extreme (trailing)."""
        for cfg in self._exits:
            if isinstance(cfg, TrailingStop) or (
                isinstance(cfg, (ATRStop, ChandelierExit)) and bool(getattr(cfg, "trailing", False))
            ):
                return True
        return False

    def _reset_exit_seed(self) -> None:
        """Clear the exit-seed tracking (called when the position becomes flat)."""
        self._extreme_price = None
        self._atr_window = []

    # -- lifecycle --------------------------------------------------------- #
    def on_start(self) -> None:
        self._instrument = self.cache.instrument(InstrumentId.from_str(self._venue_iid))
        if self._instrument is None:
            self.log.error(f"Instrument {self._venue_iid} not found in cache")
            self.stop()
            return
        self._quote = str(getattr(self._instrument, "settlement_currency", "USDT"))
        # Nautilus FX instruments have no ``settlement_currency`` (CurrencyPair exposes
        # ``quote_currency``); fall back to the same resolution the backend's account
        # uses so ledger cash legs stay in the account/quote currency (USD, not USDT).
        for _attr in ("quote_currency", "currency", "settlement_currency"):
            _cur = getattr(self._instrument, _attr, None)
            if _cur is not None:
                self._quote = str(_cur)
                break
        from ube.adapters.nautilus_adapter.overrides import apply_synthetic_rates

        apply_synthetic_rates(self.cache, self._overrides, self._quote)
        if self._bar_type is not None:
            self.subscribe_bars(self._bar_type)
        get_ready_event().set()
        self.log.info(f"UbePaperStrategy started for {self._venue_iid}")

    def _ensure_seeded(self, bar: Bar, hist: int) -> None:
        """Lazily prepend persisted seed bars with proper preceding timestamps (issue 1)."""
        if self._seeded or self._seed is None or self._sim_side == 0 or self._instrument is None:
            return
        if self._bars:
            # Already have bars (should only happen if on_start seeded); avoid double-seed
            self._seeded = True
            return
        seed = self._seed
        n_atr = len(seed.atr_window) if seed.atr_window else 0
        has_extreme = seed.extreme_price is not None
        n_seed = (1 if has_extreme else 0) + n_atr
        if n_seed == 0:
            self._seeded = True
            return
        period = self._bar_period_ns or 3_600_000_000_000
        pp = self._instrument.price_precision
        sp = self._instrument.size_precision
        assert self._bar_type is not None
        # Create n_seed synthetic bars immediately before the first real bar,
        # spaced by exactly one bar period, so elapsed-time calculations remain
        # 1h→1h→1h and funding is not contaminated by a huge 0→hist gap.
        # Both live (sandbox) and hist (ube) timelines are spaced.
        for i in range(n_seed):
            is_extreme = has_extreme and i == 0
            # Synthetic bars are never published to the sandbox; their live clock is
            # irrelevant. Store the historical (test-clock) timestamp in ts_event so
            # _build_market_data can recover it without a registry entry. Spacing remains
            # exactly one bar period, so no funding contamination (synthetic never accrues
            # funding — funding uses the persisted _last_funding_ns, not _bars spacing).
            h = int(hist) - (n_seed - i) * int(period)
            if is_extreme:
                price = float(seed.extreme_price)  # type: ignore[arg-type]
                p = Price(price, pp)
                b = Bar(
                    bar_type=self._bar_type,
                    open=p,
                    high=p,
                    low=p,
                    close=p,
                    volume=Quantity(0.0, sp),
                    ts_event=h,
                    ts_init=h,
                )
            else:
                idx = i - (1 if has_extreme else 0)
                hlc = seed.atr_window[idx]  # type: ignore[index]
                b = Bar(
                    bar_type=self._bar_type,
                    open=Price(float(hlc[2]), pp),
                    high=Price(float(hlc[0]), pp),
                    low=Price(float(hlc[1]), pp),
                    close=Price(float(hlc[2]), pp),
                    volume=Quantity(0.0, sp),
                    ts_event=h,
                    ts_init=h,
                )
            self._bars.append(b)
        self._n_seed_bars = n_seed
        self._entry_bar = 0
        self._seeded = True

    def _seed_exit_bars(self) -> None:
        """Deprecated: seeding is now lazy in ``on_bar`` with proper timestamps."""
        return

    @property
    def events(self) -> list[LedgerEvent]:
        return self._events

    # -- signals + risk exits ---------------------------------------------- #
    def _build_market_data(self) -> MarketData | None:
        """Rebuild MarketData from buffered bars for exit level computation."""
        if not self._bars:
            return None
        # Reconstruct arrays from Bar objects — vectorized, no per-bar loop in core.
        opens = np.array([float(b.open.as_double()) for b in self._bars], dtype=np.float64)
        highs = np.array([float(b.high.as_double()) for b in self._bars], dtype=np.float64)
        lows = np.array([float(b.low.as_double()) for b in self._bars], dtype=np.float64)
        closes = np.array([float(b.close.as_double()) for b in self._bars], dtype=np.float64)
        volumes = np.array([float(b.volume.as_double()) for b in self._bars], dtype=np.float64)
        # Use historical timestamps for MarketData index (so exit levels align).
        # Synthetic seed bars are not in SIGNAL_REGISTRY; their ts_event already
        # is the historical timestamp (see _ensure_seeded), so fall back to it.
        idx_vals = []
        for b in self._bars:
            hist = SIGNAL_REGISTRY.at(b.ts_event)[4]
            if hist == 0:
                hist = int(b.ts_event)
            idx_vals.append(int(hist))
        idx = np.array(idx_vals, dtype=np.int64)
        # Bypass validation — bars are already validated at ingestion.
        md = MarketData.__new__(MarketData)
        object.__setattr__(md, "open", opens)
        object.__setattr__(md, "high", highs)
        object.__setattr__(md, "low", lows)
        object.__setattr__(md, "close", closes)
        object.__setattr__(md, "volume", volumes)
        object.__setattr__(md, "index", np.array(idx, dtype=np.int64))
        # Also need timestamps as DatetimeIndex for ledger — use index as proxy.
        # MarketData expects index to be DatetimeIndex, but for exit computation we
        # only need OHLC arrays, so we store a minimal stub.
        return md

    def _resolve_exit_atr(self, name: str, raw: Any, md: MarketData, period: int) -> np.ndarray:
        """Resolve ``aux_data[name]`` onto the strategy's bar grid for an ATR exit (§5.2).

        A ``MarketData`` aux is timestamp-aligned onto the strategy grid via
        :func:`ube.core.risk.aux.atr_from_aux` — it may span more bars than the step window (the
        ATR-warmup pattern) and any resume seed bars fall into the aligned gaps.

        A precomputed array aligns with the ``MarketData`` passed to ``step()``
        for this window (``config.window_bars``). The strategy grid is those
        window bars seen so far, preceded by any synthetic resume-seed bars, so
        the array is seed-padded and sliced to the bars replayed so far. Contract
        violations raise :class:`DataShapeError` so the step fails loudly instead
        of the resolution being swallowed by the per-exit guard below — which
        silently disabled the risk exit for the whole window (fail-open) whenever
        a precomputed array did not match the cumulative grid.
        """
        if isinstance(raw, MarketData):
            return atr_from_aux(md, raw, period)
        arr = np.asarray(raw, dtype=np.float64)
        if arr.ndim != 1:
            raise DataShapeError(
                f"aux_data[{name!r}] precomputed ATR must be 1-D; got shape {arr.shape}"
            )
        if self._window_bars and arr.shape[0] != self._window_bars:
            raise DataShapeError(
                f"aux_data[{name!r}] has {arr.shape[0]} bars but this step's data window "
                f"has {self._window_bars} — precomputed aux arrays must align with the "
                "MarketData passed to step() (§5.2)"
            )
        n_window_seen = md.n_bars - self._n_seed_bars
        if arr.shape[0] < n_window_seen:
            raise DataShapeError(
                f"aux_data[{name!r}] has {arr.shape[0]} bars but the strategy has replayed "
                f"{n_window_seen} window bars ({self._n_seed_bars} resume seed bars) — too "
                "short to align with the strategy bar grid (§5.2)"
            )
        if self._n_seed_bars:
            # Resume-seed bars precede the window: hold the first window ATR across them
            # so the series is row-aligned with the strategy grid.
            arr = np.concatenate(
                [np.full(self._n_seed_bars, arr[0], dtype=np.float64), arr]
            )
        return arr[: md.n_bars]

    def _sizing_vol(self, md: MarketData) -> float | None:
        """Resolve the ``volatility_target`` vol estimate at the current bar (§6.3).

        Mirrors the backtest actor: a precomputed per-window array is seed-padded and
        sliced onto the strategy grid (the same alignment ``_resolve_exit_atr`` uses); a
        ``MarketData`` aux is turned into ``ATR/price`` internally. The entry bar's value
        (the last resolved element) sizes the position — never the series' first value.
        """
        sizing = self.config.sizing
        if sizing is None or sizing.kind != "volatility_target":
            return None
        name = str(sizing.vol)
        raw = (self._aux_data or {}).get(name)
        if isinstance(raw, MarketData):
            arr = resolve_vol_for_sizing(sizing, self._aux_data, md)
        elif raw is None:
            # The canonical resolver raises the ConfigError for a missing/unsupplied name.
            arr = resolve_vol_for_sizing(sizing, self._aux_data, md)
        else:
            arr = np.asarray(raw, dtype=np.float64)
            if arr.ndim != 1:
                raise DataShapeError(
                    f"aux_data[{name!r}] precomputed vol must be 1-D; got shape {arr.shape}"
                )
            if self._window_bars and arr.shape[0] != self._window_bars:
                raise DataShapeError(
                    f"aux_data[{name!r}] has {arr.shape[0]} bars but this step's data "
                    f"window has {self._window_bars} — precomputed aux arrays must align "
                    "with the MarketData passed to step() (§5.2)"
                )
            n_seen = md.n_bars - self._n_seed_bars
            if arr.shape[0] < n_seen:
                raise DataShapeError(
                    f"aux_data[{name!r}] has {arr.shape[0]} bars but the strategy has "
                    f"replayed {n_seen} window bars ({self._n_seed_bars} resume seed bars)"
                )
            if self._n_seed_bars:
                arr = np.concatenate(
                    [np.full(self._n_seed_bars, arr[0], dtype=np.float64), arr]
                )
            arr = arr[: md.n_bars]
        return float(arr[-1])

    def _check_risk_exits(self) -> tuple[str, float, float | None] | None:
        """Return ``(exit_reason, fraction, level)`` for the first exit this bar reached.

        ``level`` is the exit's own price level at the current bar for ``trigger="touched"``
        exits — paper fills at the level (optimistic, §9.4) — and ``None`` for
        ``trigger="close"`` exits and :class:`TimeExit`, which fill at the bar close.

        When several exits trigger on the same bar, the winner is the one the bar *reached
        first* (``first_reached_exit``, §4.7/§8) rather than the one configured first, so a
        bar that ran through the target before the stop exits as ``take_profit``.
        """
        if (
            not self._exits
            or self._sim_side == 0
            or self._entry_price is None
            or self._entry_bar is None
        ):
            return None
        md = self._build_market_data()
        if md is None or md.n_bars == 0:
            return None
        cur_bar = md.n_bars - 1
        # The action taken on the current bar was decided ``decision_bar_offset`` bars
        # earlier (§6.1); evaluate the trigger on the decision bar, not the execution bar.
        check_bar = cur_bar - self._decision_offset
        # §8 timing: the position can only be affected on a bar whose high/low prints
        # *after* it exists. next_open fills at the entry bar's open, so that bar is
        # checkable; same_close/next_close fill at its close, so the first check is the
        # next bar. ``first_risk_check_bar`` is the single source of that rule (backtest,
        # paper and vbt all gate on it).
        if check_bar < 0 or (
            self._entry_bar is not None
            and check_bar
            < first_risk_check_bar(
                self._entry_bar, cast(ExecutionTiming, self._execution_timing)
            )
        ):
            return None
        # Resolve aux_data for ATR-based exits (backtest parity §5.2).
        # For paper, aux_data is supplied via PaperState.aux_data or via
        # strategy config; we look for an 'atr' series by name or compute
        # ATR from the bar history if not supplied.
        aux_atr: dict[str, Any] | None = None
        if hasattr(self, "_aux_data") and self._aux_data:
            aux_atr = self._aux_data
        fired: list[tuple[str, float, float | None]] = []
        for cfg in self._exits:
            # Resolved OUTSIDE the per-exit guard below: a §5.2 contract violation must
            # fail the step loudly. The guard used to swallow the DataShapeError raised
            # when a precomputed array did not match the strategy's cumulative bar grid
            # (seed bars + window bars seen so far), silently disabling the risk exit for
            # the whole window (fail-open — the trade then closed on a signal instead).
            atr_series = None
            atr_cfg = exit_atr_config(cfg)
            if atr_cfg is not None:
                atr_name = atr_cfg.atr
                if atr_name is not None and aux_atr is not None and atr_name in aux_atr:
                    atr_series = self._resolve_exit_atr(
                        str(atr_name), aux_atr[atr_name], md, atr_cfg.period
                    )
            try:
                triggered = exit_triggered(
                    cfg,
                    market_data=md,
                    side=self._sim_side,
                    entry_price=self._entry_price,
                    entry_bar=self._entry_bar,
                    atr_series=atr_series,
                )
            except Exception:
                continue
            if triggered[check_bar]:
                # Map config type to exit_reason string for ledger.
                name = type(cfg).__name__
                reason = {
                    "TakeProfit": "take_profit",
                    "ATRTakeProfit": "take_profit",
                    "RiskRewardTP": "take_profit",
                    "StopLoss": "stop_loss",
                    "ATRStop": "atr_stop",
                    "TrailingStop": "trailing_stop",
                    "TimeExit": "time_exit",
                    "ChandelierExit": "chandelier",
                }.get(name, name.lower())
                # §9.4 alignment: only "touched" exits carry a fill level. TimeExit has no
                # level at all, and "close"-triggered exits are evaluated against the close
                # — both fill at the bar close, so they report ``level=None``.
                level: float | None = None
                if not isinstance(cfg, TimeExit) and getattr(cfg, "trigger", None) == "touched":
                    try:
                        lvl_arr = exit_level(
                            cfg,
                            market_data=md,
                            side=self._sim_side,
                            entry_price=self._entry_price,
                            entry_bar=self._entry_bar,
                            atr_series=atr_series,
                        )
                        # A resting level the bar gapped through fills at the open, not the
                        # level (else unchanged) — the single core rule every engine uses.
                        # The gap test uses the level in force at the open (the prior bar's):
                        # a path-dependent level ratcheted past this bar's open is not a gap,
                        # and the position's first bar (nothing resting yet) cannot gap.
                        level = touched_fill_price(
                            side=self._sim_side,
                            open_price=float(md.open[check_bar]),
                            level=float(lvl_arr[check_bar]),
                            target=(reason == "take_profit"),
                            prior_level=level_in_force_at_open(
                                lvl_arr, bar=check_bar, entry_bar=self._entry_bar
                            ),
                        )
                    except Exception:
                        level = None
                fired.append((reason, scale_out_fraction(cfg), level))
        if not fired:
            return None
        # §4.7/§8: a bar that sweeps several levels has no unique intra-bar path, so the
        # level nearest the bar's open is the one it reached first. Level-less exits
        # (TimeExit, trigger="close") fill at the close, so they rank on the close price.
        ranked = [
            lvl if lvl is not None else float(md.close[check_bar])
            for _, _, lvl in fired
        ]
        pick = first_reached_exit(
            ranked, open_price=float(md.open[check_bar])
        )
        return fired[0 if pick is None else pick]

    def _gap_risk_at_open(self, open_price: float) -> str | None:
        """The live touched exit this execution bar's open already gapped through.

        Under ``next_open`` a closing/reversal signal fills at the open and pre-empts any
        intra-bar touch. The one exception is a **gap**: if the open is at/beyond a live
        touched level, that risk exit is what closes the position (a resting stop on a
        gap) and fills at the open price. Returns its reason so the fill is labelled
        ``stop_loss``/``take_profit`` instead of ``signal`` — matching the backtest actor
        — or ``None`` when no level was crossed at the open.
        """
        if self._execution_timing != "next_open" or self._sim_side == 0 or not self._exits:
            return None
        if self._entry_price is None or self._entry_bar is None:
            return None
        md = self._build_market_data()
        if md is None or md.n_bars == 0:
            return None
        cur_bar = md.n_bars - 1
        if cur_bar <= self._entry_bar:
            return None
        aux_atr: dict[str, Any] | None = None
        if hasattr(self, "_aux_data") and self._aux_data:
            aux_atr = self._aux_data
        reason_of = {
            "TakeProfit": "take_profit",
            "ATRTakeProfit": "take_profit",
            "RiskRewardTP": "take_profit",
            "StopLoss": "stop_loss",
            "ATRStop": "atr_stop",
            "TrailingStop": "trailing_stop",
            "ChandelierExit": "chandelier",
        }
        touched: list[TouchedLevel] = []
        for cfg in self._exits:
            if isinstance(cfg, TimeExit) or getattr(cfg, "trigger", None) != "touched":
                continue
            # A partial scale-out closes only a fraction; the signal close here is the
            # whole position, so a gap through it would mislabel the rest. Ignore partials.
            if scale_out_fraction(cfg) < 1.0 - 1e-12:
                continue
            reason = reason_of.get(type(cfg).__name__)
            if reason is None:
                continue
            atr_series = None
            atr_cfg = exit_atr_config(cfg)
            if atr_cfg is not None:
                name = atr_cfg.atr
                if name is not None and aux_atr is not None and name in aux_atr:
                    atr_series = self._resolve_exit_atr(
                        str(name), aux_atr[name], md, atr_cfg.period
                    )
            try:
                lvl_arr = exit_level(
                    cfg,
                    market_data=md,
                    side=self._sim_side,
                    entry_price=self._entry_price,
                    entry_bar=self._entry_bar,
                    atr_series=atr_series,
                )
            except Exception:
                continue
            # The open can only have gapped a level that was resting when it printed — the
            # prior bar's level, not a path-dependent level ratcheted past the open since.
            level = level_in_force_at_open(
                lvl_arr, bar=cur_bar, entry_bar=self._entry_bar
            )
            if level is None:
                continue
            touched.append(TouchedLevel(reason, level, target=(reason == "take_profit")))
        resolved = open_precedence_exit(
            side=self._sim_side,
            open_price=open_price,
            touched=touched,
            signal_closes=False,
        )
        return None if resolved is None else resolved[0]

    def on_bar(self, bar: Bar) -> None:
        if self._instrument is None:
            return
        SIGNAL_REGISTRY.bars_processed += 1
        # Bars carry live-clock timestamps for sandbox matching; recover the historical
        # (test-clock) ts from the registry so every emitted ``LedgerEvent`` stays on the
        # ube timeline (§9.4 comparability).
        le, lx, se, sx, hist = SIGNAL_REGISTRY.at(bar.ts_event)
        self._prev_hist_ts = self._hist_ts
        self._hist_ts = int(hist)
        # The price an action decided on this bar fills at under the configured timing:
        # next_open executes against this bar's open, next_close/same_close at its close.
        exec_price = (
            float(bar.open.as_double())
            if self._execution_timing == "next_open"
            else float(bar.close.as_double())
        )
        # Issue 1: lazily seed exit-level bar buffer with proper preceding timestamps
        # (not 0) so elapsed-time calculations are not contaminated by a huge 0→hist gap.
        # Seeding happens only on the first real bar after a resume, before the real bar
        # is buffered, so spacing remains 1h→1h→1h.
        self._ensure_seeded(bar, self._hist_ts)
        self._last_close = float(bar.close.as_double())
        # Buffer bar for exit level computation.
        self._bars.append(bar)
        # §6.1: execute the decision taken on the previous bar at this bar's execution
        # price (next_open: the open; next_close: the close). Carrying the decision in
        # state is what lets a live poll deliver one new bar at a time without dropping it:
        # the decision bar and its execution bar need not share a ``step`` call.
        if self._pending is not None:
            pending = self._pending
            self._pending = None
            self._execute_decision(pending, exec_price)
        # Issue C: maintain the running extreme price and ATR warmup window *before* the risk
        # exit check, so the current bar contributes to the peak/ATR used to seed the next
        # resume. Only tracked while a position is open and a path-dependent exit requires it.
        if self._sim_side != 0:
            hi = float(bar.high.as_double())
            lo = float(bar.low.as_double())
            if self._extreme_price is None:
                self._extreme_price = hi if self._sim_side > 0 else lo
            else:
                self._extreme_price = (
                    max(self._extreme_price, hi)
                    if self._sim_side > 0
                    else min(self._extreme_price, lo)
                )
            if self._atr_period > 0:
                self._atr_window.append([hi, lo, float(bar.close.as_double())])
                if len(self._atr_window) > self._atr_period + 1:
                    self._atr_window.pop(0)

        # — Risk exits (T4) — checked before signals; among exits that trigger on the
        # same bar, the one the bar reached first wins (§4.7/§8). The trigger is a
        # *decision* on this bar; the close executes on the next bar (§6.1).
        risk_exit = self._check_risk_exits()
        if risk_exit is not None and self._sim_side != 0:
            reason, fraction, exit_level_price = risk_exit
            self._events.append(
                LedgerEvent(
                    EventType.SIGNAL_EVALUATED,
                    self._decision_ts(),
                    self._iid,
                    action=f"exit_{reason}",
                )
            )
            # A ``touched`` stop/target fills natively *inside* the bar in the backtest, so
            # the position is flat before the bar's signal is applied and a same-bar
            # reversal still opens on the next bar there. Close-only exits (``level is
            # None``, incl. TimeExit) deliberately drop the signal, which is what the
            # backtest actor does. Only a full close can carry a reversal; a partial
            # scale-out leaves a position open.
            after_exit_side = 0
            if (
                exit_level_price is not None
                and fraction >= 1.0 - 1e-12
                and (le or lx or se or sx)
            ):
                action = decide_action(
                    self._sim_side,
                    long_entry=le,
                    long_exit=lx,
                    short_entry=se,
                    short_exit=sx,
                    allow_short=not self.config.no_short,
                    policy=self.config.on_opposite_signal,
                )
                if action == "reverse":
                    after_exit_side = -int(self._sim_side)
            pending = {
                "kind": "exit",
                "reason": reason,
                "fraction": float(fraction),
                "level": (
                    None if exit_level_price is None else float(exit_level_price)
                ),
                # The same-bar signal reversal is handled below as an ordinary entry, not
                # coupled to this exit: the stop fills intra-bar, but the flipped signal
                # still opens on its own execution bar (next_open → next bar's open).
                "after_exit_side": 0,
                "ts": int(self._hist_ts),
            }
            if exit_level_price is not None:
                # A ``touched`` stop/target fills *inside* the bar it triggers (intra-bar),
                # regardless of ``execution_timing`` — deferring it to the next bar would
                # book it one bar late versus the backtest/vbt/backtrader engines. Close-only
                # and time exits (``level is None``) keep the decision→next-bar model.
                self._execute_decision(pending, exec_price)
                # The reversal (if the exit's bar also flipped the target) leaves the flat
                # position open on the opposite side. Queue it as a normal entry so it
                # executes on the next bar under next_open — including when the touched exit
                # fell in the entry fill-lag window (stashed) and the position only exists
                # after this bar, which would otherwise drop the reversal.
                if after_exit_side != 0:
                    self._queue_decision(
                        {
                            "kind": "open",
                            "side": int(after_exit_side),
                            "ts": int(self._hist_ts),
                        },
                        exec_price,
                    )
            else:
                self._queue_decision(pending, exec_price)
            return

        # — Funding carry (T5) — accrues on *every* bar the position is open, regardless of
        # whether a signal fires this bar. Placed before the signal early-return so funding
        # is not limited to signal bars. Separated from synthetic indicator history:
        # funding uses the persisted real-market clock (_last_funding_ns), not bar spacing
        # derived from _bars (which contains synthetic seed bars). Synthetic bars never
        # generate funding (issue 3).
        if self._sim_side != 0 and (self._funding_rate != 0.0 or self._borrow_rate != 0.0):
            # Elapsed-time accrual using the persisted funding clock (issue 2).
            # _last_funding_ns is set at entry and after each funding event; on resume it
            # is restored from PaperState.last_funding_ns, so the next bar accrues
            # hist - last_funding (correct even across a gap).
            if self._last_funding_ns is None:
                bar_span = 0
            else:
                bar_span = self._hist_ts - int(self._last_funding_ns)
                if bar_span < 0:
                    bar_span = 0
            frac = 1.0
            if self._funding_interval_ns > 0 and bar_span > 0:
                frac = bar_span / float(self._funding_interval_ns)
            notional = abs(self._sim_qty) * (self._last_close or 0.0) * self._multiplier
            # Per-period carry, matching the canonical ledger adapter exactly
            # (``ledger.funding_payments``, §24): amount = (funding + borrow * (side < 0))
            # * notional * frac. Both terms are non-negative; positive = the trader pays.
            # The short side adds the borrow cost but does *not* flip the funding sign —
            # this is the single shared convention with the backtest adapter.
            borrow = self._borrow_rate if self._sim_side < 0 else 0.0
            amount = (self._funding_rate + borrow) * notional * frac
            if amount != 0.0:
                self._events.append(
                    LedgerEvent(
                        EventType.FUNDING_PAYMENT,
                        self._hist_ts,
                        self._iid,
                        amount=amount,
                        currency=self._quote,
                    )
                )
                # Balance is derived from self._events; the FUNDING_PAYMENT entry above
                # already discounts the paid amount (or credits received funding).
                self._last_funding_ns = self._hist_ts

        if not (le or lx or se or sx):
            return
        allow_short = not self.config.no_short
        action = decide_action(
            self._sim_side,
            long_entry=le,
            long_exit=lx,
            short_entry=se,
            short_exit=sx,
            allow_short=allow_short,
            policy=self.config.on_opposite_signal,
        )
        if action == "hold":
            if not allow_short and (se or sx):
                self.log.warning(
                    f"Short signal ignored for long-only {self._iid}: se={se} sx={sx} "
                    f"at bar {self._hist_ts} (flat or no short allowed)"
                )
            return

        self._events.append(
            LedgerEvent(
                EventType.SIGNAL_EVALUATED,
                self._decision_ts(),
                self._iid,
                action=action,
            )
        )
        # §6.1: the signal is a decision on this bar; the order is sent on the next bar at
        # its open/close. ``same_close`` executes it immediately (its execution price is
        # this bar's close). The pending side for a reverse is fixed here, while the
        # position the action was decided against is still current.
        if action == "open_long":
            pending = {"kind": "open", "side": 1, "ts": int(self._hist_ts)}
        elif action == "open_short":
            pending = {"kind": "open", "side": -1, "ts": int(self._hist_ts)}
        elif action == "reverse":
            pending = {
                "kind": "reverse",
                "side": -int(self._sim_side),
                "ts": int(self._hist_ts),
            }
        else:  # close
            pending = {"kind": "close", "ts": int(self._hist_ts)}
        self._queue_decision(pending, exec_price)

    # -- pending decisions (§6.1) ------------------------------------------ #
    def _queue_decision(self, pending: dict[str, Any], exec_price: float) -> None:
        """Execute ``pending`` now (same_close) or carry it to the next bar."""
        if self._execution_timing == "same_close":
            self._execute_decision(pending, exec_price)
        else:
            self._pending = pending

    def pending_decision(self) -> dict[str, Any] | None:
        """The decision taken on the final processed bar, awaiting its execution bar."""
        return dict(self._pending) if self._pending is not None else None

    def _execute_decision(self, pending: dict[str, Any], exec_price: float) -> None:
        """Execute a decision taken on the previous bar at this bar's execution price.

        Sizing happens here (not at decision time), so the quantity is derived from the
        balance and price the order actually executes against — the same point the
        vectorbt/backtrader adapters use.
        """
        kind = pending.get("kind")
        if kind == "exit":
            self._execute_risk_exit(
                str(pending.get("reason", "")),
                float(pending.get("fraction", 1.0)),
                None if pending.get("level") is None else float(pending["level"]),
                exec_price,
            )
            return
        close_first = kind in ("close", "reverse")
        desired = int(pending.get("side", 0)) if kind in ("open", "reverse") else 0
        if close_first:
            if self._sim_qty > 0:
                # next_open: a gap through a live touched level closes the position at the
                # open as a risk exit (a resting stop on a gap), not as a plain signal.
                gap_reason = self._gap_risk_at_open(exec_price)
                if gap_reason is not None:
                    self._submit_close(exec_price, exit_reason=gap_reason)
                else:
                    self._submit_close(exec_price)
                # A risk exit stashed against the entry fill that is still in flight is
                # moot once this signal has closed the position — there is nothing left
                # for it to close. Left set, it would emit a second close when the stale
                # entry fill eventually lands, clobbering the new position.
                self._pending_risk_exit = None
                self._sim_side = 0
                self._sim_qty = 0.0
                self._entry_bar = None
                self._entry_price = None
            elif self._sim_side != 0 and self._pending_open_qty > 0:
                # Fill lag: the position this signal reverses was opened but its fill has
                # not landed, so there is nothing on the books to close yet. Emitting the
                # synthetic close now would book the exit *before* its entry. Defer the
                # close *and* the flip's open to the moment the entry fill arrives
                # (``on_order_filled``) so the ledger books entry → close → re-entry in
                # causal order; a close that gapped a resting level is labelled by that
                # level (e.g. ``take_profit``) rather than ``signal``.
                self._pending_reverse = {
                    "desired": desired,
                    "price": float(exec_price),
                    "ts": int(self._hist_ts),
                    "gap_reason": self._gap_risk_at_open(exec_price),
                }
                self._pending_risk_exit = None
                # Mirror the post-reverse predictive side so this bar's risk/signal logic
                # sees the flipped position (the entry fill overwrites this when it lands).
                self._sim_side = desired
                self._sim_qty = 0.0
                self._entry_bar = len(self._bars) - 1 if desired != 0 else None
                self._entry_price = (
                    self._slipped(exec_price, desired) if desired != 0 else None
                )
                if desired != 0:
                    self._last_funding_ns = self._hist_ts
                return
            else:
                self._pending_risk_exit = None
                self._sim_side = 0
                self._sim_qty = 0.0
                self._entry_bar = None
                self._entry_price = None
        if desired != 0:
            self._submit_open(desired, exec_price)
            # Record entry for risk-exit level computation (vectorized, §8). Anchored to
            # the slipped entry price — the fill the venue books — so touched stop/target
            # levels match the real executed entry.
            self._entry_bar = len(self._bars) - 1
            self._entry_price = self._slipped(exec_price, desired)
            # Funding: reset last funding timestamp on new entry.
            self._last_funding_ns = self._hist_ts

    def _execute_risk_exit(
        self,
        reason: str,
        fraction: float,
        exit_level_price: float | None,
        exec_price: float,
    ) -> None:
        """Send the close order for a risk exit decided on the previous bar (§6.1).

        ``touched`` exits fill at their own level; close-triggered and time exits fill at
        the execution price — the bar open under ``next_open``, the bar close otherwise.
        """
        # Scale-out: fraction of remaining position (1.0 = full close).
        qty_to_close = self._sim_qty * fraction
        close_price = (
            exit_level_price if exit_level_price is not None else exec_price
        )
        # Fill lag: the entry order has not filled yet, so ``_sim_qty`` is still 0 and
        # ``_submit_close`` has nothing to close. Stash the exit instead of dropping it —
        # it is applied in ``on_order_filled`` the moment the entry fill lands.
        if self._sim_qty <= 0 and self._pending_open_qty > 0:
            # Carry both the trigger bar and the execution price. The synthetic close books
            # on the trigger bar, but prices at this bar's execution price (``close_price``:
            # the touched level, or the bar open/close for a close-form exit) — not the
            # stranded entry fill's bar close, which would price a ``next_open`` close at
            # the wrong bar.
            self._pending_risk_exit = (reason, fraction, close_price, self._hist_ts)
        else:
            self._submit_close(close_price, fraction=fraction, exit_reason=reason)
        if fraction >= 1.0 - 1e-12:
            self._sim_side = 0
            self._sim_qty = 0.0
            self._entry_bar = None
            self._entry_price = None
            self._reset_exit_seed()
        else:
            self._sim_qty -= qty_to_close

    # -- fills ------------------------------------------------------------- #
    def on_order_filled(self, event: Any) -> None:
        coid = event.client_order_id
        is_open = coid in self._entry_order_ids
        is_close = coid in self._close_order_ids
        self._entry_order_ids.discard(coid)
        self._close_order_ids.discard(coid)
        # Risk-exit reason stashed at submit time.
        close_reason: str | None = None
        if hasattr(self, "_close_reasons"):
            close_reason = self._close_reasons.pop(coid, None)
        # §9.4: the exit level price stashed at submit (touched exits). When present it
        # overrides the sandbox's bar-close ``last_px`` so the ledger books the optimistic
        # level fill; ``None`` (signal/close-trigger/time exits) keeps the sandbox price.
        fill_price: float | None = None
        if hasattr(self, "_close_prices"):
            fill_price = self._close_prices.pop(coid, None)
        # A risk exit that fired before this entry fill landed is applied *after* the
        # entry's own events are appended, so the returned event stream stays
        # chronological (entry on its bar, then the close on the later trigger bar).
        pending_risk: tuple[str, float, float | None, int] | None = None
        # A signal close/reverse deferred while this entry was in flight; likewise applied
        # after the entry events so the close books against a position that now exists.
        pending_reverse = self._pending_reverse
        self._pending_reverse = None
        # Fill-bar override for a leg priced on an earlier bar (the deferred flip).
        pinned_hist: int | None = None

        if is_open:
            exit_reason: str | None = None
            self._sim_side = 1 if event.is_buy else -1
            self._sim_qty = float(event.last_qty.as_double())
            # next_open books the entry at the bar open, not the sandbox's bar close.
            fill_price = self._open_prices.pop(coid, fill_price)
            pinned_hist = self._open_hist_ts.pop(coid, None)
            base_px = (
                float(fill_price)
                if fill_price is not None
                else float(event.last_px.as_double())
            )
            # Record entry for risk-exit level computation. Anchored to the slipped fill
            # price (mirrors the backtest actor), so touched stop/target levels line up.
            self._entry_bar = len(self._bars) - 1
            self._entry_price = self._slipped(base_px, 1 if event.is_buy else -1)
            self._last_funding_ns = self._hist_ts
            # Issue C: a fresh (non-resume) entry starts a new running extreme and ATR window
            # from this bar. The fill arrives asynchronously (one bar after submission), so
            # the next bar's on_bar may have already set _extreme_price/_atr_window from
            # that next bar's high/low. Preserve the more extreme value and prepend the
            # entry bar to the window instead of overwriting (fix 6).
            if len(self._bars):
                seg = self._bars[-1]
                seg_high = float(seg.high.as_double())
                seg_low = float(seg.low.as_double())
                seg_close = float(seg.close.as_double())
                if self._extreme_price is None:
                    self._extreme_price = seg_high if self._sim_side > 0 else seg_low
                else:
                    if self._sim_side > 0:
                        self._extreme_price = max(self._extreme_price, seg_high)
                    else:
                        self._extreme_price = min(self._extreme_price, seg_low)
                if self._atr_period > 0:
                    entry_hlc = [seg_high, seg_low, seg_close]
                    if not self._atr_window:
                        self._atr_window = [entry_hlc]
                    elif self._atr_window[0] != entry_hlc:
                        self._atr_window.insert(0, entry_hlc)
                        if len(self._atr_window) > self._atr_period + 1:
                            self._atr_window.pop()
            else:
                self._extreme_price = None
                self._atr_window = []
            # A risk exit that triggered before this entry fill landed (fill lag): the
            # quantity is now known, but defer applying it until *after* the entry fill's
            # events are appended (below) so the two book in chronological order.
            pending_risk = self._pending_risk_exit
            self._pending_risk_exit = None
            if pending_reverse is not None:
                # The deferred reverse's close+flip supersede a risk exit stashed after
                # the deferral (the flip leg did not exist on the bar it was stashed for).
                pending_risk = None
        elif is_close:
            exit_reason = close_reason or "signal"
            # Release the in-flight close-leg reserve: the fill below books the real
            # cash leg and commission, so the anticipatory amount must drop exactly then
            # (never double-counting the same close's notional in the journal).
            self._inflight_close_legs.pop(coid, None)

            # For a reverse, the opening order is already in flight; let its fill set the
            # new side/qty, and only flatten here when the close is a true exit.
            if not self._entry_order_ids:
                # Handle partial closes (scale-out): reduce qty, keep side.
                filled_qty = float(event.last_qty.as_double())
                if filled_qty < self._sim_qty - 1e-12:
                    self._sim_qty -= filled_qty
                else:
                    self._sim_side = 0
                    self._sim_qty = 0.0
                    self._entry_bar = None
                    self._entry_price = None
                    self._reset_exit_seed()
        else:
            # Unknown fill (e.g. partial / rejected) — ignore rather than corrupt state.
            return

        # The fill's ``ts_init`` is the bar's *live* ts; map it back to the historical
        # (test-clock) ts so the ledger stays on the ube timeline. A leg pinned to an
        # earlier bar (the deferred flip, whose sandbox fill lands a bar late) overrides it.
        if pinned_hist is not None:
            hist = pinned_hist
        else:
            hist = self._hist_ts
            reg = SIGNAL_REGISTRY.at(int(event.ts_init))
            if len(reg) == 5 and reg[4]:
                hist = int(reg[4])
        side = 1 if event.is_buy else -1
        qty = float(event.last_qty.as_double())
        # §8: price-level slippage applies to *every* fill — entries, signal closes, and
        # touched exits (whose level price is slipped just like the backtest's stop fold).
        base = float(fill_price) if fill_price is not None else float(event.last_px.as_double())
        price = self._slipped(base, side)
        notional = qty * price * self._multiplier
        # Cash leg of the fill (§4.6): a buy pays the notional out of the account, a sell
        # pays it back in. Together with the starting-balance cash_movement and the
        # mark-to-market of open positions this keeps the equity curve self-financing.
        self._events.append(
            cash_movement_event(
                self._iid,
                amount=-side * notional,
                currency=self._quote,
                ts_override=hist,
            )
        )
        self._events.append(
            fill_event(
                event,
                self._iid,
                exit_reason=exit_reason,
                ts_override=hist,
                multiplier=self._multiplier,
                price_override=price,
            )
        )
        comm = commission_event(
            event,
            self._iid,
            self.config.cost_model,
            ts_override=hist,
            multiplier=self._multiplier,
            currency=self._quote,
            price_override=price,
        )
        # Update live balance for next sizing (mirrors account.balance_total).
        # (Balance now derived dynamically from self._events)
        if comm is not None:
            self._events.append(comm)
        self._events.append(
            position_change_event(
                event,
                self._iid,
                side=self._sim_side,
                position_after=self._sim_side * self._sim_qty,
                ts_override=hist,
            )
        )
        # Apply a risk exit that triggered before this entry fill landed *after* the
        # entry's events, so the stream reads entry-on-its-bar then close-on-the-later
        # trigger bar. The full-close branch flattens; the partial branch (scale-out)
        # keeps the entry reference on the surviving remainder.
        if pending_risk is not None:
            pending_reason, pending_fraction, px, pending_ts = pending_risk
            if pending_fraction >= 1.0 - 1e-12:
                self._emit_synthetic_close(
                    px, exit_reason=pending_reason, ts_override=pending_ts
                )
                self._sim_side = 0
                self._sim_qty = 0.0
                self._entry_bar = None
                self._entry_price = None
                self._reset_exit_seed()
            else:
                partial = self._sim_qty * pending_fraction
                self._emit_synthetic_close(
                    px,
                    quantity=partial,
                    exit_reason=pending_reason,
                    ts_override=pending_ts,
                )
                self._sim_qty -= partial
        # Apply a signal close/reverse deferred while this entry was in flight. The entry
        # now exists, so the close books against it on the bar that triggered the signal
        # (labelled by any gapped level), then the flipped leg opens at that same bar.
        if pending_reverse is not None:
            self._apply_pending_reverse(pending_reverse)

    def _apply_pending_reverse(self, pending: dict[str, Any]) -> None:
        """Close the just-landed entry and open the flip, on the bar that signalled it."""
        pr_ts = int(pending["ts"])
        self._emit_synthetic_close(
            float(pending["price"]),
            exit_reason=str(pending.get("gap_reason") or "signal"),
            ts_override=pr_ts,
        )
        self._sim_side = 0
        self._sim_qty = 0.0
        self._entry_bar = None
        self._entry_price = None
        self._reset_exit_seed()
        desired = int(pending.get("desired", 0))
        if desired != 0:
            # The flip prices at the signal bar's open but its sandbox fill lands a bar
            # later; pin both the fill price and its booking ts back to that bar so the
            # round trip folds like the backtest.
            self._submit_open(
                desired,
                float(pending["price"]),
                ts_override=pr_ts,
                fill_hist_ts=pr_ts,
            )
            self._entry_bar = len(self._bars) - 1
            self._entry_price = self._slipped(float(pending["price"]), desired)
            self._last_funding_ns = pr_ts

    # -- synthetic close for fill-lag reversals ----------------------------- #

    def _emit_synthetic_close(
        self,
        price: float | None,
        *,
        quantity: float | None = None,
        exit_reason: str = "signal",
        ts_override: int | None = None,
    ) -> None:
        """Emit a synthetic close when the prior fill hasn't landed yet.

        On a same-bar reverse the sandbox delivers the open fill *after* the next
        bar's ``on_bar``, so ``_sim_qty`` is stale (0).  The ``_pending_open_qty``
        holds the qty the most recent ``_submit_open`` requested, which is the
        correct close quantity.  This method emits the full set of close events
        (``CASH_MOVEMENT`` + ``FILL`` + ``COMMISSION`` + ``POSITION_CHANGE``)
        synchronously so the ledger's cash trail is complete before the new
        position opens (§4.6).

        The same fill lag strands a *risk* exit: a stop/target can trigger on the bar
        right after the entry is submitted, before the entry fill exists to close. The
        exit is then applied here once the quantity is known — carrying its own
        ``exit_reason`` and level price, so it books as ``take_profit`` / ``stop_loss``
        on the bar that triggered it rather than as a bare ``signal``.

        ``quantity`` defaults to the whole open position; pass a fraction for a
        scale-out. ``POSITION_CHANGE`` reports the post-close remainder.
        """
        qty = self._sim_qty if self._sim_qty > 0 else self._pending_open_qty
        if quantity is not None:
            qty = min(float(quantity), qty) if qty > 0 else float(quantity)
        if self._instrument is None or price is None or price <= 0 or qty <= 0:
            return

        close_side = -self._sim_side  # sell to close long, buy to close short
        price = self._slipped(price, close_side)
        notional = qty * price * self._multiplier
        # Book on the bar that *triggered* the exit, not the (later) bar the stranded entry
        # fill finally lands on — the sandbox delivers the entry fill one bar after its
        # submission, but the position was exposed (and the level touched) on the trigger bar.
        hist = ts_override if ts_override is not None else self._hist_ts
        # No venue order backs this close (the fill lag strands it), so mint a
        # deterministic synthetic id and book the submission first: every fill must be
        # traceable to an order (§4.6).
        seq: dict[int, int] = getattr(self, "_synth_close_seq", {})
        seq[hist] = seq.get(hist, 0) + 1
        self._synth_close_seq = seq
        close_order_id = f"synth-close-{hist}-{seq[hist]}"

        self._events.append(
            LedgerEvent(
                EventType.ORDER_SUBMITTED,
                hist,
                self._iid,
                order_id=close_order_id,
                side=close_side,
                quantity=qty,
            )
        )
        # Cash leg: sell credits, buy debits — same formula as on_order_filled.
        self._events.append(
            cash_movement_event(
                self._iid,
                amount=-close_side * notional,
                currency=self._quote,
                ts_override=hist,
            )
        )
        # Synthetic FILL event.
        self._events.append(
            LedgerEvent(
                EventType.FILL,
                hist,
                self._iid,
                side=close_side,
                quantity=qty,
                price=price,
                notional=notional,
                order_id=close_order_id,
                exit_reason=exit_reason,
            )
        )
        # Commission.
        comm = (
            float(fill_cost(self.config.cost_model, notional=notional))
            if self.config.cost_model
            else 0.0
        )
        # Cash/commission are derived from the CASH_MOVEMENT/COMMISSION events above.
        if comm > 0.0:
            self._events.append(
                LedgerEvent(
                    EventType.COMMISSION,
                    hist,
                    self._iid,
                    amount=comm,
                    currency=self._quote,
                )
            )
        # Position change: the post-close remainder (0.0 for a full close, the leftover
        # after a scale-out).
        remainder = max(self._sim_qty - qty, 0.0)
        self._events.append(
            LedgerEvent(
                EventType.POSITION_CHANGE,
                hist,
                self._iid,
                side=self._sim_side if remainder > 0 else 0,
                position_after=remainder if remainder > 0 else 0.0,
            )
        )
        # Record close entry for trade ledger compatibility. Cleared only on a full close —
        # a scale-out keeps the position, so its entry reference must survive.
        if remainder <= 0:
            self._entry_price = None
            self._entry_bar = None

    # -- order submission -------------------------------------------------- #
    def _decision_ts(self) -> int:
        """The historical ts of the bar the current action was *decided* on (§6.1)."""
        if self._decision_offset and self._prev_hist_ts:
            return int(self._prev_hist_ts)
        return int(self._hist_ts)

    def _slipped(self, price: float, side: int) -> float:
        """Adverse price-level slippage for a fill of direction ``side`` (+1 BUY, -1 SELL).

        Mirrors the backtest fold (:func:`ube.core.cost.slipped_price`): a BUY books at
        ``price * (1 + slippage)``, a SELL at ``price * (1 - slippage)``. Identity when
        the cost model has no slippage.
        """
        model = self.config.cost_model
        slip = model.slippage if model is not None else 0.0
        if slip == 0.0:
            return price
        return float(slipped_price(price, side, slip))

    def _lot_step(self) -> float:
        instr = self._instrument
        if instr is None:
            return 1.0
        prec = getattr(instr, "size_precision", None)
        if prec is not None:
            return 10.0 ** (-int(prec))
        for attr in ("size_increment", "lot_size"):
            val = getattr(instr, attr, None)
            if val is not None:
                try:
                    return float(val.as_double())
                except Exception:  # pragma: no cover - defensive
                    continue
        return 1.0

    def _size_qty(self, price: float) -> Any:
        instr = self._instrument
        if instr is None or self.config.sizing is None or price is None or price <= 0:
            return instr.make_qty(0.0) if instr is not None else None
        # Mirror backtest's account.balance_total() * leverage. ``_current_balance``
        # tracks the *cash book* only — each fill books a ±notional cash leg (§4.6).
        # Sizing from cash equals sizing from equity only while truly flat: an exit
        # submitted on this or the previous bar has its fill still in flight, so
        # ``_submit_close`` reserves the anticipated close cash leg in
        # ``_inflight_close_legs`` (added back into ``_current_balance``) and releases it
        # when the fill lands. That keeps the sizing equity equal to post-close equity on
        # a same-bar reversal *and* on a next-bar flip after a risk exit — the two live
        # defects being, respectively, a ~-90k "capital must be non-negative" crash and
        # ~11x oversized flips. Seeding the open-position mark into the balance (or adding
        # it here) would double-count the notional on a resumed same-bar reversal.
        # Shared buying-power rule: allocation sizers spend ``equity * leverage``;
        # volatility_target budgets off equity and is capped by that buying power.
        vol: float | None = None
        if self.config.sizing.kind == "volatility_target":
            md = self._build_market_data()
            if md is not None and md.n_bars:
                vol = self._sizing_vol(md)
        scalar = size_with_capacity(
            self.config.sizing,
            equity=float(self._current_balance),
            leverage=float(self._leverage),
            price=price,
            n=1 if self.config.sizing.kind == "equal_weight" else None,
            vol=vol,
            cost_model=self.config.cost_model,
        )
        step = self._lot_step()
        stepped = floor_to_step(scalar, step)
        return instr.make_qty(float(stepped))

    def _submit_open(
        self,
        desired: int,
        price: float | None,
        *,
        ts_override: int | None = None,
        fill_hist_ts: int | None = None,
    ) -> None:
        if self._instrument is None or price is None:
            return
        side = OrderSide.BUY if desired == 1 else OrderSide.SELL
        # Size against the slipped entry reference price (the fill the venue books),
        # mirroring the backtest actor's ``_open``.
        qty = self._size_qty(self._slipped(float(price), desired))
        if qty is None or float(qty.as_double()) <= 0.0:
            self.log.warning(f"Skipped open {side}: non-positive quantity")
            return
        order = self.order_factory.market(
            instrument_id=self._instrument.id,
            order_side=side,
            quantity=qty,
            reduce_only=False,
        )
        # Predictive: the position will be ``desired`` as soon as this order fills.
        self._sim_side = desired
        self._pending_open_qty = float(qty.as_double())
        self._entry_order_ids.add(order.client_order_id)
        # Pin the fill to the execution price (§6.1): for next_open that is the bar open,
        # whereas the sandbox would book the bar close.
        self._open_prices[order.client_order_id] = float(price)
        if fill_hist_ts is not None:
            self._open_hist_ts[order.client_order_id] = int(fill_hist_ts)
        self._events.append(
            LedgerEvent(
                EventType.ORDER_SUBMITTED,
                self._hist_ts if ts_override is None else int(ts_override),
                self._iid,
                order_id=str(order.client_order_id),
                side=desired,
                quantity=float(qty.as_double()),
            )
        )
        self.submit_order(order)
        self.log.info(f"Submitted open {side} qty={qty}")

    def _submit_close(
        self, price: float | None, fraction: float = 1.0, exit_reason: str | None = None
    ) -> None:
        if self._instrument is None or self._sim_qty <= 0:
            return
        side = OrderSide.SELL if self._sim_side > 0 else OrderSide.BUY
        qty_val = self._sim_qty * fraction
        qty = self._instrument.make_qty(qty_val)
        order = self.order_factory.market(
            instrument_id=self._instrument.id,
            order_side=side,
            quantity=qty,
            reduce_only=True,
        )
        # Store exit_reason for fill tagging — keyed by client_order_id.
        # For signal exits, on_order_filled uses "signal"; for risk exits, the
        # caller's reason (e.g. "take_profit") is stashed here and read on fill.
        if exit_reason is not None:
            # Use a side dict to map order -> reason; reuse _close exit_reason
            # via a new dict to avoid mixing with signal logic.
            if not hasattr(self, "_close_reasons"):
                self._close_reasons: dict[Any, str] = {}
            self._close_reasons[order.client_order_id] = exit_reason
        # §9.4: a non-None price is the exit's own level (touched exits). Stash it so the
        # fill books at the level — the sandbox would otherwise price this MARKET close at
        # the bar close. ``None`` (= bar close) keeps ``on_order_filled`` a no-op.
        if price is not None:
            if not hasattr(self, "_close_prices"):
                self._close_prices: dict[Any, float] = {}
            self._close_prices[order.client_order_id] = float(price)
        # Reserve the anticipated close cash leg (§4.6). This close fills on the *next*
        # bar's synthetic ticks; until then the journal still holds the position's entry
        # cash leg, so a same- or next-bar opposite entry would otherwise be sized against
        # a double-counted notional (the ~11x risk-exit flip bug). Mirrors the exact
        # ``-close_side * notional`` leg ``on_order_filled`` books at the same fill price:
        # touched exits use the stashed level, bar-close exits the current close (the fill
        # bar's close differs by <0.1% and is corrected when the real leg books).
        close_side = -self._sim_side
        _fill_base = price if price is not None else (self._last_close or 0.0)
        _slipped_px = self._slipped(_fill_base, close_side)
        _close_notional = float(qty.as_double()) * _slipped_px * self._multiplier
        self._inflight_close_legs[order.client_order_id] = -close_side * _close_notional
        self._close_order_ids.add(order.client_order_id)
        self._events.append(
            LedgerEvent(
                EventType.ORDER_SUBMITTED,
                self._hist_ts,
                self._iid,
                order_id=str(order.client_order_id),
                side=-self._sim_side,
                quantity=float(qty.as_double()),
            )
        )
        self.submit_order(order)
        self.log.info(f"Submitted close {side} qty={qty}")


__all__ = ["UbePaperConfig", "UbePaperStrategy"]
