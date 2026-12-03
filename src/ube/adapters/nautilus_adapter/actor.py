"""UbeActor — the Nautilus-specific trading piece (requirements §4.5/§4.6/§6).

The Actor translates canonical 4-column signals plus :class:`RiskConfig.exit` levels into
native Nautilus order flow. It is a :class:`~nautilus_trader.trading.strategy.Strategy`
(in this version ``Strategy`` *is* ``Actor`` and is the only class exposing the trading
surface). All exit levels are **computed with the ``core`` pure functions** and injected
into Nautilus's native mechanism — no strategy re-implementation (requirements §4.1).

Behavior summary (each item maps to a requirements §6 bullet):

* **Entries** — on an execution bar whose signals demand a position, size via
  :func:`~ube.core.risk.sizing.size_position` against the venue account balance and the
  bar's close, submit a market order. Signals are decision-time; the adapter has shifted
  them one bar for ``next_open``/``next_close`` (§6.1), and the fill is booked at that
  execution bar's open under ``next_open`` or its close otherwise.
* **Signal exits / flips** — ``long_exit`` / ``short_exit`` close the open position with a
  reduce-only market order; a same-bar flip closes + opens (two orders, the netting venue
  reconciles at the bar close). ``short_entry`` while long (and the mirror) is treated as
  an implicit flip; exits with no matching position are ignored (accumulate semantics).
* **Exit book** — while a position is open, per-bar levels are precomputed at entry with
  :func:`~ube.core.risk.exits.scale_out_plan` / :func:`~ube.core.risk.exits.exit_level`
  anchored at the entry bar, then injected:
    - ``trigger="touched"`` → native orders (``stop_market`` / ``limit``), so Nautilus
      performs the intra-bar high/low contact matching. Missing: ``trailing_stop_market``
      (a native trailing stop with a *price* offset does not reproduce the canonical
      percentage / ATR trailing levels — a plain stop whose trigger is ratcheted each bar
      does).
    - ``trigger="close"`` (and :class:`~ube.core.risk.exits.TimeExit`) → evaluated at bar
      close by the Actor, which submits a reduce-only market close.
* **Stale-risk-order lifecycle** — whenever a position closes or a new one opens, all
  working risk orders are cancelled (reference ``_cancel_live_risk_orders``), so a stale
  TP cannot fill against a later position. On every bar while open, working exit
  orders are re-synchronised to the remaining position quantity (scale-outs) and native
  stop triggers are moved to the just-completed bar's precomputed level.
* **exit_reason stamping** — the reason (``signal``, ``take_profit``, ``stop_loss``,
  ``atr_stop``, ``trailing_stop``, ``chandelier``, ``time_exit``) is recorded per closing
  fill in
  :attr:`exit_reasons` (keyed by client-order id) so the adapter can stamp the ledger's
  closing fill (§4.6). :attr:`position_reasons` mirrors the reference netting pattern.

Trigger timing notes (probe-verified against Nautilus 1.221.0 backtest matching):

* Orders submitted during ``on_bar(bar_i)`` become active for bar ``i+1`` matching; so a
  touched stop is submitted at ``level[entry_bar]`` (the most recent level computable at
  submission) and re-targeted to the precomputed ``level[i]`` during each subsequent
  ``on_bar(bar_i)``. The venue rejects a stop whose trigger is already "in the market" at
  submission/modify time, so the trigger can only ever be a level the *completed* history
  supports — the precomputed arrays let each bar ratchet the trigger to the value the
  reference per-bar rule would use for bar ``i``, evaluated one bar forward (the level for
  bar ``i+1`` uses only data through bar ``i`` — no lookahead, matching the reference's
  ATR "shifted one bar forward" note in ``strategy/core.py``).
* Touched exits trigger before the bar's close-time work (§8: intra-bar precedes
  close-time). On the entry bar the position opens at the close, so the entry-bar trigger
  row is ignored (a stop is live from the next bar).
* Signal-vs-touched precedence (``next_open`` only): a closing/reversal signal fills at the
  execution bar's **open** and so pre-empts an intra-bar stop/target touch (price cannot
  reach the level before the open). Nautilus matches resting orders intra-bar *before*
  ``on_bar`` runs, so the touched orders are cancelled at the end of the prior bar
  (:meth:`_maybe_arm_open_preemption`) and the open is resolved by the shared core rule
  :func:`~ube.core.risk.exits.open_precedence_exit`: a gap through a level fires it at the
  open price, otherwise the signal wins (:meth:`_handle_open_preemption`).

Documented divergences (parity note): Nautilus's intra-bar matching is *target-first* —
on a bar that crosses both a stop and a target, the LIMIT fills before the STOP, whereas
§8 resolves the same-bar collision by which level the bar reached first (``first_reached_exit``:
nearest the bar's open). No BacktestVenueConfig flag flips this (probe-proven:
``bar_adaptive_high_low_ordering`` and ``reject_stop_orders`` in all four combinations
still filled the target first). The Actor therefore implements §8 precedence
deterministically only where it *can*: close-time risk exits are evaluated *before*
close-time signal actions, and the same-bar stop/target *quantity* collision that would
over-fill a scale-out is bounded by re-syncing exit quantities each bar. The residual
same-bar stop-vs-target collision with native orders fills target-first, so the two agree
whenever the target is the nearer level from the open and diverge when the stop is; this
is recorded as a known divergence for the parity report.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, cast

import numpy as np
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide, OrderType
from nautilus_trader.model.events import OrderFilled, OrderRejected
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity
from nautilus_trader.model.orders.base import Order
from nautilus_trader.trading.strategy import Strategy, StrategyConfig

from ube.core.cost import CostModel, slipped_price
from ube.core.data import MarketData
from ube.core.errors import EngineError
from ube.core.instrument import allows_short
from ube.core.risk.aux import (
    atr_series_for_exit,
    resolve_vol_for_sizing,
    validate_aux,
)
from ube.core.risk.exits import (
    ATRStop,
    ATRTakeProfit,
    ChandelierExit,
    Exit,
    ExitPlan,
    RiskRewardTP,
    StopLoss,
    TakeProfit,
    TimeExit,
    TouchedLevel,
    TrailingStop,
    exit_atr_config,
    exit_level,
    first_reached_exit,
    level_crossed_at_open,
    level_in_force_at_open,
    open_precedence_exit,
    scale_out_plan,
    touched_fill_price,
)
from ube.core.risk.sizing import (
    SizeModel,
    _check_affordable,
    _entry_fee_rate,
    floor_to_step,
    size_with_capacity,
)

__all__ = [
    "UbeActor",
    "UbeActorConfig",
]

#: The 4-column signal row for "no signal on this bar".
_NO_SIGNAL: tuple[bool, bool, bool, bool] = (False, False, False, False)

def _signal_closes_and_reopens(
    signals: tuple[bool, bool, bool, bool], side: int, allow_short: bool
) -> tuple[bool, int]:
    """What a next_open signal row does to a ``side`` position: ``(closes, reopen_side)``.

    Mirrors :meth:`UbeActor._apply_signal` exactly, so the open pre-emption decision can
    never drift from the signal handling it pre-empts.
    """
    le, lx, se, sx = signals
    if side > 0 and (lx or se):
        return True, (-1 if (se and allow_short) else 0)
    if side < 0 and (sx or le):
        return True, (1 if le else 0)
    return False, 0


#: `RiskConfig.exit` type -> §4.6 exit_reason string.
_EXIT_REASONS: dict[type, str] = {
    TakeProfit: "take_profit",
    ATRTakeProfit: "take_profit",
    RiskRewardTP: "take_profit",
    StopLoss: "stop_loss",
    ATRStop: "atr_stop",
    TrailingStop: "trailing_stop",
    ChandelierExit: "chandelier",
    TimeExit: "time_exit",
}


class UbeActorConfig(StrategyConfig):  # type: ignore[misc]
    """Actor configuration — only msgspec-serializable scalars (requirements §4.2).

    The heavyweight runtime inputs (``market_data``, ``atr_series``, ``sizing``,
    ``exits``) are passed as constructor kwargs so Nautilus never serializes them.
    """

    instrument_id: InstrumentId
    bar_type: BarType
    signal_map: dict[int, tuple[bool, bool, bool, bool]]
    asset_class: str = "crypto_perp"
    #: Bars between the decision bar and the bar whose signal the actor reads. ``0`` for
    #: ``same_close`` (the signal map is unshifted); ``1`` for ``next_close`` / ``next_open``
    #: (the signal map is shifted so the actor acts on the bar *after* the decision). Used
    #: to stamp ``signal_evaluated`` and evaluate close-time triggers on the decision bar.
    decision_bar_offset: int = 0
    #: ``True`` for ``execution_timing="next_open"``: the adapter feeds bars whose close is
    #: the real open, so a market order fills at the open. Under this timing a closing /
    #: reversal signal executes at the open and therefore pre-empts an intra-bar touched
    #: stop/target (which can only be reached *after* the open); the sole exception is a
    #: gap through the level at the open (see :func:`open_precedence_exit` in core.risk).
    fill_at_open: bool = False

    @property
    def signals(self) -> dict[int, tuple[bool, bool, bool, bool]]:
        """The per-bar 4-column signal lookup (convenience alias)."""
        return self.signal_map


@dataclass
class _LiveExit:
    """One working native exit order (a ``touched`` stop or TP limit)."""

    order: Any
    reason: str
    fraction: float
    levels: np.ndarray | None = None
    limit: bool = False


@dataclass
class _Book:
    """The exit book anchored at one position's entry (requirements §6.4)."""

    side: int  # +1 long, -1 short
    entry_bar: int
    entry_price: float
    created_bar: int
    live: dict[str, _LiveExit]  # client_order_id -> exit order
    close_exits: list[tuple[str, float, np.ndarray]]  # (reason, fraction, triggered mask)


class UbeActor(Strategy):  # type: ignore[misc]
    """Translates canonical signals + risk exits into native Nautilus orders."""

    def __init__(
        self,
        config: UbeActorConfig,
        *,
        market_data: MarketData,
        aux_atr: Mapping[str, Any] | None = None,
        sizing: SizeModel | None = None,
        exits: tuple[Exit, ...] = (),
        leverage: float = 1.0,
        cost_model: CostModel | None = None,
    ) -> None:
        super().__init__(config)
        self.instrument_id = config.instrument_id
        self._market_data = market_data
        self._aux_atr = dict(aux_atr) if aux_atr is not None else None
        self._sizing = sizing if sizing is not None else SizeModel()
        # Cost model drives fee-aware sizing (§7.1): the sizer reserves the entry fee so
        # the order can't push the account negative when the venue charges on top.
        self._cost_model = cost_model
        # Exposure multiplier (§3.2): the reference nautilus_trader strategy scales
        # ``capital * leverage``; the adapter forces this to 1.0 for cash accounts.
        self._leverage = float(leverage)
        self._exits = exits
        # Fail fast: ATR-based exits and ``volatility_target`` sizing require their named
        # aux_data series, and raw aux OHLCV must span the data/signal period (§5.2/§6.3).
        self._validate_aux()
        # The volatility estimate for ``volatility_target`` sizing is resolved from the
        # named ``aux_data`` series (§6.3) — never computed from the signal bars.
        self._vol = self._resolve_vol() if self._sizing.kind == "volatility_target" else None

        ts_ns = market_data.timestamps.as_unit("ns").asi8  # type: ignore[attr-defined, unused-ignore]
        self._ts_to_index: dict[int, int] = {
            int(ts_ns[i]): i for i in range(market_data.n_bars)
        }
        # Per-index shifted signal lookup, so the actor can peek at the *next* bar's
        # already-scheduled signal (a decision made no later than this bar — never a price
        # lookahead) to pre-empt an intra-bar stop under ``next_open``.
        self._signal_by_idx: list[tuple[bool, bool, bool, bool]] = [
            config.signal_map.get(int(ts_ns[i]), _NO_SIGNAL)
            for i in range(market_data.n_bars)
        ]
        # Open pre-emption state (next_open only): armed for bar ``_preempt`` with the
        # touched exits that were cancelled and the side to reopen after the open close.
        self._preempt: int | None = None
        self._preempt_touched: list[TouchedLevel] = []
        self._preempt_reopen: int = 0
        self._bar_count = 0
        self._instrument: Any = None
        self._book: _Book | None = None
        self._fill_reasons: dict[str, str] = {}
        #: Shorting is not permitted on long-only asset classes (§4.5). The adapter
        #: rejects such signals up-front (``validate_long_only``); this guard is the
        #: actor's own defence when constructed directly.
        self._allow_short = allows_short(config.asset_class)

        #: Closing-fill client_order_id -> exit_reason (§4.6); read by the adapter.
        self.exit_reasons: dict[str, str] = {}
        #: position_id -> last closing exit_reason (reference netting pattern).
        self.position_reasons: dict[str, str] = {}
        #: bar index -> action string (dropdown for the ledger's signal_evaluated rows).
        self.signal_evaluated: dict[int, str] = {}
        #: client_order_id -> (bar_ns, side ±1, quantity) for every order submitted;
        #: folded into ``order_submitted`` ledger events (§4.6). Holds are not recorded.
        self.order_submitted: dict[str, tuple[int, int, float]] = {}
        #: Set to a message if a market order was rejected (insufficient funds, §4.5).
        self.market_rejection: str | None = None
        #: client_order_id -> realistic fill price override (read by the adapter fold).
        #: A resting stop/target that a bar gaps through fills at that bar's **open**, not
        #: at its trigger level — and an entry-bar exit fires at the touched level / gap
        #: open. The venue books the trigger on a gap, so the fold consults this map
        #: (``touched_fill_price`` is the single source of truth for the price).
        self.fill_prices: dict[str, float] = {}
        #: The most recent ``on_bar`` index — lets the gap-pricing fill hook resolve which
        #: bar an intra-bar venue fill belongs to when its own timestamp is bar-aligned.
        self._current_idx: int = -1

    # -- lifecycle -----------------------------------------------------------

    def on_start(self) -> None:
        self._instrument = self.cache.instrument(self.instrument_id)
        if self._instrument is None:
            raise EngineError(f"instrument {self.instrument_id} is not registered")
        self.subscribe_bars(self.config.bar_type)

    def on_bar(self, bar: Bar) -> None:
        if self.market_rejection is not None:
            raise EngineError(f"market order rejected by the venue: {self.market_rejection}")
        idx = self._index_for(bar)
        self._current_idx = idx
        self._bar_count += 1

        # Under next_open a closing/reversal signal pre-empts an intra-bar touched exit
        # (the signal fills at the open, before any level can be reached); resolve that
        # at the open — gapped level at the open price, else the signal — and skip the
        # regular signal handling for this bar. A stale, unconsumed arm is dropped.
        if self._preempt is not None and self._preempt < idx:
            self._preempt = None
            self._preempt_touched = []
            self._preempt_reopen = 0
        if self._handle_open_preemption(bar, idx):
            self._maybe_arm_open_preemption(idx)
            return

        # A touched exit may have closed the position intra-bar; clean stale siblings
        # so they cannot fill against a later position (§4.5 item 4).
        if self._book is not None and self._open_position() is None:
            self._cancel_live_exits()
            self._book = None

        if self._book is not None and self._open_position() is not None:
            fired = self._close_exit_fired(idx)
            if fired is not None:
                reason, fraction = fired
                self._submit_close(reason, fraction, ts=int(bar.ts_event))
                self._record_signal_evaluation(idx, f"exit_{reason}")
            else:
                self._apply_signal(self._lookup_signal(bar), bar, idx)
        else:
            self._apply_signal(self._lookup_signal(bar), bar, idx)

        self._maintain_exits(bar, idx)
        self._maybe_arm_open_preemption(idx)

    def on_order_filled(self, event: OrderFilled) -> None:
        cid = str(event.client_order_id)
        reason = self._fill_reasons.get(cid)
        if reason is None:
            return
        # Every exit-ordered fill is stamped (§4.6): a scale-out partial and the
        # final closing fill both carry the reason. The fold's last-reason-wins rule
        # keeps the round-trip attribution on the closing fill (ledger._process_fill).
        self.exit_reasons[cid] = reason
        if event.position_id is not None:
            self.position_reasons[str(event.position_id)] = reason
        self._record_gap_fill_price(cid, event.client_order_id, int(event.ts_event))

    def on_order_rejected(self, event: OrderRejected) -> None:
        order = self.cache.order(client_order_id=event.client_order_id)
        if order is not None and order.order_type == OrderType.MARKET:
            detail = getattr(event, "reason", None)
            self.market_rejection = (
                f"{str(event.client_order_id)}: {detail if detail else 'insufficient funds'}"
                f" — market order rejected"
            )
            self.log.error(f"UbeActor market-order rejection: {self.market_rejection}")
        else:
            self.log.warning(
                f"UbeActor non-market order rejected (tolerated): {event.client_order_id}"
            )

    def _record_gap_fill_price(self, cid: str, client_order_id: Any, ts_event: int) -> None:
        """Price a gapped stop/target fill at the bar's open (§8 realism).

        A resting exit that a bar **gaps through** fills at that bar's open, not at its
        trigger level — but the venue books the trigger (``last_px``). Override only the
        gap case: a normal intra-bar touch keeps the venue's fill (its level, possibly
        split across venue partials) so non-gap fills do not regress. ``touched_fill_price``
        (via :func:`level_crossed_at_open`) is the single source of truth for the price.
        """
        if self._book is None:
            return
        live = self._book.live.get(cid)
        if live is None:
            return  # not a live touched exit (an entry, or an entry-bar close already priced)
        idx = self._ts_to_index.get(ts_event)
        if idx is None or not (0 <= idx < self._market_data.n_bars):
            return
        order = self.cache.order(client_order_id=client_order_id)
        if order is None:
            return
        px = order.price if live.limit else order.trigger_price
        if px is None:
            return
        level = float(px.as_double())
        # The exit order is SELL for a long position and BUY for a short one.
        side = 1 if order.side == OrderSide.SELL else -1
        open_price = float(self._market_data.open[idx])
        # Test the level that was resting at this bar's open (the prior bar's), not a
        # path-dependent level that has since ratcheted past the open — that ratchet is not
        # a gap. Fall back to the order's own trigger only when no level array is tracked.
        prior = (
            level_in_force_at_open(live.levels, bar=idx, entry_bar=self._book.entry_bar)
            if live.levels is not None
            else level
        )
        if prior is not None and level_crossed_at_open(
            side=side, open_price=open_price, level=prior, target=live.limit
        ):
            self.fill_prices[cid] = open_price

    # -- entries + signal exits (requirements §6) ------------------------

    def _record_order(self, order: Order, ts: int) -> None:
        """Remember an order so the fold can emit a §4.6 ``order_submitted`` event."""
        side = 1 if order.side == OrderSide.BUY else -1
        self.order_submitted[str(order.client_order_id)] = (
            ts,
            side,
            float(order.quantity.as_double()),
        )

    def _validate_aux(self) -> None:
        """Fail fast if an ATR exit or ``volatility_target`` sizing has no usable series.

        Delegates to the shared :func:`ube.core.risk.aux.validate_aux` so every engine
        applies the same presence and span checks before it runs (§3 fail-fast).
        """
        validate_aux(
            self._exits,
            self._aux_atr,
            sizing=self._sizing,
            data=self._market_data,
        )

    def _resolve_exit_atr(self, cfg: Exit) -> np.ndarray | None:
        """Resolve the ATR series for ``cfg`` via the shared aux resolver (§5.2).

        Returns ``None`` for exits that need no ATR (e.g. ``TrailingStop``); the core
        level functions compute their running extremes from the bars directly.
        """
        if exit_atr_config(cfg) is not None:
            return atr_series_for_exit(cfg, self._aux_atr, self._market_data)
        return None

    def _resolve_vol(self) -> np.ndarray:
        """Resolve the ``volatility_target`` vol estimate via the shared resolver (§6.3)."""
        return resolve_vol_for_sizing(self._sizing, self._aux_atr, self._market_data)

    def _apply_signal(self, signals: tuple[bool, bool, bool, bool], bar: Bar, idx: int) -> None:
        le, lx, se, sx = signals
        position = self._open_position()
        action = "hold"

        if position is not None and position.is_long:
            if lx or se:
                self._submit_close("signal", ts=int(bar.ts_event))
                action = "long_exit"
                if se and self._allow_short:
                    self._open(-1, bar, idx)
                    action = "short_entry"
        elif position is not None and position.is_short:
            if sx or le:
                self._submit_close("signal", ts=int(bar.ts_event))
                action = "short_exit"
                if le:
                    self._open(1, bar, idx)
                    action = "long_entry"
        else:
            if le:
                self._open(1, bar, idx)
                action = "long_entry"
            elif se and self._allow_short:
                self._open(-1, bar, idx)
                action = "short_entry"

        if action != "hold":
            self._record_signal_evaluation(idx, action)

    def _maybe_arm_open_preemption(self, idx: int) -> None:
        """Cancel intra-bar touched exits before a next_open signal acts at the next open.

        Nautilus matches resting stops/limits *intra-bar before* ``on_bar`` runs, so a
        stop touched on the execution bar would close at its level even though the
        closing/reversal signal fills at that bar's **open** (which precedes any intra-bar
        price). To let the open win, the working touched orders are cancelled at the end
        of this bar when the next bar carries such a signal; ``_handle_open_preemption``
        then resolves the open (gap -> level's reason at the open price, else the signal).
        Only ``next_open`` needs this — under ``next_close`` the fill *is* the close, so
        §8's intra-bar-precedes-close-time ordering already holds.
        """
        cfg = cast(UbeActorConfig, self.config)
        if not cfg.fill_at_open or self._book is None:
            return
        book = self._book
        # The position may still be a pending fill on its entry bar (the book is created
        # synchronously in ``_open``, before the fill lands in the cache) — arm off the
        # book then too, so a reversal executing the bar right after entry is pre-empted.
        if self._open_position() is None and book.created_bar != idx:
            return
        nxt = idx + 1
        if nxt >= len(self._signal_by_idx):
            return
        closes, reopen = _signal_closes_and_reopens(
            self._signal_by_idx[nxt], book.side, self._allow_short
        )
        if not closes:
            return
        # Pre-emption resolves the whole position at the open, so it is only valid when the
        # working touched exits are full-close. A partial scale-out take-profit closes a
        # fraction at its level; cancelling it and closing 100% at the open would mislabel
        # that fraction. Leave partials to native matching and skip (the pre-existing path).
        if any(live.fraction < 1.0 - 1e-12 for live in book.live.values()):
            return
        # The trigger Nautilus will match on bar ``nxt`` is the one set at submission (on
        # the entry bar) or ratcheted by ``_maintain_exits`` to ``levels[idx - offset]``.
        level_idx = book.entry_bar if idx == book.entry_bar else idx - int(
            cfg.decision_bar_offset
        )
        touched: list[TouchedLevel] = []
        for live in book.live.values():
            if live.levels is None or not (0 <= level_idx < live.levels.size):
                continue
            level = float(live.levels[level_idx])
            if math.isfinite(level) and level > 0.0:
                touched.append(TouchedLevel(live.reason, level, live.limit))
        if not touched:
            return
        self._cancel_live_exits()
        self._preempt = nxt
        self._preempt_touched = touched
        self._preempt_reopen = reopen

    def _handle_open_preemption(self, bar: Bar, idx: int) -> bool:
        """Resolve signal-vs-touched precedence at this bar's open (next_open timing)."""
        if self._preempt != idx:
            return False
        self._preempt = None
        touched = self._preempt_touched
        reopen = self._preempt_reopen
        self._preempt_touched = []
        self._preempt_reopen = 0
        position = self._open_position()
        if position is None:
            return False
        side = 1 if position.is_long else -1
        resolved = open_precedence_exit(
            side=side,
            open_price=float(bar.open.as_double()),
            touched=touched,
            signal_closes=True,
        )
        if resolved is None:  # signal_closes=True guarantees a result; guard for mypy.
            return False
        reason, _price = resolved
        # The close market order fills at the bar's close, which the adapter sets equal to
        # the real open for next_open — so the exit books at the open, gap or not.
        self._submit_close(reason, ts=int(bar.ts_event))
        action = "long_exit" if side > 0 else "short_exit"
        if reopen != 0:
            self._open(reopen, bar, idx)
            action = "short_entry" if reopen < 0 else "long_entry"
        self._record_signal_evaluation(idx, action)
        return True

    def _record_signal_evaluation(self, idx: int, action: str) -> None:
        """Stamp a signal evaluation on the *decision* bar (never before the first bar)."""
        config = cast(UbeActorConfig, self.config)
        decision_idx = idx - int(config.decision_bar_offset)
        self.signal_evaluated[max(decision_idx, 0)] = action

    def _open(self, side: int, bar: Bar, idx: int) -> None:
        model = self._cost_model
        slip = model.slippage if model is not None else 0.0
        # Sizing and stop/target anchoring use the *slipped* entry reference price —
        # the fill the venue actually books (§8). The fold applies the same adjustment
        # to the fill report's last_px, so the resulting fill price equals ``price``.
        price = float(slipped_price(float(bar.close), side, slip))
        qty = self._entry_quantity(price, idx)
        if qty is None:
            self.log.error(
                f"UbeActor entry skipped at bar {idx}: sizing produced no tradable lot "
                f"(price={price})"
            )
            return
        order = self.order_factory.market(
            self.instrument_id,
            OrderSide.BUY if side > 0 else OrderSide.SELL,
            qty,
        )
        self.submit_order(order)
        self._record_order(order, int(bar.ts_event))
        if self._exits:
            self._setup_book(
                side=side,
                entry_bar=idx,
                entry_price=price,
                size=qty,
                entry_bar_ts=int(bar.ts_event),
            )

    def _entry_quantity(self, price: float, idx: int) -> Quantity | None:
        """Sized entry quantity in tradable units at entry bar ``idx``.

        For ``volatility_target`` the vol estimate is the *entry bar's* value
        (``self._vol[idx]``) — never the whole series or its first element, which
        would silently mis-size every later entry.

        For the fee-aware ``all_in`` / ``equal_weight`` sizers the lot-grid conversion
        floors (never rounds up) and the affordability guard is re-run against the
        **final** quantity (§7.1): ``size_position`` verifies the raw float, but
        ``make_qty`` quantizes to the instrument's size precision and an up-rounded
        quantity could exceed the verified size by up to one lot's notional + fee —
        pushing the account negative and halting the engine silently.
        """
        if price <= 0.0 or self._instrument is None:
            return None
        account = self.cache.account_for_venue(self.instrument_id.venue)
        balance = float(account.balance_total().as_double())
        # Shared buying-power rule (§6.3): allocation sizers spend
        # ``balance * leverage``; volatility_target budgets off the unleveraged balance and
        # is capped by that buying power (a request beyond it raises, never clips).
        leveraged_balance = balance * self._leverage
        vol = self._vol[idx] if self._vol is not None else None
        raw = size_with_capacity(
            self._sizing,
            equity=balance,
            leverage=self._leverage,
            price=price,
            n=1,
            vol=vol,
            cost_model=self._cost_model,
        )
        # §7.1: for the FEE-AWARE all_in / equal_weight sizers the lot-grid conversion
        # must floor (never round up): make_qty quantizes to the instrument's size
        # precision and an up-rounded quantity can exceed the size the affordability
        # guard verified by up to one lot's notional + fee — pushing the account
        # negative and halting the engine silently. The gate is the RESOLVED entry-fee
        # rate (not ``cost_model is not None``): the adapter always supplies a cost
        # model (falling back to per-asset-class defaults), and a zero-rate model has
        # no reserved fees to protect — fee-less runs keep the legacy conversion.
        step = float(self._instrument.size_increment)
        fee_rate = _entry_fee_rate(self._cost_model)
        # Always floor to lot step — matches paper trader (strategy.py:789) and
        # prevents up-rounding 22.745→23 for XAUUSD fixed_fraction. Fee-aware
        # guard is a subset; all sizers must respect lot grid.
        tradable = (
            float(floor_to_step(raw, step))
            if math.isfinite(step) and step > 0.0
            else raw
        )
        try:
            qty = self._instrument.make_qty(tradable)
        except ValueError:
            return None
        final_units = float(qty.as_double())
        if final_units <= 0.0:
            return None
        # Re-verify with the FINAL venue-quantized quantity (§7.1): nothing after the
        # in-sizer guard may push the outlay past capital without a loud error.
        # Zero-fee runs keep legacy semantics (the venue tolerates a sub-lot notional
        # overhang; there is no fee to turn it into a shortfall).
        if fee_rate > 0.0:
            _check_affordable(
                leveraged_balance,
                price,
                np.asarray([final_units], dtype=np.float64),
                self._cost_model,
            )
        return qty

    def _submit_close(self, reason: str, fraction: float = 1.0, ts: int | None = None) -> None:
        """Submit a reduce-only market close of ``fraction`` of the remaining position.

        A full close (``fraction >= 1.0`` — stops and time exits, §6.4) cancels the
        exit book and closes the position outright. A scale-out partial
        (``fraction < 1.0`` — a take-profit slice) closes only that slice with a
        reduce-only market order and leaves the book alive so the sibling stops
        keep protecting the remainder (§6.4).

        ``ts`` is the submission bar's event timestamp (for the ``order_submitted`` fold).
        """
        position = self._open_position()
        if position is None:
            return
        remaining = float(position.quantity)
        qty = self._scaled_quantity_from(remaining, fraction)
        if qty is None or float(qty.as_double()) <= 0.0:
            return
        if fraction >= 1.0:
            self._cancel_live_exits()
        order = self.order_factory.market(
            self.instrument_id,
            OrderSide.SELL if position.is_long else OrderSide.BUY,
            qty,
            reduce_only=True,
        )
        self.submit_order(order)
        if ts is not None:
            self._record_order(order, ts)
        self._fill_reasons[str(order.client_order_id)] = reason
        if fraction >= 1.0:
            self._book = None

    # -- exit book (requirements §6.4) ----------------------------------------

    def _setup_book(
        self, *, side: int, entry_bar: int, entry_price: float, size: Quantity, entry_bar_ts: int
    ) -> None:
        # Resolve each exit's ATR series independently (§5.2): a named aux_data series
        # if supplied, else ATR computed from the bars at the exit's period. Reuses the
        # core scale_out_plan/exit_level helpers (calling, not modifying, core).
        sub_plans = [
            scale_out_plan(
                (cfg,),
                market_data=self._market_data,
                side=side,
                entry_price=entry_price,
                entry_bar=entry_bar,
                atr_series=self._resolve_exit_atr(cfg),
            )
            for cfg in self._exits
        ]
        plan = ExitPlan(
            fractions=tuple(p.fractions[0] for p in sub_plans),
            triggered=tuple(p.triggered[0] for p in sub_plans),
        )
        book = _Book(
            side=side,
            entry_bar=entry_bar,
            entry_price=entry_price,
            created_bar=entry_bar,
            live={},
            close_exits=[],
        )
        actor_cfg = cast(UbeActorConfig, self.config)
        # Full-close touched exits the *entry bar* already reached (next_open only — the
        # position fills at this bar's open, so its later high/low can touch a level before
        # Nautilus activates resting orders). Collected here, fired after the book is set.
        entry_candidates: list[tuple[str, float, float]] = []
        for j, cfg in enumerate(self._exits):
            reason = _EXIT_REASONS[type(cfg)]
            fraction = float(plan.fractions[j])
            if isinstance(cfg, TimeExit) or getattr(cfg, "trigger", None) == "close":
                book.close_exits.append((reason, fraction, plan.triggered[j]))
                continue
            levels = exit_level(
                cfg,
                market_data=self._market_data,
                side=side,
                entry_price=entry_price,
                entry_bar=entry_bar,
                atr_series=self._resolve_exit_atr(cfg),
            )
            exit_side = OrderSide.SELL if side > 0 else OrderSide.BUY
            is_tp = isinstance(cfg, (TakeProfit, ATRTakeProfit, RiskRewardTP))
            if (
                actor_cfg.fill_at_open
                and fraction >= 1.0 - 1e-12
                and bool(plan.triggered[j][entry_bar])
            ):
                lvl = float(levels[entry_bar])
                if math.isfinite(lvl) and lvl > 0.0:
                    entry_candidates.append(
                        (
                            reason,
                            lvl,
                            touched_fill_price(
                                side=side,
                                open_price=float(self._market_data.open[entry_bar]),
                                level=lvl,
                                target=is_tp,
                                # The entry bar: nothing was resting at its open, so a
                                # path-dependent level that ratcheted past the open fills
                                # at the level, not the open.
                                prior_level=None,
                            ),
                        )
                    )
            if isinstance(cfg, (TakeProfit, ATRTakeProfit, RiskRewardTP)):
                target = float(levels[entry_bar])
                oqty = self._scaled_quantity(size, fraction)
                if oqty is None:
                    continue
                order = self.order_factory.limit(
                    self.instrument_id,
                    exit_side,
                    oqty,
                    price=self._fmt_price(target),
                    reduce_only=True,
                )
                self.submit_order(order)
                self._record_order(order, entry_bar_ts)
                self._fill_reasons[str(order.client_order_id)] = reason
                book.live[str(order.client_order_id)] = _LiveExit(
                    order=order, reason=reason, fraction=fraction, levels=levels, limit=True
                )
            else:
                # StopLoss / ATRStop / TrailingStop / Chandelier: a native stop_market
                # whose trigger is placed at the entry-bar level, then ratcheted by
                # _maintain_exits on each later bar. The initial trigger must be *outside*
                # the market at submission (the venue rejects a stop already "in the
                # market", probe-verified on Nautilus 1.221.0), so the entry-bar level —
                # not the next bar's — is used (levels[entry_bar + 1] only exists once
                # bar entry_bar+1 has completed).
                target = float(levels[entry_bar])
                order = self.order_factory.stop_market(
                    self.instrument_id,
                    exit_side,
                    size,
                    trigger_price=self._fmt_price(target),
                    reduce_only=True,
                )
                self.submit_order(order)
                self._record_order(order, entry_bar_ts)
                self._fill_reasons[str(order.client_order_id)] = reason
                book.live[str(order.client_order_id)] = _LiveExit(
                    order=order, reason=reason, fraction=1.0, levels=levels
                )
        self._book = book
        if entry_candidates:
            self._fire_entry_bar_exit(entry_candidates, side, entry_bar, size, entry_bar_ts)

    def _fire_entry_bar_exit(
        self,
        candidates: list[tuple[str, float, float]],
        side: int,
        entry_bar: int,
        size: Quantity,
        ts: int,
    ) -> None:
        """Close on the entry bar under ``next_open`` (§8 realism).

        Under ``next_open`` the position fills at the entry bar's open, so that bar's
        high/low can already reach a full-close stop/target — yet Nautilus only activates
        resting orders from the *next* bar. Submit the close now: the BUY entry and this
        reduce-only close both fill at the bar's close (the adapter sets it equal to the
        real open), and ``touched_fill_price`` prices the exit (gap → open, else the level).
        The winner is the level nearest the open (``first_reached_exit``); a partial
        scale-out is left to native matching.
        """
        open_price = float(self._market_data.open[entry_bar])
        pick = first_reached_exit([c[1] for c in candidates], open_price=open_price)
        reason, _lvl, price = candidates[0 if pick is None else pick]
        # Drop the just-submitted native exits so they cannot fill against a later position.
        self._cancel_live_exits()
        exit_side = OrderSide.SELL if side > 0 else OrderSide.BUY
        order = self.order_factory.market(
            self.instrument_id, exit_side, size, reduce_only=True
        )
        self.submit_order(order)
        self._record_order(order, ts)
        cid = str(order.client_order_id)
        self._fill_reasons[cid] = reason
        self.fill_prices[cid] = price
        self._book = None

    def _close_exit_fired(self, idx: int) -> tuple[str, float] | None:
        """§8 close-time risk exits (evaluated at the bar close, in configured order).

        Returns the first exit whose triggered mask is set on this bar as its
        ``(reason, fraction)`` and **pops** it — a fired close exit is consumed exactly
        once. The pop matters because a scale-out partial closes only a fraction of the
        position (the book stays alive) and must not re-fire on every later bar.

        Returns:
            The ``(reason, fraction)`` of the first fired close exit, or ``None``.
        """
        if self._book is None:
            return None
        n = self._market_data.n_bars
        if idx <= self._book.entry_bar:
            return None
        # The execution bar is ``idx``; the decision that fires here was made on
        # ``idx - offset`` (offset 0 for same_close, 1 for next_close/next_open).
        decision_idx = idx - int(cast(UbeActorConfig, self.config).decision_bar_offset)
        if decision_idx < 0 or decision_idx >= n:
            return None
        for i in range(len(self._book.close_exits)):
            reason, fraction, triggered = self._book.close_exits[i]
            if bool(triggered[decision_idx]):
                self._book.close_exits.pop(i)
                return reason, fraction
        return None

    def _maintain_exits(self, bar: Bar, idx: int) -> None:
        """Re-sync quantities to the remaining position and ratchet stop triggers.

        Skipped on the entry bar itself (the position is not in the cache until the
        same-bar close fills) — exit quantities are already correct at submission.
        """
        if self._book is None or self._book.created_bar == idx:
            return
        position = self._open_position()
        if position is None:
            return
        remaining = float(position.quantity)
        n = self._market_data.n_bars
        working = {
            str(o.client_order_id): o
            for o in self.cache.orders_open(instrument_id=self.instrument_id)
        }
        for cid, live in list(self._book.live.items()):
            order = working.get(cid)
            if order is None:
                continue
            new_qty = self._scaled_quantity_from(remaining, live.fraction)
            if new_qty is None or float(new_qty.as_double()) <= 0.0:
                self.cancel_order(order)
                self._book.live.pop(cid, None)
                continue
            # Ratchet from the decision bar's level, never the execution bar's close:
            # with next_close/next_open the actor acts one bar after the decision.
            decision_idx = idx - int(
                cast(UbeActorConfig, self.config).decision_bar_offset
            )
            target = None
            if live.levels is not None and 0 <= decision_idx < n:
                target = self._fmt_price(float(live.levels[decision_idx]))
            qty_same = float(order.quantity.as_double()) == float(new_qty.as_double())
            if live.limit:
                # A limit take-profit is re-priced to the moving core level (an ATR
                # take-profit moves with ATR); a fixed TakeProfit's level never changes.
                target_same = target is None or (
                    order.price is not None
                    and float(order.price.as_double()) == float(target)
                )
                price_kw = "price"
            else:
                target_same = target is None or (
                    order.trigger_price is not None
                    and float(order.trigger_price.as_double()) == float(target)
                )
                price_kw = "trigger_price"
            if qty_same and target_same:
                continue
            try:
                if target is not None and not qty_same:
                    self.modify_order(
                        order, quantity=new_qty, **{price_kw: target}
                    )
                elif target is not None:
                    self.modify_order(order, **{price_kw: target})
                elif not qty_same:
                    self.modify_order(order, quantity=new_qty)
            except Exception:  # noqa: BLE001 — a rejected modify is non-fatal here.
                self.log.warning(
                    f"UbeActor failed to maintain exit {cid} (order no longer modifiable)"
                )

    # -- shared helpers -------------------------------------------------------

    def _lookup_signal(self, bar: Bar) -> tuple[bool, bool, bool, bool]:
        cfg = cast(UbeActorConfig, self.config)
        return cfg.signal_map.get(int(bar.ts_event), _NO_SIGNAL)

    def _index_for(self, bar: Bar) -> int:
        ts = int(bar.ts_event)
        idx = self._ts_to_index.get(ts)
        if idx is None:
            # A genuine data/logic error: the engine delivered a bar whose timestamp does
            # not match any input bar. Guessing "the bar after the last one" would compute
            # against the wrong bar's data, so fail loudly instead of silently.
            raise EngineError(
                f"bar timestamp {ts} not found in the known bar index "
                f"({len(self._ts_to_index)} bars); the engine produced a bar that does "
                "not correspond to any input bar"
            )
        return idx

    def _open_position(self) -> Any | None:
        positions = self.cache.positions_open(instrument_id=self.instrument_id)
        return positions[0] if positions else None

    def _cancel_live_exits(self) -> None:
        """Cancel every still-working risk order in the book (stale-sibling rule)."""
        if self._book is None:
            return
        working = {
            str(o.client_order_id): o
            for o in self.cache.orders_open(instrument_id=self.instrument_id)
        }
        for cid, live in list(self._book.live.items()):
            # Prefer the cache's accepted order object. But an exit submitted in the same
            # ``on_bar`` (an entry bar whose very next bar pre-empts) is not yet in the
            # cache when we cancel — fall back to the order we submitted, so the cancel
            # reaches the venue before the next bar's matching and the stop cannot fill.
            order = working.get(cid)
            if order is None:
                order = live.order
            try:
                self.cancel_order(order)
            except Exception:  # noqa: BLE001 — already-completed orders just warn.
                continue
        self._book.live.clear()

    def _scaled_quantity(self, size: Quantity, fraction: float) -> Quantity | None:
        return self._scaled_quantity_from(float(size.as_double()), fraction)

    def _scaled_quantity_from(self, remaining: float, fraction: float) -> Quantity | None:
        try:
            return self._instrument.make_qty(remaining * fraction)
        except ValueError:
            return None

    def _fmt_price(self, value: float) -> Price:
        precision = int(self._instrument.price_precision)
        return Price.from_str(f"{value:.{precision}f}")
