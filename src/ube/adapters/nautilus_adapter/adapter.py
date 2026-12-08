"""NautilusTrader engine adapter (§4.5).

:class:`NautilusAdapter` is the concrete :class:`~ube.adapters.base.EngineAdapter` that
runs one canonical backtest on NautilusTrader's ``BacktestEngine`` and folds the
engine's fills/positions back into the canonical event ledger (§4.6), producing a
:class:`~ube.core.result.BacktestResult`.

Translation summary (requirements §4.6):

* **Signals + exits** — the canonical 4-column :class:`~ube.core.signals.Signals` and
  :class:`RiskConfig.exit` levels are injected into Nautilus via :class:`UbeActor`
  (native orders); the core trigger rule computes the levels, Nautilus performs the
  fill simulation (§8).
* **Fees** — the core :class:`~ube.core.cost.CostModel` drives everything. Its
  ``commission`` is folded into both the instrument's ``maker_fee`` and
  ``taker_fee`` at construction (an explicit ``maker_fee`` / ``taker_fee`` engine
  override wins over the cost model). Nautilus then charges the fee per fill, and the
  fold books each fill's ``commission`` into the ledger as a ``commission`` event —
  the canonical trade/equity math applies it identically to the core cost functions.
* **Slippage** — the ``slippage`` rate is an adverse *price-level* adjustment
  (:func:`~ube.core.cost.slipped_price`), applied uniformly to every fill price in the
  fold: a BUY books at ``price * (1 + slippage)``, a SELL at ``price * (1 - slippage)``,
  whether the fill is an entry, a normal risk-exit, or an intra-bar stop/gap fill.
  The actor sizes entries and anchors stop/target levels against the slipped entry
  price, so the reported fill prices are the slipped ones (§8).
* **Carry** — ``funding`` / ``borrow`` rates have no native Nautilus equivalent, so
  the adapter derives ``funding_payment`` events directly from the core
  :func:`~ube.core.ledger.funding_payments` generator, aligned per bar (§24).
* **Ledger fold** — the actor records ``signal_evaluated`` (per-bar action strings for
  real entries/exits/flips only — holds are never emitted), ``order_submitted`` (one
  entry per order the actor actually placed, carrying the order_id/side/quantity at the
  submission bar), ``exit_reasons`` (closing-fill client_order_id → §4.6 reason) and
  ``position_reasons``; the adapter folds those plus the fills/positions reports into
  ``LedgerEvent``\\ s sorted by timestamp — ``signal_evaluated``, ``order_submitted``,
  ``fill`` (with the closing fill's ``exit_reason``), ``commission``,
  ``position_change`` (reconstructed from the fills' running net position, so scale-out
  partials move the position), and ``funding_payment`` — preceded by a ``cash_movement``
  book of the starting balance at the first bar (§4.6 step 4).
* **Result** — :meth:`~ube.core.result.BacktestResult.from_ledger` derives the
  ``trades`` / ``positions`` / ``equity_curve`` views once (§4.6).

Parity tolerance note (§8, §15): the parity contract is *aggregate* — realized P&L,
exit-reason attribution, and round-trip timing — never per-fill minutiae, because
Nautilus's bar-adaptive fill model legitimately differs from the core simulation:

* One logical market order can produce **multiple sub-fills** whose exact quantities
  depend on the bar's range and volume (e.g. ``0.25 @ 65000.0 + 1.288 @ 65000.1`` for a
  single order); the ledger folds them, and the *trade* math (entry/exit average,
  ``net_pnl``) is engine-stable.
* A **touched** stop/target fills at the trigger/target price, whereas the reference
  (native ``trailing_stop_market``) fills at the triggering bar's close — so a
  per-fill price can differ between engines by up to the intra-bar range. Aggregate
  realized P&L and ``exit_reason`` are the locked parity numbers.
* On a bar crossing **both** a stop and a target, Nautilus fills the limit (target)
  *first*; no ``BacktestVenueConfig`` flag flips this (probe-verified on 1.221.0).
  §8 instead resolves the collision by which level the bar reached first (nearest its
  open), so the two agree when the target is the nearer level and diverge when the stop
  is; the actor honours §8 precedence for close-time exits and documents this as a
  residual divergence for the parity report.
* Fees: ``commission`` is folded into the instrument's ``maker_fee`` /
  ``taker_fee``, so Nautilus charges per fill; ``funding`` / ``borrow`` have no native
  equivalent and are re-derived from the core ``CostModel`` by
  :func:`~ube.core.ledger.funding_payments`. Rounding can differ from a purely
  core-computed schedule by sub-cent amounts.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from decimal import Decimal
from typing import Any, cast

import numpy as np
from nautilus_trader.backtest.engine import BacktestEngine
from nautilus_trader.config import BacktestEngineConfig, LoggingConfig
from nautilus_trader.model.enums import AccountType, OmsType
from nautilus_trader.model.identifiers import Venue
from nautilus_trader.model.objects import Currency, Money

from ube.adapters.base import EngineAdapter
from ube.adapters.nautilus_adapter.actor import UbeActor, UbeActorConfig
from ube.adapters.nautilus_adapter.adapt_data import to_nautilus_bars, to_signal_map
from ube.adapters.nautilus_adapter.instrument_map import build_instrument
from ube.adapters.nautilus_adapter.overrides import (
    DEFAULT_OMS_TYPE,
    DEFAULT_STARTING_BALANCE,
    DEFAULT_VENUE,
    validate_overrides,
)
from ube.core.config import BacktestConfig
from ube.core.cost import CostModel, fill_cost, resolve_cost_model, slipped_price
from ube.core.data import MarketData, resolve_price_precision
from ube.core.errors import (
    ConfigError,
    DataShapeError,
    EngineError,
    InvalidSignalError,
)
from ube.core.execution import shift_signals
from ube.core.fx import stablecoin_peg_rate, warn_stablecoin_peg
from ube.core.instrument import (
    resolve_funding_interval_hours,
    resolve_settlement_currency,
)
from ube.core.ledger import EventLedger, EventType, FXSeries, LedgerEvent, funding_payments
from ube.core.result import BacktestResult
from ube.core.signals import Signals, validate_long_only

__all__ = ["NautilusAdapter"]

#: Stable sort rank per event type within a timestamp (so same-bar events fold in a
#: canonical order: evaluation -> order_submitted -> fills -> commissions ->
#: positions -> carry).
_KIND_RANK: dict[EventType, int] = {
    EventType.CASH_MOVEMENT: 0,
    EventType.SIGNAL_EVALUATED: 0,
    EventType.ORDER_SUBMITTED: 0,
    EventType.FILL: 1,
    EventType.COMMISSION: 2,
    EventType.POSITION_CHANGE: 3,
    EventType.FUNDING_PAYMENT: 4,
}


def _synthetic_fx_rates(
    overrides: Mapping[str, Any], index: np.ndarray
) -> dict[str, FXSeries]:
    """Build explicit FX curves from the ``synthetic_rates`` family of engine
    overrides (declared by the caller, no API calls).

    Accepted shapes mirror the nautilus-cache synthetic rates: a ``{pair: rate}``
    mapping (``"USDUSDT"``, ``"USD/USDT"`` or ``"USD_USDT"``) or a list of
    ``{"pair": ..., "rate": ...}`` mappings, read from the first declared of
    ``synthetic_rates`` / ``fixed_conversions`` / ``currency_fx`` / ``fx_rates``.
    Each 6-letter pair also registers its inverse at ``1/rate`` unless the
    inverse is explicitly declared. Malformed entries raise ``ConfigError`` —
    rates are never guessed (§4.7). Returns ``{}`` when nothing is declared, in
    which case downstream ``trade_table`` / ``equity_curve`` lookups behave
    exactly as before (missing pairs still raise ``FXRateUnavailableError``).
    """
    raw = (
        overrides.get("synthetic_rates")
        or overrides.get("fixed_conversions")
        or overrides.get("currency_fx")
        or overrides.get("fx_rates")
    )
    if raw is None:
        return {}
    if isinstance(raw, Mapping):
        items = list(raw.items())
    elif isinstance(raw, (list, tuple)):
        items = []
        for entry in raw:
            if not isinstance(entry, Mapping):
                raise ConfigError(
                    "engine override synthetic rates list entries must be "
                    f"mappings, got {type(entry).__name__}"
                )
            pair = entry.get("pair") or entry.get("symbol")
            rate = entry.get("rate", entry.get("value"))
            items.append((pair, rate))
    else:
        raise ConfigError(
            "engine override synthetic rates must be a {pair: rate} mapping or a "
            f"list of {{pair, rate}} mappings, got {type(raw).__name__}"
        )
    pairs: dict[str, float] = {}

    def _split(pair_str: Any) -> tuple[str, str]:
        # "USD/USDT", "USD_USDT", "USD-USDT" -> ("USD", "USDT"). Bare
        # concatenation needs length knowledge because USDT has 4 letters
        # ("USDUSDT" is 7 chars, not 6).
        text = str(pair_str or "").strip().upper()
        parts = [p for p in re.split(r"[\s/_\-:]+", text) if p]
        if len(parts) == 2:
            c1, c2 = parts
        elif len(parts) == 1 and text.isalpha():
            if len(text) == 6:
                c1, c2 = text[:3], text[3:]
            elif len(text) == 7 and text.startswith("USDT"):
                c1, c2 = text[:4], text[4:]
            elif len(text) == 7 and text.endswith("USDT"):
                c1, c2 = text[:-4], text[-4:]
            else:
                raise ConfigError(
                    f"engine override synthetic rate pair {pair_str!r} must be "
                    "two currency codes (e.g. 'USDUSDT' or 'USD/USDT')"
                )
        else:
            raise ConfigError(
                f"engine override synthetic rate pair {pair_str!r} must be "
                "two currency codes (e.g. 'USDUSDT' or 'USD/USDT')"
            )
        if not (c1.isalpha() and c2.isalpha() and 3 <= len(c1) <= 4 and 3 <= len(c2) <= 4):
            raise ConfigError(
                f"engine override synthetic rate pair {pair_str!r} must be "
                "two 3-4 letter currency codes"
            )
        return c1, c2

    quoted: dict[str, tuple[str, str, float]] = {}
    for pair_str, rate in items:
        _bad_rate = (
            isinstance(rate, bool)
            or not isinstance(rate, (int, float))
            or not np.isfinite(rate)
            or rate <= 0
        )
        if _bad_rate:
            raise ConfigError(
                f"engine override synthetic rate for {pair_str!r} must be a "
                f"positive finite number, got {rate!r}"
            )
        c1, c2 = _split(pair_str)
        quoted[c1 + c2] = (c1, c2, float(rate))
    for key, (_c1, _c2, _r) in list(quoted.items()):
        pairs[key] = _r
        if _c2 + _c1 not in quoted:
            pairs[_c2 + _c1] = 1.0 / _r
    grid = np.asarray(index, dtype=np.int64)
    return {key: FXSeries(index=grid, rate=np.full(len(grid), r)) for key, r in pairs.items()}


class NautilusAdapter(EngineAdapter):
    """Adapter for the NautilusTrader backtesting engine."""

    def run(
        self,
        data: MarketData,
        signals: Signals,
        config: BacktestConfig,
        *,
        aux_data: Mapping[str, Any] | None = None,
    ) -> BacktestResult:
        """Run a backtest via NautilusTrader (§4.5).

        Args:
            data: The single-instrument OHLCV bars for the traded instrument.
            signals: The 4-column entry/exit signals on the same bar grid as ``data``.
            config: The full :class:`~ube.core.config.BacktestConfig` (instrument, cost,
                risk/exits, benchmark, engine overrides).
            aux_data: Optional derived-series map referenced by name from exit configs
                (§5.2) and from ``volatility_target`` sizing (§6.3) — e.g.
                ``{"atr_12h": <array>}`` for ``ATRStop(atr="atr_12h")`` or
                ``{"vol_1d": <array>}`` for ``SizeModel(..., vol="vol_1d")``. A
                ``MarketData`` value is turned into ATR (or ``ATR/price`` for vol)
                internally; a precomputed array is used verbatim. A referenced name
                that is absent is a ``ConfigError`` — the library never derives ATR or
                volatility from the signal ``data`` bars. A flat ``name -> value`` map
                for a single instrument.

        Returns:
            The canonical :class:`~ube.core.result.BacktestResult`.

        Raises:
            DataShapeError: ``data`` is not a :class:`~ube.core.data.MarketData`
                (or has fewer than two bars — no bar period to derive, §15).
            InvalidSignalError: ``signals`` is not a
                :class:`~ube.core.signals.Signals`, its rows do not match
                ``data``'s bar count, or it shorts a long-only instrument
                (``crypto_spot`` — §4.5).
            ConfigError: ``config`` is not a :class:`~ube.core.config.BacktestConfig`.
            EngineError: The underlying Nautilus backtest failed (original preserved).
        """
        if not isinstance(data, MarketData):
            raise DataShapeError(
                "NautilusAdapter.run expects a MarketData of bars; "
                f"got {type(data).__name__}"
            )
        if not isinstance(signals, Signals):
            raise InvalidSignalError(
                "NautilusAdapter.run expects canonical Signals; "
                f"got {type(signals).__name__}"
            )
        if not isinstance(config, BacktestConfig):
            raise ConfigError(
                "NautilusAdapter.run expects a BacktestConfig; "
                f"got {type(config).__name__}"
            )
        if signals.n_bars != data.n_bars:
            raise InvalidSignalError(
                f"signals cover {signals.n_bars} bars but market data has "
                f"{data.n_bars}; signal rows must be row-aligned with bars"
            )

        # A long-only instrument cannot express a short signal (§4.5) — reject
        # before any engine work rather than letting the actor silently drop it.
        validate_long_only(signals, config.instrument.asset_class)

        # §6.1 execution timing. Signals are decision-time: a flag on bar ``t`` is a
        # decision made at that bar's close. Nautilus fills a market order submitted in
        # ``on_bar`` at the bar's close, so:
        #   * ``same_close`` — read the frame unshifted; act and fill at close ``t``.
        #   * ``next_close`` — shift one bar; act on bar ``t+1`` and fill at close ``t+1``.
        #   * ``next_open``  — shift one bar and feed execution bars whose close is the
        #     real open, so the same-bar market fill lands on open ``t+1``.
        timing = config.execution_timing
        decision_offset = 0 if timing == "same_close" else 1
        exec_signals = signals if decision_offset == 0 else shift_signals(signals, timing)
        fill_price_source = "open" if timing == "next_open" else "close"

        overrides = validate_overrides(config.engine_overrides)
        cost_model = (
            config.cost_model
            if config.cost_model is not None
            else resolve_cost_model(config.instrument)
        )

        # Fold commission only into the instrument fees (§5.3); an explicit
        # maker_fee/taker_fee override wins over the resolved cost model. Slippage is a
        # price-level adjustment (:func:`ube.core.cost.slipped_price`), applied to each
        # fill price in the fold below — never a fee.
        fee_overrides = dict(overrides)
        rate = cost_model.commission
        fee_overrides.setdefault("maker_fee", rate)
        fee_overrides.setdefault("taker_fee", rate)

        # Leverage (§3.2 single source of truth): it lives on ``SizeModel`` and is the
        # exposure multiplier applied to the order quantity. The venue's margin capacity
        # must cover that exposure, so the *effective* margin leverage is the larger of
        # the sizing leverage and any ``engine_overrides["leverage"]`` (the legacy margin
        # knob). When neither is set, ``_margin`` keeps its reference default (0.2 -> 5x).
        sizing_leverage = float(config.risk.sizing.leverage)
        override_leverage = float(overrides.get("leverage", 0.0) or 0.0)
        margin_leverage = 0.0
        if sizing_leverage > 1.0:
            margin_leverage = sizing_leverage
        if override_leverage > 0.0:
            margin_leverage = max(margin_leverage, override_leverage)
        if margin_leverage > 0.0:
            fee_overrides["leverage"] = margin_leverage

        build = build_instrument(config.instrument, fee_overrides)
        # Resolution-aware price precision: nautilus requires bar OHLC precision to equal
        # the instrument's, so keep that precision, but never let a coarse config tick
        # (e.g. 0.1) round away digits the data actually carries (BTC 2 dp, 0.00329 5 dp).
        instrument_pp = int(build.instrument.price_precision)
        data_pp = resolve_price_precision(data, instrument_pp)
        if data_pp > instrument_pp:
            fee_overrides = dict(fee_overrides)
            fee_overrides["price_precision"] = data_pp
            fee_overrides["price_increment"] = f"{10**-data_pp:.{data_pp}f}"
            build = build_instrument(config.instrument, fee_overrides)
        # The ledger tags every event with the canonical symbol (§4.6), not the
        # venue-qualified Nautilus ``InstrumentId`` (``build.instrument_id`` is still
        # used below for the actor, which needs the venue to place native orders).
        instrument_id = config.instrument.symbol
        bars, bar_type = to_nautilus_bars(
            data, build, fill_price_source=fill_price_source
        )
        signal_map = to_signal_map(data, exec_signals)
        settlement = resolve_settlement_currency(config.instrument)

        # Cash accounts cannot be leveraged: the reference nautilus_trader forces
        # leverage to 1.0 for cash, so mirror that here (§3.2).
        _acct = overrides.get("account_type", "margin")
        actor_leverage = 1.0 if _acct == "cash" else sizing_leverage

        actor = UbeActor(
            UbeActorConfig(
                instrument_id=build.instrument_id,
                bar_type=bar_type,
                signal_map=signal_map,
                asset_class=config.instrument.asset_class,
                decision_bar_offset=decision_offset,
                fill_at_open=(timing == "next_open"),
            ),
            market_data=data,
            sizing=config.risk.sizing,
            exits=config.risk.exit,
            aux_atr=aux_data,
            leverage=actor_leverage,
            cost_model=cost_model,
        )

        venue = Venue(str(overrides.get("venue", DEFAULT_VENUE)))
        oms_type = (
            OmsType.NETTING
            if overrides.get("oms_type", DEFAULT_OMS_TYPE) == "NETTING"
            else OmsType.HEDGING
        )
        account_type = (
            AccountType.MARGIN
            if overrides.get("account_type", "margin") == "margin"
            else AccountType.CASH
        )
        starting_balance = float(
            overrides.get("starting_balance", DEFAULT_STARTING_BALANCE)
        )
        currency = Currency.from_str(settlement)

        try:
            # ube reports failures through EngineError exceptions, not the Nautilus
            # console log, so silence even ERROR chatter (e.g. the intentional
            # cash-account short rejection in tests) that would otherwise pollute
            # backtest output as a scary traceback.
            engine = BacktestEngine(
                config=BacktestEngineConfig(logging=LoggingConfig(log_level="OFF"))
            )
            engine.add_venue(
                venue,
                oms_type,
                account_type,
                [Money(Decimal(str(starting_balance)), currency)],
                base_currency=currency,
            )
            from ube.adapters.nautilus_adapter.overrides import apply_synthetic_rates

            kernel = getattr(engine, "kernel", None)
            cache = getattr(kernel, "cache", None)
            if cache is not None:
                apply_synthetic_rates(
                    cache,
                    overrides,
                    settlement,
                    config.base_currency,
                )
            engine.add_instrument(build.instrument)
            engine.add_data(bars)
            engine.add_strategy(actor)
            engine.run()
        except Exception as exc:  # noqa: BLE001 — wrap whatever Nautilus raised.
            if not isinstance(exc, EngineError):
                raise EngineError(f"nautilus backtest failed: {exc}") from exc
            raise

        # A market-order rejection raised inside the per-bar loop only fires if a later bar
        # calls on_bar again (which re-checks market_rejection). A rejection on the very
        # last bar has no subsequent on_bar, so surface it here — otherwise the run reports
        # as fully successful while silently missing the trade that should have happened.
        if actor.market_rejection is not None:
            raise EngineError(f"market order rejected by the venue: {actor.market_rejection}")

        try:
            ledger = self._fold(
                engine,
                actor=actor,
                data=data,
                config=config,
                cost_model=cost_model,
                instrument_id=instrument_id,
                settlement=settlement,
                starting_balance=starting_balance,
            )
        finally:
            engine.dispose()

        # Declared synthetic rates (if any) become the explicit FXSeries that
        # from_ledger/trade_table/equity_curve consume — the nautilus-cache
        # mark rates registered above do NOT feed those lookups. Absent a
        # declaration the dict is empty and missing pairs raise as before (§4.7).
        _grid = np.asarray(data.timestamps.as_unit("ns").asi8, dtype=np.int64)  # type: ignore[attr-defined, unused-ignore]
        fx_rates = _synthetic_fx_rates(overrides, _grid)
        # Auto-seed a 1:1 USD/USDT rate when the instrument settles in USD
        # but the account base currency is USDT (or vice-versa). USDT is a
        # USD-pegged stablecoin; the assumption is announced with a UserWarning
        # (see ube.core.fx) and only fills pairs absent from the already-declared
        # overrides — explicit rates always win.
        _sc = settlement.strip().upper()
        _bc = str(config.base_currency or "").strip().upper()
        peg = stablecoin_peg_rate(_sc, _bc)
        if peg is not None:
            seeded = False
            fx_rates = dict(fx_rates)
            for key in (_sc + _bc, _bc + _sc):
                if key not in fx_rates:
                    fx_rates[key] = FXSeries(index=_grid, rate=np.full(len(_grid), peg))
                    seeded = True
            if seeded:
                warn_stablecoin_peg(_sc, _bc, engine="nautilus")
        return BacktestResult.from_ledger(
            ledger,
            config,
            market_data={instrument_id: data},
            instruments={instrument_id: config.instrument},
            fx_rates=fx_rates,
        )

    # ------------------------------------------------------------------
    # Ledger fold (§4.6).
    # ------------------------------------------------------------------

    def _fold(
        self,
        engine: BacktestEngine,
        *,
        actor: UbeActor,
        data: MarketData,
        config: BacktestConfig,
        cost_model: CostModel,
        instrument_id: str,
        settlement: str,
        starting_balance: float,
    ) -> EventLedger:
        """Fold Nautilus reports + the actor's records into a canonical ledger."""
        multiplier = (
            1.0
            if config.instrument.contract_multiplier is None
            else float(config.instrument.contract_multiplier)
        )
        bar_ts = _bar_timestamps_ns(data)

        sorted_events: list[tuple[int, int, int, LedgerEvent]] = []
        seq = 0

        def _add(event: LedgerEvent, ts: int) -> None:
            nonlocal seq
            sorted_events.append((int(ts), _KIND_RANK[event.event_type], seq, event))
            seq += 1

        # Starting balance booked as a cash inflow at the first bar boundary (§4.6
        # step 4 — the cash leg of the equity curve).
        _add(
            LedgerEvent(
                EventType.CASH_MOVEMENT,
                int(bar_ts[0]),
                instrument_id,
                amount=starting_balance,
                currency=settlement,
            ),
            int(bar_ts[0]),
        )

        # Per-bar signal evaluations recorded by the actor (§6.1). Holds are never
        # recorded by the actor, so only real entries/exits/flips reach the ledger.
        for bar_idx, action in actor.signal_evaluated.items():
            _add(
                LedgerEvent(
                    EventType.SIGNAL_EVALUATED,
                    int(bar_ts[bar_idx]),
                    instrument_id,
                    action=action,
                ),
                int(bar_ts[bar_idx]),
            )

        # One order_submitted per order the actor actually placed (§4.6): entries,
        # scale-out partials, stop/target exits, and full closes. Submitted at the bar
        # boundary (int(bar.ts_event)) and ordered before the resulting fills.
        for order_id, (ts, side, quantity) in actor.order_submitted.items():
            _add(
                LedgerEvent(
                    EventType.ORDER_SUBMITTED,
                    ts,
                    instrument_id,
                    order_id=order_id,
                    side=side,
                    quantity=quantity,
                ),
                ts,
            )

        # Fills -> fill + cash-leg + commission events; position_change reconstructed
        # from the running net position so scale-out partials move the ledger position.
        # Nautilus's fills report is NOT guaranteed chronological (row order follows its
        # internal index, not ts_event): an intra-bar stop/target fill can be reported
        # before the entry fill of the same trade. The running-net bookkeeping below
        # requires chronological order, or signed position_after values land on the wrong
        # timestamps and corrupt the equity curve's marks (§4.6).
        fill_rows = _fills_chronological(engine.trader.generate_fills_report())
        net: float = 0.0
        for client_order_id, row in fill_rows:
            ts = _fill_timestamp_ns(row)
            side = 1 if row["order_side"] == "BUY" else -1
            quantity = float(row["last_qty"])
            # Slippage is a price-level adjustment, applied to *every* fill: entries,
            # signal/close-exit market fills, and intra-bar stop/target/gap fills alike.
            # A BUY books at price*(1+slip), a SELL at price*(1-slip) (§8).
            # ``fill_prices`` overrides the venue's ``last_px`` for the realistic cases the
            # venue cannot express: an entry-bar exit (next_open) and a level the bar gapped
            # through (fill at the open, not the trigger). Entries have no override.
            raw_px = actor.fill_prices.get(str(client_order_id), float(row["last_px"]))
            price = float(slipped_price(raw_px, side, cost_model.slippage))
            notional = quantity * price * multiplier
            # Cash leg of the fill (§4.6): a buy pays the notional out of the account, a
            # sell pays it back in. Together with the starting-balance cash_movement and
            # the mark-to-market of open positions, this keeps the equity curve
            # self-financing: equity == starting balance + accumulated (realized) P&L,
            # with the open position's unrealized P&L carried by the mark.
            _add(
                LedgerEvent(
                    EventType.CASH_MOVEMENT,
                    ts,
                    instrument_id,
                    amount=-side * notional,
                    currency=settlement,
                ),
                ts,
            )
            _add(
                LedgerEvent(
                    EventType.FILL,
                    ts,
                    instrument_id,
                    side=side,
                    quantity=quantity,
                    price=price,
                    order_id=str(client_order_id),
                    exit_reason=actor.exit_reasons.get(str(client_order_id)),
                ),
                ts,
            )
            # Commission at full precision via the core cost model (single source of
            # truth, same as the paper bridge's fill_cost). Reading nautilus's fill
            # report instead would hand the ledger a cents-rounded money amount (e.g.
            # 0.76 vs 0.76021958), quietly shrinking every reported fee_pct by up to
            # a cent's fraction and desyncing backtest vs paper fee columns.
            amount = float(fill_cost(cost_model, notional=notional))
            if amount != 0.0:
                _add(
                    LedgerEvent(
                        EventType.COMMISSION,
                        ts,
                        instrument_id,
                        amount=amount,
                        currency=settlement,
                    ),
                    ts,
                )
            net += side * quantity
            _add(
                LedgerEvent(
                    EventType.POSITION_CHANGE,
                    ts,
                    instrument_id,
                    position_after=net,
                ),
                ts,
            )

        # Carry (funding/swap + short borrow) from the core cost model (§24): rebuild
        # the per-bar position step series and let funding_payments generate events.
        funding, borrow = _carry_rates(cost_model)
        if funding != 0.0 or borrow != 0.0:
            position_change = _events_of_type(sorted_events, EventType.POSITION_CHANGE)
            pc_ts = np.asarray(
                [int(e.timestamp) for e in position_change],
                dtype=np.int64,
            )
            pc_val = np.asarray(
                [float(cast(float, e.position_after)) for e in position_change],
                dtype=np.float64,
            )
            step_ts, step_value = _step_timestamps(pc_ts, pc_val)
            # Calendar-aware funding (§24): accrue the per-period rate by elapsed
            # wall-clock time, so the charge is correct for any bar spacing. The schedule
            # (the funding period in hours) is asset-class metadata on the Instrument
            # (§4.5), not a nautilus engine override — see ``resolve_funding_interval_hours``.
            interval_hours = resolve_funding_interval_hours(config.instrument)
            interval_ns = int(interval_hours * 3600 * 1_000_000_000)
            for event in funding_payments(
                instrument_id=instrument_id,
                timestamps=bar_ts,
                notional=_bar_notional(data, step_ts, step_value, multiplier),
                side=_bar_side(data, step_ts, step_value),
                funding_rate=funding,
                borrow_rate=borrow,
                currency=settlement,
                interval_ns=interval_ns,
            ):
                _add(event, int(event.timestamp))

        sorted_events.sort(key=lambda item: (item[0], item[1], item[2]))
        return EventLedger(event for _ts, _rank, _seq, event in sorted_events)


# ---------------------------------------------------------------------------
# Module-private helpers.
# ---------------------------------------------------------------------------


def _events_of_type(
    events: list[tuple[int, int, int, LedgerEvent]], event_type: EventType
) -> list[LedgerEvent]:
    """The events of one type, in append order."""
    return [event for _ts, _rank, _seq, event in events if event.event_type is event_type]


def _carry_rates(cost_model: CostModel) -> tuple[float, float]:
    """The ``(funding, borrow)`` per-period rates of the resolved cost model (§24)."""
    return float(cost_model.funding), float(cost_model.borrow)


def _bar_timestamps_ns(data: MarketData) -> np.ndarray:
    """The bar-boundary axis as int64 nanoseconds (matching :mod:`ube.core.ledger`)."""
    return cast(np.ndarray, data.timestamps.as_unit("ns").asi8)  # type: ignore[attr-defined, unused-ignore]


def _fill_timestamp_ns(row: Any) -> int:
    """The int64-nanosecond fill timestamp from a fills-report row.

    Nautilus emits ``ts_event`` as a tz-aware ``pandas.Timestamp``; accept any value
    with a ``.value`` nanoseconds field and fall back to an integer epoch so the fold
    does not break if the report schema changes.
    """
    ts = row["ts_event"]
    value = getattr(ts, "value", None)
    return int(value) if value is not None else int(ts)


def _fill_sequence(row: Any) -> int:
    """A monotonic per-fill sequence from the report's ``trade_id`` (0 if unparsable).

    Nautilus assigns ``trade_id`` in the order it generates fills, so it increases with
    causality within a timestamp. The report's *row* order does not: an intra-bar
    take-profit that closes a freshly opened position can be listed before that entry's
    own fill. Splitting fills of one order share a ``trade_id`` and stay in report order
    under the stable sort.
    """
    try:
        return int(str(row["trade_id"]).rsplit("-", 1)[-1])
    except (KeyError, TypeError, ValueError):
        return 0


def _fills_chronological(fills: Any) -> list[tuple[object, Any]]:
    """Order a fills-report frame's rows by ``(ts_event, trade_id)`` (stable).

    Nautilus's fills-report rows follow its internal index rather than the
    chronological ``ts_event`` order. The fold accumulates running signed net
    positions from these rows and emits each ``position_change`` at its fill's
    timestamp, so a non-chronological report misattributes ``position_after`` to the
    wrong timestamps — an intra-bar stop fill can precede its own entry fill and
    leave a phantom opposite-sign position on the equity-curve grid, corrupting the
    marks (§4.6). And two different orders can fill on the *same* bar: a fresh entry and
    the take-profit that immediately closes it. Sorting same-timestamp rows by
    ``trade_id`` restores the causal entry-then-exit order, so the round trip folds as
    one trade rather than a phantom opposite position labelled ``signal``.
    """
    return sorted(
        fills.iterrows(),
        key=lambda item: (_fill_timestamp_ns(item[1]), _fill_sequence(item[1])),
    )





def _step_timestamps(
    ts: np.ndarray, values: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Reduce ``(timestamps, values)`` to a minimal ascending step series."""
    if ts.shape[0] == 0:
        return ts, values
    order = np.argsort(ts, kind="stable")
    ts = ts[order]
    values = values[order]
    unique = np.unique(ts)
    last = np.searchsorted(ts, unique, side="right") - 1
    return ts[last], values[last]


def _bar_step_grid(
    step_ts: np.ndarray, step_value: np.ndarray, bar_ts: np.ndarray
) -> np.ndarray:
    """Forward-filled step value at each bar boundary (flat before the first change)."""
    if step_ts.shape[0] == 0:
        return np.zeros(bar_ts.shape[0], dtype=np.float64)
    idx = np.searchsorted(step_ts, bar_ts, side="right") - 1
    valid = idx >= 0
    return np.where(valid, step_value[np.clip(idx, 0, None)], 0.0)


def _bar_position(data: MarketData, step_ts: np.ndarray, step_value: np.ndarray) -> np.ndarray:
    """The held position at each bar boundary (``+``/``-``/open-notional sign)."""
    bar_ts = _bar_timestamps_ns(data)
    return _bar_step_grid(step_ts, step_value, bar_ts)


def _bar_notional(
    data: MarketData,
    step_ts: np.ndarray,
    step_value: np.ndarray,
    multiplier: float,
) -> np.ndarray:
    """Per-bar open notional: ``abs(position) * close * contract_multiplier``."""
    pos = _bar_position(data, step_ts, step_value)
    result: np.ndarray = np.abs(pos) * data.close * multiplier
    return result


def _bar_side(data: MarketData, step_ts: np.ndarray, step_value: np.ndarray) -> np.ndarray:
    """Per-bar direction (``+1`` / ``-1`` / ``0``) from the position step series."""
    result: np.ndarray = np.sign(_bar_position(data, step_ts, step_value))
    return result
