"""vectorbt engine adapter (§4.1, §4.2).

This module is the thin orchestration layer: it validates the contract, translates the inputs
via :mod:`~ube.adapters.vectorbt_adapter.adapt_data`, computes exit stop primitives via
:mod:`~ube.adapters.vectorbt_adapter.exits`, runs the vectorized portfolio via
:mod:`~ube.adapters.vectorbt_adapter.engine`, and folds the resulting trade records into the
canonical :class:`~ube.core.ledger.EventLedger` (§4.6). Carry (funding) uses the same
``core.ledger.funding_payments`` generator as the Nautilus adapter, so both engines share one
cost-event stream (§24).

The single architectural difference from Nautilus: vectorbt exits on its own stop primitives
(``sl_stop`` / ``tp_stop`` / ``sl_trail``), parameterised by per-bar fractions derived from the
core exit levels — not an exact replica of the event-driven ratchet. Because vectorbt's native
stops are entry-anchored and close-triggered (never the core ``touched`` + moving per-bar rule),
every level-form exit (``StopLoss`` / ``TakeProfit`` / ``ATRStop`` / ``TrailingStop`` /
``ChandelierExit`` / ``TimeExit``) is **re-located by :func:`core_stop_override`**: it books the
core first-trigger bar, the winning exit's level there, and its reason — the same bar/price
backtrader and nautilus fill at. The *reason* is classified against the same core
``exit_triggered`` semantics so a trade is labelled consistently with Nautilus (§16 parity).
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, replace
from typing import Any, cast

import numpy as np
import pandas as pd

from ube.adapters.base import EngineAdapter
from ube.adapters.vectorbt_adapter.adapt_data import (
    bar_index,
    bar_notional,
    bar_side,
    bar_timestamps_ns,
    step_timestamps,
    to_vbt_inputs,
)
from ube.adapters.vectorbt_adapter.engine import build_portfolio, vbt
from ube.adapters.vectorbt_adapter.exits import (
    apply_time_exits,
    classify_exit_reason,
    core_stop_exit_window,
    core_stop_override,
    exit_stop_params,
    resolve_next_open_close,
    resolve_synthesized_exit,
    resolve_vol_for_sizing,
    validate_aux,
)
from ube.adapters.vectorbt_adapter.instrument_map import (
    VbtInstrument,
    build_instrument,
    floor_to_increment,
)
from ube.adapters.vectorbt_adapter.overrides import (
    DEFAULT_STARTING_BALANCE,
    FX_ALIASES,
    validate_overrides,
)
from ube.core.config import BacktestConfig
from ube.core.cost import CostModel, fill_cost, resolve_cost_model, slipped_price
from ube.core.data import MarketData, resolve_price_precision, snap_prices
from ube.core.errors import (
    ConfigError,
    DataShapeError,
    EngineError,
    InvalidSignalError,
)
from ube.core.execution import (
    ExecutionTiming,
    apply_pending_execution,
    decision_index,
    shift_signals,
)
from ube.core.fx import stablecoin_peg_rate, warn_stablecoin_peg
from ube.core.instrument import allows_short
from ube.core.ledger import EventLedger, EventType, FXSeries, LedgerEvent, funding_payments
from ube.core.result import BacktestResult
from ube.core.risk.sizing import size_with_capacity
from ube.core.signals import Signals, validate_long_only

__all__ = ["VectorbtAdapter"]

#: Event sort rank (mirrors the Nautilus fold — §4.6 ordering within a bar).
_KIND_RANK: dict[EventType, int] = {
    EventType.CASH_MOVEMENT: 0,
    EventType.SIGNAL_EVALUATED: 0,
    EventType.ORDER_SUBMITTED: 0,
    EventType.FILL: 1,
    EventType.COMMISSION: 2,
    EventType.POSITION_CHANGE: 3,
    EventType.FUNDING_PAYMENT: 4,
}


def _target_quantity(
    sizing: Any,
    price: float,
    equity: float,
    vol: float | None,
    cost_model: CostModel | None,
    vbt_inst: VbtInstrument,
    leverage: float = 1.0,
) -> float:
    """Target units for one entry under the shared buying-power rule (§6.3).

    Delegates the semantics to :func:`~ube.core.risk.sizing.size_with_capacity` so every
    engine sizes identically: allocation sizers spend ``equity * leverage`` of buying
    power; ``volatility_target`` budgets off unleveraged ``equity`` and is capped by that
    buying power. ``leverage`` is the effective leverage after any account-type override
    (cash accounts force ``1.0``). The result is *floored* to the asset-class lot
    increment — never rounded up — so the final notional cannot exceed the size the
    affordability guard verified (§7.1). ``equal_weight`` sizes against ``n=1`` (the
    single-instrument run), matching the actor's call.
    """
    qty = size_with_capacity(
        sizing,
        equity=equity,
        leverage=leverage,
        price=price,
        n=1 if sizing.kind == "equal_weight" else None,
        vol=vol,
        cost_model=cost_model,
    )
    return float(floor_to_increment(qty, vbt_inst.size_increment))


def _net_pnl_per_unit(
    side: int,
    entry_price: float,
    exit_price: float,
    cost_model: CostModel | None,
    multiplier: float,
) -> float:
    """Realised net PnL per single unit at slipped fill prices (§6.3/§8).

    This replaces the per-unit ``trade["PnL"]`` from vectorbt's nominal-price first pass so
    the running equity used for sizing reflects the actual cost model (slipped fills +
    commission), matching how the Nautilus actor sizes off the real-time portfolio balance.
    ``fill_cost`` is used for the commission leg so the fee math has a single source of truth.
    """
    slip = float(cost_model.slippage if cost_model is not None else 0.0)
    entry_f = float(slipped_price(entry_price, side, slip))
    exit_f = float(slipped_price(exit_price, -side, slip))
    gross = side * (exit_f - entry_f) * multiplier
    entry_not = entry_f * 1.0 * multiplier
    exit_not = exit_f * 1.0 * multiplier
    if cost_model is not None:
        entry_fee = float(fill_cost(cost_model, notional=entry_not))
        exit_fee = float(fill_cost(cost_model, notional=exit_not))
    else:
        entry_fee = 0.0
        exit_fee = 0.0
    return gross - entry_fee - exit_fee


def _synthesized_reentries(
    *,
    exits: tuple[Any, ...],
    data: MarketData,
    exec_signals: Signals,
    side: int,
    start_bar: int,
    end_bar: int,
    aux_data: Mapping[str, Any] | None,
    allow_short: bool,
    timing: ExecutionTiming,
    slip: float,
    vbt_entries: set[tuple[int, int]],
) -> list[tuple[int, float, int | None, float | None, str | None, int]]:
    """Same-side legs the reference engines open on entries vectorbt swallowed.

    vectorbt's native stops exclude the entry bar, so under ``next_open`` a leg the core
    stops/takes-profit on its own entry bar (``start_bar``) stays *open* in vectorbt until
    its own later native exit (or the window's last bar, ``end_bar``). While vectorbt was
    still long it ignored every same-side entry signal; the reference engines — already flat
    at ``start_bar`` — would have taken them. This walks the exec-signal stream in
    ``(start_bar, end_bar]`` and, for each genuinely-swallowed entry (no native vectorbt
    record at that ``(bar, side)``), resolves its own exit with
    :func:`resolve_synthesized_exit`, chaining forward from that exit so consecutive
    re-entries in the swallowed span are all recovered.

    Returns ``(entry_bar, slipped_entry_price, exit_bar, raw_exit_price, reason, reopen)``
    per leg; an exit of ``None`` means the leg is still held at the end of the run. ``reopen``
    is non-zero only if the leg closes on an opposite-side flip, in which case chaining stops
    (the flip itself is a reversal the fold synthesizes separately).
    """
    n = data.n_bars
    entry_sig = exec_signals.long_entry if side == 1 else exec_signals.short_entry
    legs: list[tuple[int, float, int | None, float | None, str | None, int]] = []
    bar = start_bar + 1
    while bar <= end_bar and bar < n:
        if not bool(entry_sig[bar]) or (bar, side) in vbt_entries:
            bar += 1
            continue
        entry_price = float(slipped_price(float(data.open[bar]), side, slip))
        resolved = resolve_synthesized_exit(
            exits,
            data,
            exec_signals,
            side=side,
            entry_price=entry_price,
            entry_bar=bar,
            aux_data=aux_data,
            allow_short=allow_short,
            timing=timing,
        )
        if resolved is None:
            legs.append((bar, entry_price, None, None, None, 0))
            break
        exit_bar, exit_raw, reason, reopen = resolved
        legs.append((bar, entry_price, exit_bar, float(exit_raw), reason, reopen))
        if reopen != 0:
            break
        bar = exit_bar + 1
    return legs


@dataclass(frozen=True)
class _ResolvedLeg:
    """One canonical leg after vectorbt records are reconciled with the core rule."""

    kind: str
    side: int
    entry_bar: int
    raw_entry: float
    entry_price: float
    exit_bar: int | None
    raw_exit: float | None
    exit_price: float | None
    exit_reason: str | None
    is_open: bool
    reopen: int
    native_exit_bar: int | None
    core_exit: bool
    record_size: float = 0.0


@dataclass(frozen=True)
class _HoldState:
    """The reference engine's holding state after the last emitted leg.

    The guard is structural rather than keyed on the exit *reason*: a leg that is still
    held through the window end blocks every later vectorbt record (vectorbt flattened it
    early and may reopen a phantom leg); a closed leg blocks entries inside its hold span
    and allows only the matching flip side on the close bar.
    """

    open_position: bool = False
    exit_bar: int | None = None
    reopen: int = 0
    signal_exit: bool = False

    def allows(self, entry_bar: int, side: int) -> bool:
        if self.open_position:
            return False
        if self.exit_bar is None:
            return True
        if entry_bar < self.exit_bar:
            return False
        if entry_bar > self.exit_bar:
            return True
        if self.reopen != 0:
            return side == self.reopen
        return self.signal_exit

    @classmethod
    def after(cls, leg: _ResolvedLeg) -> _HoldState:
        if leg.is_open or leg.exit_bar is None:
            return cls(open_position=True)
        return cls(
            exit_bar=leg.exit_bar,
            reopen=leg.reopen,
            signal_exit=leg.exit_reason == "signal",
        )


def _resolve_native_leg(
    *,
    side: int,
    entry_bar: int,
    native_exit_bar: int,
    raw_entry: float,
    raw_exit: float,
    open_record: bool,
    record_size: float,
    exits: tuple[Any, ...],
    data: MarketData,
    exec_signals: Signals | None,
    execution_timing: ExecutionTiming,
    aux_data: Mapping[str, Any] | None,
    allow_short: bool,
    slip: float,
) -> _ResolvedLeg:
    """Reconcile one vectorbt trade record with the core risk/signal rule."""
    entry_price = float(slipped_price(raw_entry, side, slip))
    is_open = open_record
    exit_bar = native_exit_bar
    exit_reason: str | None = None
    resolved_raw_exit = float(raw_exit)
    core_exit = core_stop_override(
        exits,
        data,
        side=side,
        entry_price=entry_price,
        entry_bar=entry_bar,
        exit_bar=native_exit_bar,
        aux_data=aux_data,
        timing=execution_timing,
    )
    if core_exit is not None:
        exit_bar, resolved_raw_exit, exit_reason = core_exit
        is_open = False
    elif not is_open and exec_signals is not None:
        exit_reason = classify_exit_reason(
            exits,
            data,
            side,
            entry_price,
            entry_bar,
            exit_bar,
            aux_data,
            exec_signals,
            timing=execution_timing,
        )
        if exit_reason == "end_of_run":
            late_exit = core_stop_exit_window(
                exits,
                data,
                side=side,
                entry_price=entry_price,
                entry_bar=entry_bar,
                exit_bar=exit_bar,
                aux_data=aux_data,
                signals=exec_signals,
                timing=execution_timing,
            )
            if late_exit is not None:
                exit_bar, resolved_raw_exit, exit_reason = late_exit
            else:
                is_open = True
                exit_reason = None
    elif not is_open:
        exit_reason = "end_of_run"

    reopen = 0
    if (
        not is_open
        and exec_signals is not None
        and execution_timing == "next_open"
        and 0 <= exit_bar < data.n_bars
    ):
        noclose = resolve_next_open_close(
            exits,
            data,
            exec_signals,
            side=side,
            entry_price=entry_price,
            entry_bar=entry_bar,
            bar=exit_bar,
            aux_data=aux_data,
            allow_short=allow_short,
        )
        if noclose is not None:
            exit_reason, close_price, reopen = noclose
            resolved_raw_exit = float(close_price)

    if is_open:
        return _ResolvedLeg(
            kind="native",
            side=side,
            entry_bar=entry_bar,
            raw_entry=float(raw_entry),
            entry_price=entry_price,
            exit_bar=None,
            raw_exit=None,
            exit_price=None,
            exit_reason=None,
            is_open=True,
            reopen=0,
            native_exit_bar=native_exit_bar,
            core_exit=core_exit is not None,
            record_size=record_size,
        )
    return _ResolvedLeg(
        kind="native",
        side=side,
        entry_bar=entry_bar,
        raw_entry=float(raw_entry),
        entry_price=entry_price,
        exit_bar=exit_bar,
        raw_exit=resolved_raw_exit,
        exit_price=float(slipped_price(resolved_raw_exit, -side, slip)),
        exit_reason=exit_reason,
        is_open=False,
        reopen=reopen,
        native_exit_bar=native_exit_bar,
        core_exit=core_exit is not None,
        record_size=record_size,
    )


def _resolve_reversal_leg(
    parent: _ResolvedLeg,
    *,
    exits: tuple[Any, ...],
    data: MarketData,
    exec_signals: Signals,
    execution_timing: ExecutionTiming,
    aux_data: Mapping[str, Any] | None,
    allow_short: bool,
    slip: float,
) -> _ResolvedLeg:
    """Resolve the opposite-side leg vectorbt dropped at ``parent.exit_bar``."""
    assert parent.exit_bar is not None
    bar = int(parent.exit_bar)
    side = int(parent.reopen)
    raw_entry = float(data.open[bar])
    entry_price = float(slipped_price(raw_entry, side, slip))
    synth_exit = resolve_synthesized_exit(
        exits,
        data,
        exec_signals,
        side=side,
        entry_price=entry_price,
        entry_bar=bar,
        aux_data=aux_data,
        allow_short=allow_short,
        timing=execution_timing,
    )
    if synth_exit is None:
        return _ResolvedLeg(
            kind="reversal",
            side=side,
            entry_bar=bar,
            raw_entry=raw_entry,
            entry_price=entry_price,
            exit_bar=None,
            raw_exit=None,
            exit_price=None,
            exit_reason=None,
            is_open=True,
            reopen=0,
            native_exit_bar=None,
            core_exit=False,
        )
    s_bar, s_raw_exit, s_reason, s_reopen = synth_exit
    return _ResolvedLeg(
        kind="reversal",
        side=side,
        entry_bar=bar,
        raw_entry=raw_entry,
        entry_price=entry_price,
        exit_bar=s_bar,
        raw_exit=float(s_raw_exit),
        exit_price=float(slipped_price(s_raw_exit, -side, slip)),
        exit_reason=s_reason,
        is_open=False,
        reopen=s_reopen,
        native_exit_bar=None,
        core_exit=False,
    )


def _iter_resolved_legs(
    records: pd.DataFrame,
    data: MarketData,
    exec_signals: Signals | None,
    *,
    exits: tuple[Any, ...],
    aux_data: Mapping[str, Any] | None,
    allow_short: bool,
    execution_timing: ExecutionTiming,
    slip: float,
) -> Iterator[_ResolvedLeg]:
    """Yield every canonical leg (native + synthesized) in one resolver pass.

    Shared by ``_build_size_series`` and ``_fold`` so the sizing equity path and the
    emitted ledger cannot drift. Phantom vectorbt records are filtered by the explicit
    :class:`_HoldState` rather than a reason-specific guard, which also covers a leg the
    fold restored as held and a native close re-timed onto a ``"signal"`` exit.
    """
    ts = bar_timestamps_ns(data)
    vbt_entries: set[tuple[int, int]] = set()
    for _, trade in records.iterrows():
        vbt_entries.add(
            (
                bar_index(ts, pd.Timestamp(trade["Entry Timestamp"])),
                1 if str(trade["Direction"]) == "Long" else -1,
            )
        )
    state = _HoldState()
    for _, trade in records.iterrows():
        entry_bar = bar_index(ts, pd.Timestamp(trade["Entry Timestamp"]))
        native_exit_bar = bar_index(ts, pd.Timestamp(trade["Exit Timestamp"]))
        side = 1 if str(trade["Direction"]) == "Long" else -1
        if not state.allows(entry_bar, side):
            continue
        leg = _resolve_native_leg(
            side=side,
            entry_bar=entry_bar,
            native_exit_bar=native_exit_bar,
            raw_entry=float(trade["Avg Entry Price"]),
            raw_exit=float(trade["Avg Exit Price"]),
            open_record=str(trade.get("Status", "")).strip().lower() == "open",
            record_size=abs(float(trade["Size"])),
            exits=exits,
            data=data,
            exec_signals=exec_signals,
            execution_timing=execution_timing,
            aux_data=aux_data,
            allow_short=allow_short,
            slip=slip,
        )
        yield leg
        state = _HoldState.after(leg)

        if (
            leg.reopen != 0
            and not leg.is_open
            and leg.exit_bar is not None
            and (leg.exit_bar, leg.reopen) not in vbt_entries
            and exec_signals is not None
        ):
            rleg = _resolve_reversal_leg(
                leg,
                exits=exits,
                data=data,
                exec_signals=exec_signals,
                execution_timing=execution_timing,
                aux_data=aux_data,
                allow_short=allow_short,
                slip=slip,
            )
            yield rleg
            state = _HoldState.after(rleg)

        if (
            execution_timing == "next_open"
            and exec_signals is not None
            and leg.core_exit
            and not leg.is_open
            and leg.reopen == 0
            and leg.exit_bar is not None
            and leg.native_exit_bar is not None
            and 0 <= leg.exit_bar < leg.native_exit_bar
        ):
            for (
                re_entry,
                re_entry_price,
                re_exit_bar,
                re_raw_exit,
                re_reason,
                re_reopen,
            ) in _synthesized_reentries(
                exits=exits,
                data=data,
                exec_signals=exec_signals,
                side=side,
                start_bar=leg.exit_bar,
                end_bar=leg.native_exit_bar,
                aux_data=aux_data,
                allow_short=allow_short,
                timing=execution_timing,
                slip=slip,
                vbt_entries=vbt_entries,
            ):
                raw_re_entry = float(data.open[re_entry])
                if re_exit_bar is None or re_raw_exit is None or re_reason is None:
                    re_leg = _ResolvedLeg(
                        kind="reentry",
                        side=side,
                        entry_bar=re_entry,
                        raw_entry=raw_re_entry,
                        entry_price=float(re_entry_price),
                        exit_bar=None,
                        raw_exit=None,
                        exit_price=None,
                        exit_reason=None,
                        is_open=True,
                        reopen=0,
                        native_exit_bar=None,
                        core_exit=False,
                    )
                else:
                    re_leg = _ResolvedLeg(
                        kind="reentry",
                        side=side,
                        entry_bar=re_entry,
                        raw_entry=raw_re_entry,
                        entry_price=float(re_entry_price),
                        exit_bar=int(re_exit_bar),
                        raw_exit=float(re_raw_exit),
                        exit_price=float(
                            slipped_price(float(re_raw_exit), -side, slip)
                        ),
                        exit_reason=re_reason,
                        is_open=False,
                        reopen=int(re_reopen),
                        native_exit_bar=None,
                        core_exit=False,
                    )
                yield re_leg
                state = _HoldState.after(re_leg)


def _build_size_series(
    records: pd.DataFrame,
    data: MarketData,
    sizing: Any,
    starting_balance: float,
    vol_arr: np.ndarray | None,
    cost_model: CostModel | None,
    vbt_inst: VbtInstrument,
    *,
    leverage: float = 1.0,
    exits: tuple[Any, ...] = (),
    aux_data: Mapping[str, Any] | None = None,
    signals: Signals | None = None,
    allow_short: bool = False,
    execution_timing: ExecutionTiming = "same_close",
) -> tuple[pd.Series, dict[tuple[int, int], float], float]:
    """Per-bar ``size`` (amount) array, the reversal legs vectorbt dropped, and ``init_cash``.

    Mirrors the reference iterative sizing loop but uses the shared buying-power sizer and
    the running account equity before each entry (vectorbt cannot size off equity by
    itself). The equity tracks the slipped PnL (§8). The core sizer raises on any request
    beyond the account buying power. The returned ``init_cash`` is the cash a
    faithfully-filling engine needs along the realised path so vectorbt does not silently
    clip an approved size; the fold still books the *unleveraged* ``starting_balance``, so
    this only affects fill plumbing, never reported equity.

    The per-unit realised PnL uses the same core re-location as the
    fold (:func:`core_stop_override`, then the forward :func:`core_stop_exit_window` scan
    over later risk levels and signal exits when ``signals`` is supplied), so the running
    equity that sizes the next entry grows by the fill backtrader/nautilus book — not
    vectorbt's entry-anchored close fill. Re-timing matters for parity: sizing the leg after
    a flip off vectorbt's early native stop instead of the flip close the reference engines
    realise drifts every subsequent quantity.

    Under ``next_open`` a closing/reversal signal fills at the bar open, pre-empting an
    intra-bar touched stop (:func:`resolve_next_open_close`). When that reversal is one
    vectorbt refused to open (its stop closed the leg first, so no opposite-side record
    exists), the running equity must still carry the leg's realised PnL for every later
    sizing decision. Such legs are sized here and returned as
    ``{(entry_bar, side): qty}`` so the fold can emit them.
    """
    n = data.n_bars
    size = np.full(n, np.nan, dtype=np.float64)
    running = float(starting_balance)
    # Peak cash a faithfully-filling engine needs to avoid clipping any approved size.
    max_need = 0.0
    multiplier = vbt_inst.contract_multiplier
    slip = float(cost_model.slippage if cost_model is not None else 0.0)
    synthesized: dict[tuple[int, int], float] = {}
    for leg in _iter_resolved_legs(
        records,
        data,
        signals,
        exits=exits,
        aux_data=aux_data,
        allow_short=allow_short,
        execution_timing=execution_timing,
        slip=slip,
    ):
        entry_bar = leg.entry_bar
        if not (0 <= entry_bar < n):
            continue
        vol = float(vol_arr[entry_bar]) if vol_arr is not None else None
        qty = _target_quantity(
            sizing, leg.entry_price, running, vol, cost_model, vbt_inst, leverage
        )
        if qty <= 0.0:
            continue
        # Fund vectorbt just enough that it never clips an approved size. UBE does not
        # read vectorbt's cash (reported equity is folded from fills against the
        # unleveraged ``starting_balance``), so ``init_cash`` is pure fill plumbing: it
        # must cover each entry's notional + fee on the realised net-cash path. The core
        # sizer has already rejected any request beyond the account buying power, so this
        # only records the cash a faithfully-filling engine would need at each entry.
        raw_vbt_entry = (
            float(data.open[entry_bar])
            if execution_timing == "next_open"
            else float(data.close[entry_bar])
        )
        entry_outlay = qty * raw_vbt_entry
        if cost_model is not None:
            entry_outlay += float(fill_cost(cost_model, notional=qty * raw_vbt_entry))
        max_need = max(max_need, entry_outlay - (running - starting_balance))
        if leg.kind == "native":
            # Size only entry bars: exits close the full position regardless of the size
            # value, and a re-timed core exit can share a bar with a *dropped* phantom
            # vectorbt entry. Writing size there would let that phantom order fill in the
            # second pass (and clip against a ledger that never books it).
            size[entry_bar] = qty
        else:
            # Synthesized legs are not vectorbt records: keep their entry bar out of the
            # size series so the second pass cannot invent an order the first pass ignored.
            synthesized[(entry_bar, leg.side)] = qty
        # Realised net PnL per single unit at slipped fill prices (§8), replacing
        # ``trade["PnL"]`` which is the nominal-price vectorbt figure. A leg still held
        # at the window end realizes nothing, so it must not drift the running equity.
        if not leg.is_open and leg.raw_exit is not None:
            pnl = _net_pnl_per_unit(
                leg.side, leg.raw_entry, leg.raw_exit, cost_model, multiplier
            )
            running += pnl * qty
    # A faithful engine needs at least this much cash so no approved size is clipped.
    # Keep the legacy capacity floor so a run with no (or tiny) trades still funds the
    # nominal first entry identically.
    init_cash = max(max_need, starting_balance * leverage) * (1.0 + 1e-12)
    return pd.Series(size, index=data.timestamps), synthesized, init_cash


def _verify_fills_not_clipped(
    records: pd.DataFrame, size_series: pd.Series, data: MarketData
) -> None:
    """Raise if vectorbt silently clipped an approved entry size (§7.1).

    ``size=amount`` makes vectorbt reduce an order to whatever its cash can fund when the
    requested notional exceeds it; left unchecked that silently understates exposure (the
    original vol-target bug). ``_build_size_series`` funds the second pass so this should
    never fire on an approved size, but vectorbt is the one component we do not control —
    a filled quantity that differs from the requested one is a loud engine error, never a
    silent partial.
    """
    if not len(records):
        return
    ts = bar_timestamps_ns(data)
    for _, trade in records.iterrows():
        entry_bar = bar_index(ts, pd.Timestamp(trade["Entry Timestamp"]))
        if not (0 <= entry_bar < len(size_series)):
            continue
        requested = float(size_series.iloc[entry_bar])
        if not math.isfinite(requested) or requested <= 0.0:
            continue
        actual = abs(float(trade["Size"]))
        if not math.isclose(actual, requested, rel_tol=1e-9, abs_tol=1e-12):
            raise EngineError(
                f"vectorbt clipped an approved entry at bar {entry_bar}: requested "
                f"{requested:.10g} units but filled {actual:.10g} — the account cannot "
                f"fund the sized position (check leverage / sizing value)"
            )


def _fx_series_grid(
    overrides: Mapping[str, Any],
    ts_ns: np.ndarray,
    *,
    settlement: str = "",
    base_currency: str = "",
) -> dict[str, FXSeries]:
    """Turn a parsed ``{pair: rate}`` dict (from ``validate_overrides``) into FXSeries on the
    bar timestamp grid.  First-declared alias wins (mirroring the nautilus ``or`` chain: only
    the first of ``synthetic_rates``/``fixed_conversions``/``currency_fx``/``fx_rates`` is
    consumed).

    A 1:1 USD/USDT pair is auto-seeded when settlement and base differ and are both in
    ``{USD, USDT}``, mirroring the nautilus adapter so runs don't raise
    ``FXRateUnavailableError`` for the common XAUUSD/USDT case (§4.7). The assumption is
    announced with a ``UserWarning`` (see :mod:`ube.core.fx`); a declared rate wins.
    """
    raw: dict[str, float] = {}
    for alias in FX_ALIASES:
        val = overrides.get(alias)
        if val is not None:
            raw = dict(val)
            break  # first-declared alias wins
    grid = np.asarray(ts_ns, dtype=np.int64)
    fx: dict[str, FXSeries] = {
        key: FXSeries(index=grid, rate=np.full(len(grid), rate))
        for key, rate in raw.items()
    }
    # USD/USDT 1:1 auto-seed (mirrors nautilus adapter post-run block). Only pairs
    # absent from the declared overrides are seeded; the assumption is announced.
    _sc = (settlement or "").strip().upper()
    _bc = (base_currency or "").strip().upper()
    peg = stablecoin_peg_rate(_sc, _bc)
    if peg is not None:
        seeded = False
        for key in (_sc + _bc, _bc + _sc):
            if key not in fx:
                fx[key] = FXSeries(index=grid, rate=np.full(len(grid), peg))
                seeded = True
        if seeded:
            warn_stablecoin_peg(_sc, _bc, engine="vectorbt")
    return fx


class VectorbtAdapter(EngineAdapter):
    """Adapter for the vectorbt backtesting engine (§4.1, §4.2)."""

    def run(
        self,
        data: MarketData,
        signals: Signals,
        config: BacktestConfig,
        *,
        aux_data: Mapping[str, Any] | None = None,
        pending_decision: Mapping[str, Any] | None = None,
    ) -> BacktestResult:
        """Run a backtest via vectorbt (§4.5).

        Args:
            data: The single-instrument OHLCV bars for the traded instrument.
            signals: The 4-column entry/exit signals on the same bar grid as ``data``.
            config: The full :class:`~ube.core.config.BacktestConfig`.
            aux_data: Optional derived-series map (§5.2) referenced by name from ATR exits
                and volatility_target sizing (``vol`` series must be supplied by the caller;
                volatility is never computed from the signal data bars, §6.3).
            pending_decision: A paper decision from an earlier poll. It is placed directly
                on the first bar after its decision timestamp rather than shifted again.

        Returns:
            The canonical :class:`~ube.core.result.BacktestResult`.
        """
        if vbt is None:  # pragma: no cover - depends on the optional package
            raise EngineError(
                "vectorbt is not installed; install it (e.g. `pip install vectorbt`) "
                "to use the vectorbt engine"
            )
        if not isinstance(data, MarketData):
            raise DataShapeError(
                "VectorbtAdapter.run expects a MarketData of bars; "
                f"got {type(data).__name__}"
            )
        if not isinstance(signals, Signals):
            raise InvalidSignalError(
                "VectorbtAdapter.run expects canonical Signals; "
                f"got {type(signals).__name__}"
            )
        if not isinstance(config, BacktestConfig):
            raise ConfigError(
                "VectorbtAdapter.run expects a BacktestConfig; "
                f"got {type(config).__name__}"
            )
        if signals.n_bars != data.n_bars:
            raise InvalidSignalError(
                f"signals cover {signals.n_bars} bars but market data has "
                f"{data.n_bars}; signal rows must be row-aligned with bars"
            )

        # §4.5/§6.1: a long-only asset class cannot express a short. Validation raises
        # before any engine work rather than letting the engine silently drop it.
        validate_long_only(signals, config.instrument.asset_class)
        allow_short = allows_short(config.instrument.asset_class)
        if pending_decision is not None and config.execution_timing == "same_close":
            raise ConfigError(
                "pending decisions are only valid with next_open or next_close"
            )

        # §6.1: signals are decision-time. ``exec_signals`` moves each flag onto the bar
        # the configured timing executes it on; the original ``signals`` is kept so the
        # ledger can stamp ``signal_evaluated`` on the decision bar.
        exec_signals = shift_signals(signals, config.execution_timing)
        exec_signals, pending_execution_bar = apply_pending_execution(
            data, exec_signals, pending_decision
        )

        overrides = validate_overrides(config.engine_overrides)
        cost_model: CostModel = (
            config.cost_model
            if config.cost_model is not None
            else resolve_cost_model(config.instrument)
        )
        vbt_inst = build_instrument(config.instrument, overrides)
        # §4.5: snap the bars onto the instrument's price grid before anything reads
        # them — the venue-level adaptation Nautilus performs in ``to_nautilus_bars``.
        # Doing it once here means fills, notionals, commissions, funding and exit
        # levels all price off the same grid the venue would, so the engines agree
        # exactly on the reported trade table instead of differing in the last float
        # bits. The grid is the wider of the declared tick and the digits the data
        # actually carries (``resolve_price_precision``).
        data = snap_prices(
            data, resolve_price_precision(data, vbt_inst.price_precision)
        )
        instrument_id = config.instrument.symbol
        settlement = vbt_inst.settlement_currency
        starting_balance = float(overrides.get("starting_balance", DEFAULT_STARTING_BALANCE))
        funding_interval_hours = vbt_inst.funding_interval_hours
        multiplier = vbt_inst.contract_multiplier
        account_type = str(overrides.get("account_type", "margin"))
        if account_type not in ("margin", "cash"):
            raise ConfigError(
                f"account_type override must be 'margin' or 'cash'; got {account_type!r}"
            )
        sizing = config.risk.sizing
        # §3.2 (mirroring nautilus): the effective leverage is the larger of the sizing
        # leverage and any explicit ``engine_overrides["leverage"]`` margin knob.
        sizing_lev = float(sizing.leverage)
        override_lev = float(overrides.get("leverage") or 0.0)
        lev = max(sizing_lev, override_lev) if override_lev > 0.0 else sizing_lev
        eff_leverage = 1.0 if account_type == "cash" else lev

        exits = config.risk.exit
        validate_aux(exits, aux_data, sizing=sizing, data=data)

        # Volatility-target sizing vol (§6.3): resolved from ``aux_data`` via the ``vol``
        # series name, never from the signal data bars (mirroring the Nautilus actor).
        vol_arr: np.ndarray | None = None
        if sizing.kind == "volatility_target":
            vol_arr = resolve_vol_for_sizing(sizing, aux_data, data)

        # --- Translate to vectorbt inputs + exit primitives -----------------
        inputs = to_vbt_inputs(data, exec_signals)
        # ``next_open`` cannot be expressed by vectorbt's close-priced fills, so the
        # execution frame's ``open`` is passed as the fill price. ``same_close`` and
        # ``next_close`` keep vectorbt's native close fill.
        #
        # WARNING: vectorbt also uses this ``price`` series to mark the portfolio between
        # trades (``pf.value()``), so under ``next_open`` that series values positions at
        # opens rather than closes. UBE never reads ``pf.value()`` — the ledger fold uses
        # only ``pf.trades.records_readable`` (fills) — but do not reuse this run's
        # portfolio object for mark-to-market/equity: equity comes from the ledger.
        fill_price = inputs.open if config.execution_timing == "next_open" else None
        sl_stop, tp_stop, sl_trail = exit_stop_params(exits, data, aux_data)
        # Commission only: slippage is applied at the fill price level in the ledger fold,
        # not as a fee fraction in vectorbt (§8 — parity with the Nautilus actor).
        fees = float(cost_model.commission)
        inputs = apply_time_exits(inputs, exits, data)

        # Two-pass sizing: nominal 1-unit run to learn entry prices, then the core-sized
        # run. ``init_cash`` is only fill plumbing (reported equity is folded from fills
        # against the unleveraged ``starting_balance``); the first pass sizes 1 unit, so
        # funding it at capacity is enough, and the second pass funds exactly what the
        # sized sequence needs (``_build_size_series``) so vectorbt never clips.
        pf = build_portfolio(
            inputs,
            init_cash=starting_balance * eff_leverage,
            fees=fees,
            sl_stop=sl_stop,
            tp_stop=tp_stop,
            sl_trail=sl_trail,
            size=1.0,
            price=fill_price,
        )
        records = pf.trades.records_readable
        synthesized: dict[tuple[int, int], float] = {}
        if len(records):
            # A sized request beyond the account buying power is a loud engine error on
            # every engine (backtrader/nautilus wrap their run the same way) — never a
            # silently clipped partial (the old vol-target bug).
            try:
                size_series, synthesized, sized_init_cash = _build_size_series(
                    records,
                    data,
                    sizing,
                    starting_balance,
                    vol_arr,
                    cost_model,
                    vbt_inst,
                    leverage=eff_leverage,
                    exits=exits,
                    aux_data=aux_data,
                    signals=exec_signals,
                    allow_short=allow_short,
                    execution_timing=config.execution_timing,
                )
            except ConfigError as exc:
                raise EngineError(f"vectorbt sizing rejected: {exc}") from exc
            pf = build_portfolio(
                inputs,
                init_cash=sized_init_cash,
                fees=fees,
                sl_stop=sl_stop,
                tp_stop=tp_stop,
                sl_trail=sl_trail,
                size=size_series,
                price=fill_price,
            )
            records = pf.trades.records_readable
            _verify_fills_not_clipped(records, size_series, data)

        ledger = self._fold(
            pf=pf,
            records=records,
            data=data,
            signals=signals,
            exec_signals=exec_signals,
            execution_timing=config.execution_timing,
            cost_model=cost_model,
            exits=exits,
            aux_data=aux_data,
            instrument_id=instrument_id,
            settlement=settlement,
            multiplier=multiplier,
            starting_balance=starting_balance,
            funding_interval_hours=funding_interval_hours,
            pending_decision=pending_decision,
            pending_execution_bar=pending_execution_bar,
            allow_short=allow_short,
            synthesized=synthesized,
        )

        # Multi-currency normalization (§4.6): build FXSeries from the synthetic-rates
        # family of overrides (mirroring the nautilus adapter) and pass through to
        # ``BacktestResult.from_ledger`` so ``equity_curve`` / ``trade_table`` can convert
        # the instrument's settlement currency into ``base_currency``.
        fx_rates = _fx_series_grid(
            overrides,
            bar_timestamps_ns(data),
            settlement=settlement,
            base_currency=str(config.base_currency or ""),
        )

        return BacktestResult.from_ledger(
            ledger,
            config,
            market_data={instrument_id: data},
            instruments={instrument_id: config.instrument},
            fx_rates=fx_rates or None,
        )

    # ------------------------------------------------------------------
    # Ledger fold (§4.6) — builds the canonical event ledger.
    # ------------------------------------------------------------------

    def _fold(
        self,
        pf: Any,
        records: pd.DataFrame,
        data: MarketData,
        signals: Signals,
        exec_signals: Signals,
        execution_timing: ExecutionTiming,
        cost_model: CostModel,
        exits: tuple[Any, ...],
        aux_data: Mapping[str, Any] | None,
        instrument_id: str,
        settlement: str,
        multiplier: float,
        starting_balance: float,
        funding_interval_hours: float,
        pending_decision: Mapping[str, Any] | None = None,
        pending_execution_bar: int | None = None,
        allow_short: bool = False,
        synthesized: Mapping[tuple[int, int], float] | None = None,
    ) -> EventLedger:
        """Fold vectorbt trades into a canonical append-only ledger (§4.6)."""
        synth_qty: Mapping[tuple[int, int], float] = synthesized or {}
        bar_ts = bar_timestamps_ns(data)
        slip = float(cost_model.slippage if cost_model is not None else 0.0)

        sorted_events: list[tuple[int, int, int, LedgerEvent]] = []
        seq = 0
        # Provisional record-order running total; every POSITION_CHANGE is re-stamped
        # chronologically after the loop. Declared before ``emit_leg`` so its ``nonlocal``
        # binding resolves.
        net: float = 0.0
        # Per-bar order ordinal: ids must be stable when the same bar is replayed in a
        # later paper-trading window, so they cannot use a run-global counter.
        order_seq: dict[int, int] = {}

        def _order_submitted(ts: int, side: int, quantity: float) -> str:
            order_seq[ts] = order_seq.get(ts, 0) + 1
            order_id = f"vbt-{int(ts)}-{order_seq[ts]}"
            _add(
                LedgerEvent(
                    EventType.ORDER_SUBMITTED,
                    int(ts),
                    instrument_id,
                    order_id=order_id,
                    side=side,
                    quantity=quantity,
                ),
                int(ts),
            )
            return order_id

        def _add(event: LedgerEvent, ts: int) -> None:
            nonlocal seq
            sorted_events.append((int(ts), _KIND_RANK[event.event_type], seq, event))
            seq += 1

        def emit_leg(
            *,
            side: int,
            entry_bar: int,
            entry_price: float,
            size: float,
            exit_bar: int | None,
            exit_price: float | None,
            exit_reason: str | None,
            is_open: bool,
            eval_action: str | None,
            eval_ts: int | None,
            exit_signal_ts: int | None,
        ) -> None:
            """Append one leg's events (entry eval + fill + optional exit) in order."""
            nonlocal net
            if eval_action is not None:
                ts = int(eval_ts if eval_ts is not None else bar_ts[entry_bar])
                _add(
                    LedgerEvent(
                        EventType.SIGNAL_EVALUATED,
                        ts,
                        instrument_id,
                        action=eval_action,
                    ),
                    ts,
                )

            entry_notional = size * entry_price * multiplier
            _add(
                LedgerEvent(
                    EventType.CASH_MOVEMENT,
                    int(bar_ts[entry_bar]),
                    instrument_id,
                    amount=-side * entry_notional,
                    currency=settlement,
                ),
                int(bar_ts[entry_bar]),
            )
            entry_order_id = _order_submitted(int(bar_ts[entry_bar]), side, size)
            _add(
                LedgerEvent(
                    EventType.FILL,
                    int(bar_ts[entry_bar]),
                    instrument_id,
                    order_id=entry_order_id,
                    side=side,
                    quantity=size,
                    price=entry_price,
                ),
                int(bar_ts[entry_bar]),
            )
            net += side * size
            _add(
                LedgerEvent(
                    EventType.POSITION_CHANGE,
                    int(bar_ts[entry_bar]),
                    instrument_id,
                    position_after=net,
                ),
                int(bar_ts[entry_bar]),
            )
            if size > 0.0 and cost_model is not None:
                entry_fee = float(fill_cost(cost_model, notional=entry_notional))
                if entry_fee != 0.0:
                    _add(
                        LedgerEvent(
                            EventType.COMMISSION,
                            int(bar_ts[entry_bar]),
                            instrument_id,
                            amount=entry_fee,
                            currency=settlement,
                        ),
                        int(bar_ts[entry_bar]),
                    )

            if is_open or exit_bar is None or exit_price is None or exit_reason is None:
                return
            if exit_reason == "signal":
                exit_action = "long_exit" if side == 1 else "short_exit"
            else:
                exit_action = f"exit_{exit_reason}"
            signal_ts = int(exit_signal_ts if exit_signal_ts is not None else bar_ts[exit_bar])
            _add(
                LedgerEvent(
                    EventType.SIGNAL_EVALUATED,
                    signal_ts,
                    instrument_id,
                    action=exit_action,
                ),
                signal_ts,
            )
            exit_notional = size * exit_price * multiplier
            exit_order_id = _order_submitted(int(bar_ts[exit_bar]), -side, size)
            _add(
                LedgerEvent(
                    EventType.CASH_MOVEMENT,
                    int(bar_ts[exit_bar]),
                    instrument_id,
                    amount=side * exit_notional,
                    currency=settlement,
                ),
                int(bar_ts[exit_bar]),
            )
            _add(
                LedgerEvent(
                    EventType.FILL,
                    int(bar_ts[exit_bar]),
                    instrument_id,
                    order_id=exit_order_id,
                    side=-side,
                    quantity=size,
                    price=exit_price,
                    exit_reason=exit_reason,
                ),
                int(bar_ts[exit_bar]),
            )
            if size > 0.0 and cost_model is not None:
                exit_fee = float(fill_cost(cost_model, notional=exit_notional))
                if exit_fee != 0.0:
                    _add(
                        LedgerEvent(
                            EventType.COMMISSION,
                            int(bar_ts[exit_bar]),
                            instrument_id,
                            amount=exit_fee,
                            currency=settlement,
                        ),
                        int(bar_ts[exit_bar]),
                    )
            net += (-side) * size
            _add(
                LedgerEvent(
                    EventType.POSITION_CHANGE,
                    int(bar_ts[exit_bar]),
                    instrument_id,
                    position_after=net,
                ),
                int(bar_ts[exit_bar]),
            )

        # Starting balance booked as a cash inflow at the first bar boundary (§4.6).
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

        # Every canonical leg (native records reconciled with the core rule, plus the
        # reversal / re-entry legs vectorbt swallowed) comes from the same resolver the
        # sizing pass used, so the emitted ledger cannot drift from the sized equity path.
        for leg in _iter_resolved_legs(
            records,
            data,
            exec_signals,
            exits=exits,
            aux_data=aux_data,
            allow_short=allow_short,
            execution_timing=execution_timing,
            slip=slip,
        ):
            if leg.kind == "native":
                size = leg.record_size
            else:
                size = float(synth_qty.get((leg.entry_bar, leg.side), 0.0))
                if size <= 0.0:
                    continue

            # Signal evaluation is stamped on the DECISION bar (§6.1), even when the
            # fill landed on the following bar under ``next_*``. Holds are never
            # emitted, and only real entries reach the ledger — matching the Nautilus
            # fold. Synthesized legs carry the side's entry action.
            decision_bar = decision_index(leg.entry_bar, execution_timing)
            if leg.kind == "native":
                eval_action: str | None = None
                if decision_bar is not None:
                    if bool(signals.long_entry[decision_bar]):
                        eval_action = "long_entry"
                    elif bool(signals.short_entry[decision_bar]):
                        eval_action = "short_entry"
                eval_ts: int | None = (
                    int(pending_decision["ts"])
                    if (
                        pending_decision is not None
                        and pending_execution_bar == leg.entry_bar
                        and isinstance(pending_decision.get("ts"), int)
                    )
                    else (
                        int(bar_ts[decision_bar])
                        if decision_bar is not None
                        else None
                    )
                )
                if (
                    eval_action is None
                    and eval_ts is not None
                    and pending_decision is not None
                ):
                    pending_signals = pending_decision.get("signals", {})
                    if isinstance(pending_signals, Mapping):
                        if bool(pending_signals.get("long_entry", False)):
                            eval_action = "long_entry"
                        elif bool(pending_signals.get("short_entry", False)):
                            eval_action = "short_entry"
            else:
                eval_action = "long_entry" if leg.side > 0 else "short_entry"
                eval_ts = (
                    int(bar_ts[decision_bar]) if decision_bar is not None else None
                )

            exit_signal_ts: int | None = None
            if not leg.is_open and leg.exit_bar is not None:
                if (
                    leg.kind == "native"
                    and pending_decision is not None
                    and pending_execution_bar == leg.exit_bar
                    and leg.exit_reason == "signal"
                    and isinstance(pending_decision.get("ts"), int)
                ):
                    exit_signal_ts = int(pending_decision["ts"])
                else:
                    exit_signal_ts = int(bar_ts[leg.exit_bar])

            emit_leg(
                side=leg.side,
                entry_bar=leg.entry_bar,
                entry_price=leg.entry_price,
                size=size,
                exit_bar=leg.exit_bar,
                exit_price=leg.exit_price,
                exit_reason=leg.exit_reason,
                is_open=leg.is_open,
                eval_action=eval_action,
                eval_ts=eval_ts,
                exit_signal_ts=exit_signal_ts,
            )

        # Re-stamp ``position_after`` on the timeline, not in record order. Core re-timing
        # can move a leg's exit past a *later* record's entry (``core_stop_exit_window``),
        # so the running total accumulated while iterating records is not the position the
        # ledger actually held at that instant — the emitted stream can show an open leg
        # flattened to zero while another leg is still live, making cash and marks diverge.
        # Walk the emitted fills in ``(timestamp, emission)`` order and stamp each
        # POSITION_CHANGE with the position held there; the neutral default fill sign and
        # positive quantity give the signed delta, and emission order keeps each leg's fill
        # ahead of the position change it implies (including same-bar flips, where a close
        # and the incoming open share a bar).
        position = 0.0
        rebuilt_events: list[tuple[int, int, int, LedgerEvent]] = []
        for ts, rank, event_seq, event in sorted(
            sorted_events, key=lambda item: (item[0], item[2])
        ):
            if event.event_type is EventType.FILL:
                # A FILL always carries side and positive quantity (§4.6 schema).
                position += cast(float, event.side) * cast(float, event.quantity)
            elif event.event_type is EventType.POSITION_CHANGE:
                event = replace(event, position_after=position)
            rebuilt_events.append((ts, rank, event_seq, event))
        sorted_events = rebuilt_events

        # Carry (funding/swap + short borrow) from the core cost model (§24).
        funding_rate = float(cost_model.funding)
        borrow_rate = float(cost_model.borrow)
        if funding_rate != 0.0 or borrow_rate != 0.0:
            position_change = [
                e
                for _t, _r, _s, e in sorted_events
                if e.event_type is EventType.POSITION_CHANGE
            ]
            pc_ts = np.asarray([int(e.timestamp) for e in position_change], dtype=np.int64)
            pc_val = np.asarray(
                [
                    float(e.position_after if e.position_after is not None else 0.0)
                    for e in position_change
                ],
                dtype=np.float64,
            )
            step_ts, step_value = step_timestamps(pc_ts, pc_val)
            # §4.5/§24: the schedule travels with the instrument metadata, mirroring the
            # nautilus adapter's ``resolve_funding_interval_hours``.
            interval_ns = int(funding_interval_hours * 3600 * 1_000_000_000)
            for event in funding_payments(
                instrument_id=instrument_id,
                timestamps=bar_ts,
                notional=bar_notional(data, step_ts, step_value, multiplier),
                side=bar_side(data, step_ts, step_value),
                funding_rate=funding_rate,
                borrow_rate=borrow_rate,
                currency=settlement,
                interval_ns=interval_ns,
            ):
                _add(event, int(event.timestamp))

        sorted_events.sort(key=lambda item: (item[0], item[1], item[2]))
        return EventLedger(event for _ts, _rank, _seq, event in sorted_events)