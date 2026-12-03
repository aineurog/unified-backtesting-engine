"""Exit translation for the vectorbt engine (§5.2, §4.2).

vectorbt exits on its own stop primitives (``sl_stop`` / ``tp_stop`` / ``sl_trail``) plus
the signal exit masks, so this module translates the canonical exit configs into per-bar
stop *fractions*, folds a holding-period ``TimeExit`` into the vectorbt exit masks (vectorbt
has no native time exit), and labels each closed trade with the core ``exit_triggered``
semantics so a trade is stamped identically to the Nautilus engine (requirements §4.6, §8).
The ATR-based exits resolve their named ``aux_data`` series here, including the
no-look-ahead forward-fill described in §5.2.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd

from ube.adapters.vectorbt_adapter.adapt_data import VbtSignalInputs
from ube.core.data import MarketData
from ube.core.errors import IncompatibleConfigError
from ube.core.execution import ExecutionTiming, first_risk_check_bar
from ube.core.risk.aux import (
    atr_from_aux,
    atr_series_for_exit,
    resolve_vol_for_sizing,
    validate_aux,
)
from ube.core.risk.exits import (
    ATRStop,
    ATRTakeProfit,
    ChandelierExit,
    RiskRewardTP,
    StopLoss,
    TakeProfit,
    TimeExit,
    TouchedLevel,
    TrailingStop,
    exit_atr_config,
    exit_level,
    exit_triggered,
    first_reached_exit,
    level_in_force_at_open,
    open_precedence_exit,
    time_exit_mask_for_entries,
    touched_fill_price,
)
from ube.core.signals import Signals

__all__ = [
    "validate_aux",
    "atr_from_aux",
    "atr_series_for_exit",
    "resolve_vol_for_sizing",
    "apply_time_exits",
    "exit_stop_params",
    "classify_exit_reason",
    "core_stop_override",
    "core_stop_exit_window",
    "signal_closes_and_reopens",
    "touched_levels_at",
    "resolve_next_open_close",
    "resolve_synthesized_exit",
]


def apply_time_exits(
    inputs: VbtSignalInputs, exits: tuple[Any, ...], data: MarketData
) -> VbtSignalInputs:
    """Fold ``TimeExit`` into the vectorbt exit masks so vectorbt actually exits (§6.4).

    vectorbt has no native holding-period primitive, so a ``TimeExit`` is translated into
    an exit-signal mask with the core :func:`time_exit_mask` semantics: a position opened
    at bar ``e`` exits at the first bar at or after ``e + bars`` (bar form) or the first
    bar whose timestamp is at or after ``index[e] + duration`` (duration form). The mask is
    applied to both the long and the short exit columns (a time exit closes whichever side
    is open); a signal exit or stop that already closed the position makes a later mask bar
    idle, and a new entry re-arms the countdown. Returns a (possibly mutated) copy of
    ``inputs``.
    """
    time_exits = [e for e in exits if isinstance(e, TimeExit)]
    if not time_exits:
        return inputs
    n = data.n_bars
    long_mask = np.zeros(n, dtype=np.bool_)
    short_mask = np.zeros(n, dtype=np.bool_)
    timestamps = data.index
    for cfg in time_exits:
        long_mask |= time_exit_mask_for_entries(
            inputs.entries.to_numpy(dtype=np.bool_), cfg, timestamps=timestamps
        )
        short_mask |= time_exit_mask_for_entries(
            inputs.short_entries.to_numpy(dtype=np.bool_), cfg, timestamps=timestamps
        )
    idx = inputs.close.index
    inputs.long_exits = inputs.long_exits | pd.Series(long_mask, index=idx, dtype=bool)
    inputs.short_exits = inputs.short_exits | pd.Series(short_mask, index=idx, dtype=bool)
    return inputs


def exit_stop_params(
    exits: tuple[Any, ...], data: MarketData, aux_data: Mapping[str, Any] | None
) -> tuple[Any, Any, Any]:
    """Translate the exit configs into vectorbt ``sl_stop`` / ``tp_stop`` / ``sl_trail``.

    ``sl_stop`` is the tightest per-bar stop fraction over every **non-trailing** stop-type
    exit (fixed ``StopLoss`` and non-trailing ``ATRStop`` fractions — merged via per-bar
    minimum); ``tp_stop`` is the tightest take-profit fraction (``TakeProfit`` and
    ``ATRTakeProfit``). A ``RiskRewardTP`` is entry-anchored and depends on the entry
    price, so it is left out of the native target and resolved by the core re-timing
    fold instead. ``sl_trail`` is always ``None``.

    Take-profit scale-outs (``scale_out < 1.0``, §6.4) cannot be represented: vectorbt's
    single ``tp_stop`` closes the whole position. Rather than silently exiting 100% on the
    first target, this raises :class:`IncompatibleConfigError` — the caller must use an
    engine that simulates partial fills (backtrader or nautilus).

    Trailing stops (``TrailingStop`` / ``ChandelierExit`` / trailing ``ATRStop``) are
    deliberately kept out of vectorbt's native stop. Vectorbt exposes a single
    ``sl_stop`` distance plus one ``sl_trail`` boolean, so the only way to pass a trailing
    stop alongside a non-trailing one is to merge them and trail the merged distance. When
    the non-trailing level is tighter (e.g. an entry-anchored ATR fraction of ~0.11%
    beside a 1% trailing stop) vectorbt then ratchets that tighter, non-trailing level —
    firing intrabar on bars where the core rule, which trails only its own level off the
    running peak, holds (a wrong exit price and a dropped same-bar reversal). Trailing
    exits are instead resolved exactly by the fold's :func:`core_stop_override`, which
    re-times every close to the core first-trigger bar/level, so no trailing distance needs
    to reach vectorbt. ATR fractions are ``mult * atr / close`` — an approximation of the
    absolute core level, accepted for the vectorized engine (§16 parity tolerance).
    """
    # The tightest take-profit owns vectorbt's single ``tp_stop``.
    tp_percents: list[float] = []
    # ATR take-profit distances are per-bar (ATR moves), unlike a fixed percent.
    tp_fractions: list[np.ndarray] = []
    # Non-trailing stop distances merged into one per-bar ``sl_stop``.
    all_fractions: list[np.ndarray] = []
    # Scalar StopLoss broadcast to a per-bar array.
    sl_scalar: float | None = None

    for exit in exits:
        if isinstance(exit, TakeProfit):
            if exit.scale_out < 1.0:
                raise IncompatibleConfigError(
                    "vectorbt cannot simulate take-profit scale-outs (§6.4): "
                    f"TakeProfit(percent={exit.percent}, scale_out={exit.scale_out}) "
                    "closes the whole position on one vectorbt exit; use backtrader or "
                    "nautilus for partial exits"
                )
            tp_percents.append(float(exit.percent))
        elif isinstance(exit, ATRTakeProfit):
            if exit.scale_out < 1.0:
                raise IncompatibleConfigError(
                    "vectorbt cannot simulate take-profit scale-outs (§6.4): "
                    f"ATRTakeProfit(mult={exit.mult}, scale_out={exit.scale_out}) "
                    "closes the whole position on one vectorbt exit; use backtrader or "
                    "nautilus for partial exits"
                )
            series = atr_series_for_exit(exit, aux_data, data)
            tp_fractions.append(
                exit.mult * series / np.where(data.close > 0, data.close, np.nan)
            )
        elif isinstance(exit, RiskRewardTP):
            # The target is entry-anchored, but its distance depends on the entry price
            # and the linked stop's initial risk — neither is available here. Leaving it
            # out of vectorbt's native ``tp_stop`` is safe: the leg stays open and the
            # core re-timing fold books the fill at the target bar/level.
            if exit.scale_out < 1.0:
                raise IncompatibleConfigError(
                    "vectorbt cannot simulate take-profit scale-outs (§6.4): "
                    f"RiskRewardTP(ratio={exit.ratio}, scale_out={exit.scale_out}) "
                    "closes the whole position on one vectorbt exit; use backtrader or "
                    "nautilus for partial exits"
                )
            continue
        elif isinstance(exit, StopLoss):
            sl_scalar = exit.percent if sl_scalar is None else sl_scalar
        elif isinstance(exit, ATRStop):
            if exit.trailing:
                # Trailing ATR — resolved by the core re-timing fold, not by vectorbt.
                continue
            series = atr_series_for_exit(exit, aux_data, data)
            fraction = exit.mult * series / np.where(data.close > 0, data.close, np.nan)
            all_fractions.append(fraction)
        elif isinstance(exit, (TrailingStop, ChandelierExit)):
            # Always trailing — resolved by the core re-timing fold, not by vectorbt.
            continue

    # Merge the scalar StopLoss as a per-bar constant array.
    n = data.n_bars
    if sl_scalar is not None:
        all_fractions.append(np.full(n, sl_scalar))

    # ``sl_stop``: per-bar minimum of every non-trailing stop fraction.
    sl_stop: Any = None
    if all_fractions:
        combined = all_fractions[0]
        for frac in all_fractions[1:]:
            combined = np.minimum(combined, frac)
        sl_stop = np.nan_to_num(combined, nan=0.0)

    tp_candidates = list(tp_fractions)
    if tp_percents:
        tp_candidates.append(np.full(n, min(tp_percents)))
    tp_stop: Any = None
    if tp_candidates:
        combined_tp = tp_candidates[0]
        for frac in tp_candidates[1:]:
            combined_tp = np.minimum(combined_tp, frac)
        tp_stop = (
            np.nan_to_num(combined_tp, nan=0.0)
            if tp_fractions
            else float(min(tp_percents))
        )

    # Never trail natively: vectorbt's single trailing primitive cannot represent a
    # heterogeneous stop set (see the docstring). ``None`` disables the trailing mechanism.
    return sl_stop, tp_stop, None


def _exit_reason_name(exit: Any) -> str | None:
    """The canonical §4.6 reason string for an exit config (None for unknown types)."""
    if isinstance(exit, (TakeProfit, ATRTakeProfit, RiskRewardTP)):
        return "take_profit"
    if isinstance(exit, ATRStop):
        return "atr_stop"
    if isinstance(exit, ChandelierExit):
        return "chandelier"
    if isinstance(exit, TrailingStop):
        return "trailing_stop"
    if isinstance(exit, StopLoss):
        return "stop_loss"
    if isinstance(exit, TimeExit):
        return "time_exit"
    return None


def _exits_fired_at(
    exits: tuple[Any, ...],
    data: MarketData,
    side: int,
    entry_price: float,
    entry_bar: int,
    bar: int,
    aux_data: Mapping[str, Any] | None,
    timing: ExecutionTiming = "same_close",
) -> list[tuple[str, float]]:
    """The exits ``(reason, level-or-price)`` that fire on ``bar`` under the core rule (§4.7/§8).

    Shared by :func:`classify_exit_reason` (single-bar label), :func:`core_stop_override`
    (first-bar re-location) and :func:`resolve_synthesized_exit` so the winner selection is
    the same everywhere. ``bar`` is the **execution** bar:

    * A level-form exit (``trigger="touched"``) fires on the bar whose high/low prints the
      touch, priced at its level or the gapped open (:func:`touched_fill_price`).
    * A ``trigger="close"`` price exit is decided at the close of ``bar`` under
      ``same_close`` or ``bar - 1`` under the ``next_*`` timings, and fills at that timing's
      execution price — ``open[bar]`` for ``next_open``, else ``close[bar]`` — matching the
      backtrader strategy and nautilus actor (which evaluate these lines at
      ``decision_idx = bar - offset``). Without this, a ``next_open`` scan reaching the
      entry bar would book a close-trigger exit on the entry bar at its close, one bar
      earlier than the reference engines.
    * A :class:`TimeExit` mask already marks the execution bar its holding period expires
      on (``time_exit_mask``), so it is tested at ``bar`` and fills at ``close[bar]``.
    """
    decision_bar = bar if timing == "same_close" else bar - 1
    fired: list[tuple[str, float]] = []
    for exit in exits:
        series = (
            atr_series_for_exit(exit, aux_data, data)
            if exit_atr_config(exit) is not None
            else None
        )
        close_form = not isinstance(exit, TimeExit) and getattr(exit, "trigger", None) == "close"
        trigger_bar = decision_bar if close_form else bar
        if trigger_bar < 0 or not bool(
            exit_triggered(
                exit,
                market_data=data,
                side=side,
                entry_price=entry_price,
                entry_bar=entry_bar,
                atr_series=series,
            )[trigger_bar]
        ):
            continue
        reason = _exit_reason_name(exit)
        if reason is None:
            continue
        if close_form:
            level = (
                float(data.open[bar])
                if timing == "next_open"
                else float(data.close[bar])
            )
        elif isinstance(exit, TimeExit):
            level = float(data.close[bar])
        else:
            lvl_arr = exit_level(
                exit,
                market_data=data,
                side=side,
                entry_price=entry_price,
                entry_bar=entry_bar,
                atr_series=series,
            )
            # A level the bar *opened* through fills at the open (a real resting order on a
            # gap), not at the level; otherwise it is reached intra-bar and fills at the level.
            # The gap test uses the level in force at the open (the prior bar's), so a
            # path-dependent level that ratchets past this bar's open is not mistaken for a
            # gap, and the position's first bar (nothing resting yet) cannot gap.
            level = touched_fill_price(
                side=side,
                open_price=float(data.open[bar]),
                level=float(lvl_arr[bar]),
                target=reason == "take_profit",
                prior_level=level_in_force_at_open(
                    lvl_arr, bar=bar, entry_bar=entry_bar
                ),
            )
        fired.append((reason, level))
    return fired


def classify_exit_reason(
    exits: tuple[Any, ...],
    data: MarketData,
    side: int,
    entry_price: float,
    entry_bar: int,
    exit_bar: int,
    aux_data: Mapping[str, Any] | None,
    signals: Signals,
    timing: ExecutionTiming = "same_close",
) -> str:
    """Label a closing fill using the core ``exit_triggered`` semantics (§4.6/§8).

    Risk exits are resolved **before** the signal exit, matching the reference (nautilus
    returns from its risk block before it ever evaluates signals) and the backtrader
    strategy (which only falls back to a signal close ``if fired is None``). When a stop or
    target triggers on the same bar as a signal, the stop is what closed the trade and the
    fill price proves it — the level, not the bar close. Checking the signal first
    mislabeled every such trade as ``signal``, e.g. a live crypto-perp exit filled at the
    exact stop level 83003.330925 stamped ``signal`` while nautilus/backtrader stamped
    ``stop_loss``.
    """
    # Among the exits that trigger on this bar, the one the bar *reached first* owns the
    # label (§4.7/§8) — nearest the bar's open, so a bar that ran through the target
    # before the stop is a take_profit, not a stop_loss.
    fired = _exits_fired_at(
        exits, data, side, entry_price, entry_bar, exit_bar, aux_data, timing=timing
    )

    if fired:
        pick = first_reached_exit([lvl for _, lvl in fired], open_price=float(data.open[exit_bar]))
        return fired[0 if pick is None else pick][0]

    # No risk exit fired on this bar, so the signal/flip close owns the label. A flip
    # (opposite-side entry) also closes the position: a long exited on the bar a short
    # opens, or a short exited where a long opens. Nautilus journals these as "signal";
    # without this branch they would be mislabeled "end_of_run".
    if _signal_exit_fires_at(signals, side, exit_bar):
        return "signal"

    return "end_of_run"


def _signal_exit_fires_at(signals: Signals, side: int, bar: int) -> bool:
    """Whether the signal columns close a ``side`` position on ``bar`` (§4.6).

    The same acceptance :func:`classify_exit_reason` applies at a native exit bar: the
    side's own exit column, or the flip encoding's opposite-side entry (a long is closed
    by ``long_exit`` or by the ``short_entry`` that opens the other leg, and vice versa).
    """
    if side == 1:
        return bool(signals.long_exit[bar]) or bool(signals.short_entry[bar])
    return bool(signals.short_exit[bar]) or bool(signals.long_entry[bar])


def core_stop_override(
    exits: tuple[Any, ...],
    data: MarketData,
    *,
    side: int,
    entry_price: float,
    entry_bar: int,
    exit_bar: int,
    aux_data: Mapping[str, Any] | None,
    timing: ExecutionTiming = "same_close",
) -> tuple[int, float, str] | None:
    """Re-locate a vectorbt stop fill to the core first-trigger ``(bar, level, reason)``.

    vectorbt's native stop primitives are **entry-anchored** (the fraction is taken at the
    entry bar) and **close-triggered** — neither matches the core ``touched`` + moving
    per-bar level rule that backtrader and nautilus run bar-by-bar (e.g. a non-trailing
    ATR stop at ``entry - mult * atr[i]``). The two engines therefore can stop on different
    bars, and at different prices, for the same bars/signals/config — the live divergence
    where vectorbt stayed in a trade backtrader/nautilus had stopped on the same bar.

    This scans ``entry_bar+1..exit_bar`` for the first bar where *any* exit fires under the
    core rule and returns that bar, the winning exit's fill price there (its own level for
    ``trigger="touched"``, the bar close for ``"close"``/``TimeExit`` — §9.4), and its
    reason. Bars strictly after ``exit_bar`` are ignored so a legitimate earlier
    signal/time exit is never re-timed backwards. The scan starts at
    :func:`~ube.core.execution.first_risk_check_bar` — the entry bar itself under
    ``next_open`` (the fill is at its open, so its range is checkable), else the bar after
    it (a close-fill position did not exist while the entry bar's high/low printed).
    Returns ``None`` when no exit fires on or before ``exit_bar`` — vectorbt's own
    bar/price stands.
    """
    n = data.n_bars
    if not (0 <= entry_bar < n) or not (0 <= exit_bar < n) or entry_bar > exit_bar:
        return None
    for bar in range(first_risk_check_bar(entry_bar, timing), exit_bar + 1):
        fired = _exits_fired_at(
            exits, data, side, entry_price, entry_bar, bar, aux_data, timing=timing
        )
        if not fired:
            continue
        # §4.7: a bar that sweeps several levels is ambiguous; the one nearest the open was
        # reached first (same rule as the nautilus actor and classify_exit_reason).
        pick = first_reached_exit([lvl for _, lvl in fired], open_price=float(data.open[bar]))
        reason, level = fired[0 if pick is None else pick]
        return bar, float(level), reason
    return None


def core_stop_exit_window(
    exits: tuple[Any, ...],
    data: MarketData,
    *,
    side: int,
    entry_price: float,
    entry_bar: int,
    exit_bar: int,
    aux_data: Mapping[str, Any] | None,
    signals: Signals | None = None,
    timing: ExecutionTiming = "same_close",
) -> tuple[int, float, str] | None:
    """Re-time a vectorbt native-stop close that fired **before** the core rule would.

    The mirror image of :func:`core_stop_override`. vectorbt's ``sl_stop``/``tp_stop`` are
    **entry-anchored fractions** — ``mult * atr[entry_bar] / close[entry_bar]`` applied to
    the entry price — so the level is frozen at the entry bar, whereas the core
    :func:`~ube.core.risk.exits.atr_stop_level` recomputes ``entry -/+ mult * atr[i]`` on
    every bar. When ATR *widens* after the entry, the core level moves away from entry while
    the frozen fraction does not, so vectorbt closes the trade on a bar where the core rule
    has not fired yet. :func:`core_stop_override` cannot repair that by construction: it only
    scans ``entry_bar+1..exit_bar`` and the core's real trigger lies one or more bars later,
    past the bound. The fold then labelled the close with the ``end_of_run`` fallback from
    :func:`classify_exit_reason` — a stop exit reported as a run-end close, which corrupted
    the ledger reason and left the run's balance diverging from backtrader/nautilus (which
    held the position and took it out at the core stop one bar later).

    This scans ``exit_bar+1..n-1`` for the first bar the core rule fires and returns that
    ``(bar, level, reason)``, so the fold can book the fill backtrader/nautilus book. The
    core rule includes the **signal exits** when ``signals`` is supplied: vectorbt also
    exits natively on the encoded ``long_exit``/``short_exit`` columns, but a native stop
    that closed the trade *before* the flip bar leaves a carried record open (restored by
    the fold) while the incoming opposite-side record enters on the flip bar — netting the
    ledger to zero and killing the new leg on every cursor replay. Re-timing that close to
    the flip bar with reason ``"signal"`` is what the reference engines book: the close and
    the new entry then both stand. Risk exits win a coincident bar (§4.7/§8, the same
    priority :func:`classify_exit_reason` applies), and the earliest bar wins overall.

    Returns ``None`` when the core rule does not fire later in the window either — the
    caller keeps vectorbt's own close (the legitimate early-exit case), which is only
    correct when something else really did close the trade.
    """
    n = data.n_bars
    if not (0 <= entry_bar < n) or not (0 <= exit_bar < n) or entry_bar > exit_bar:
        return None
    for bar in range(exit_bar + 1, n):
        fired = _exits_fired_at(
            exits, data, side, entry_price, entry_bar, bar, aux_data, timing=timing
        )
        if fired:
            pick = first_reached_exit([lvl for _, lvl in fired], open_price=float(data.open[bar]))
            reason, level = fired[0 if pick is None else pick]
            return bar, float(level), reason
        if signals is not None and _signal_exit_fires_at(signals, side, bar):
            return bar, float(data.close[bar]), "signal"
    return None


# ---------------------------------------------------------------------------
# ``next_open`` open precedence: signal-vs-touched resolution + reversal legs
# ---------------------------------------------------------------------------


def signal_closes_and_reopens(
    exec_signals: Signals, side: int, bar: int, allow_short: bool
) -> tuple[bool, int]:
    """What the **shifted** exec-signals row on ``bar`` does to a ``side`` position.

    Port of the nautilus actor's ``_signal_closes_and_reopens`` so the open-precedence
    decision cannot drift from the signal handling it pre-empts: a long closes on
    ``long_exit`` or the flip's ``short_entry`` (reopening short when the asset class
    allows it); a short closes on ``short_exit`` or ``long_entry`` (reopening long).
    Returns ``(closes, reopen_side)``.
    """
    le = bool(exec_signals.long_entry[bar])
    lx = bool(exec_signals.long_exit[bar])
    se = bool(exec_signals.short_entry[bar])
    sx = bool(exec_signals.short_exit[bar])
    if side > 0 and (lx or se):
        return True, (-1 if (se and allow_short) else 0)
    if side < 0 and (sx or le):
        return True, (1 if le else 0)
    return False, 0


def touched_levels_at(
    exits: tuple[Any, ...],
    data: MarketData,
    *,
    side: int,
    entry_price: float,
    entry_bar: int,
    bar: int,
    aux_data: Mapping[str, Any] | None,
) -> list[TouchedLevel]:
    """The level-form exits ``(reason, level, target)`` that touch on ``bar`` (§8).

    Only price-level ``trigger="touched"`` exits are eligible for open precedence: a
    ``TimeExit`` or a ``trigger="close"`` exit fills at the bar close, which comes after
    the open, so it can never be "crossed" by the open. ``target`` distinguishes a
    take-profit (fires when the open is on the profit side) from a stop.
    """
    out: list[TouchedLevel] = []
    for exit in exits:
        if isinstance(exit, TimeExit) or getattr(exit, "trigger", None) == "close":
            continue
        series = (
            atr_series_for_exit(exit, aux_data, data)
            if exit_atr_config(exit) is not None
            else None
        )
        if not bool(
            exit_triggered(
                exit,
                market_data=data,
                side=side,
                entry_price=entry_price,
                entry_bar=entry_bar,
                atr_series=series,
            )[bar]
        ):
            continue
        reason = _exit_reason_name(exit)
        if reason is None:
            continue
        lvl_arr = exit_level(
            exit,
            market_data=data,
            side=side,
            entry_price=entry_price,
            entry_bar=entry_bar,
            atr_series=series,
        )
        # Open precedence asks whether the *open* was already through a resting level, so
        # the crossing test uses the level in force at the open (the prior bar's). A
        # path-dependent level that ratcheted past this bar's open is not a gap; and with
        # nothing resting yet (the position's first bar) the open cannot have gapped.
        level = level_in_force_at_open(lvl_arr, bar=bar, entry_bar=entry_bar)
        if level is None:
            continue
        out.append(TouchedLevel(reason, level, reason == "take_profit"))
    return out


def resolve_next_open_close(
    exits: tuple[Any, ...],
    data: MarketData,
    exec_signals: Signals,
    *,
    side: int,
    entry_price: float,
    entry_bar: int,
    bar: int,
    aux_data: Mapping[str, Any] | None,
    allow_short: bool,
) -> tuple[str, float, int] | None:
    """Resolve a ``next_open`` close at ``bar`` under the shared open-precedence rule.

    Returns ``(reason, price, reopen_side)`` when a closing/reversal signal executes on
    ``bar`` — price is always the bar's **open**, labelled with the gapped risk reason
    when the open is already through a touched level (worse than the level, as a resting
    stop experiences on a gap) else ``"signal"``. Returns ``None`` when no signal closes
    the position, so the caller keeps its intra-bar (level) accounting.
    """
    closes, reopen = signal_closes_and_reopens(exec_signals, side, bar, allow_short)
    if not closes:
        return None
    touched = touched_levels_at(
        exits,
        data,
        side=side,
        entry_price=entry_price,
        entry_bar=entry_bar,
        bar=bar,
        aux_data=aux_data,
    )
    resolved = open_precedence_exit(
        side=side,
        open_price=float(data.open[bar]),
        touched=touched,
        signal_closes=True,
    )
    if resolved is None:  # signal_closes=True guarantees a result; guard for mypy.
        return None
    reason, price = resolved
    return reason, float(price), reopen


def resolve_synthesized_exit(
    exits: tuple[Any, ...],
    data: MarketData,
    exec_signals: Signals,
    *,
    side: int,
    entry_price: float,
    entry_bar: int,
    aux_data: Mapping[str, Any] | None,
    allow_short: bool,
    timing: ExecutionTiming = "same_close",
) -> tuple[int, float, str, int] | None:
    """Exit of a reversal leg vectorbt dropped, scanning forward from ``entry_bar``.

    The leg enters at the open of ``entry_bar`` (the bar vectorbt refused to reverse on)
    and is held by the reference engines until the first closing signal or first touched
    risk exit at or after :func:`~ube.core.execution.first_risk_check_bar` — for the
    ``next_open`` synthesis this is ``entry_bar`` itself. On a closing-signal bar the
    shared open-precedence rule prices the fill at the open (gapped risk reason, else
    ``"signal"``); on a level-only bar the winning level's realistic fill price is booked
    (same :func:`first_reached_exit` pick as :func:`core_stop_override`).

    Returns ``(bar, price, reason, reopen_side)`` or ``None`` when the leg is still held
    at the end of the run.
    """
    n = data.n_bars
    if not (0 <= entry_bar < n):
        return None
    for bar in range(first_risk_check_bar(entry_bar, timing), n):
        closes, reopen = signal_closes_and_reopens(exec_signals, side, bar, allow_short)
        if closes:
            touched = touched_levels_at(
                exits,
                data,
                side=side,
                entry_price=entry_price,
                entry_bar=entry_bar,
                bar=bar,
                aux_data=aux_data,
            )
            resolved = open_precedence_exit(
                side=side,
                open_price=float(data.open[bar]),
                touched=touched,
                signal_closes=True,
            )
            if resolved is None:  # signal_closes=True guarantees a result; mypy guard.
                continue
            reason, price = resolved
            return bar, float(price), reason, reopen
        fired = _exits_fired_at(
            exits, data, side, entry_price, entry_bar, bar, aux_data, timing=timing
        )
        if fired:
            pick = first_reached_exit(
                [lvl for _, lvl in fired], open_price=float(data.open[bar])
            )
            reason, level = fired[0 if pick is None else pick]
            return bar, float(level), reason, 0
    return None
