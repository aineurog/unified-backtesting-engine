"""Two-timeframe execution: signal grid vs execution grid (§6.1, §8).

A backtest normally runs one bar grid: signals, indicators, fills, and every risk exit are
evaluated on the same bars. When the caller supplies finer *execution* data (e.g. minute
bars) alongside the coarser *signal* data (e.g. 4h or irregular dollar bars), the two roles
split:

* the **signal grid** (``data``) keeps decisions and indicators — a ``True`` flag on a
  signal bar means "decided at that bar's close", and an exit's ATR / trailing extreme
  that is defined on the strategy clock is read there;
* the **execution grid** (``execution_data``) is where fills happen and where the risk
  path (TP / SL / ATR / trailing / chandelier / time exits) is simulated, bar by bar.

This module is the single, pure, vectorized translation between the two grids. It never
touches an engine: it expands the four decision-time signal columns from the signal grid
onto the execution grid, projects any precomputed ``aux_data`` array causally onto that
grid, and rewrites the ``execution_timing`` an adapter should use so that a flag placed on
a given execution bar fills at the price the two-grid contract requires. The adapters stay
grid-agnostic — they receive canonical fine-grid ``MarketData`` + ``Signals`` and run exactly
as they do for a single grid.

Placement rule (bar timestamps are left edges; a signal bar ``t`` closes at ``C[t+1]``):

``same_close``
    A decision on signal bar ``t`` fills at that bar's close — the last execution bar of
    signal bar ``t`` (``end[t] - 1``), at its close.
``next_close``
    Fills at the close of signal bar ``t + 1`` — the last execution bar of ``t + 1``.
``next_open``
    Fills at the open of signal bar ``t + 1`` — the first execution bar of ``t + 1``. The
    adapter fills it at that bar's open, so the decision flag is placed one execution bar
    earlier (``start[t + 1] - 1``) for its native one-bar shift to land the fill there.

Close-side timings use the adapter's ``same_close`` timing (flag on the fill bar); the
open-side timing uses the adapter's ``next_open`` timing (flag one bar earlier). Either ways
the fill price is the one the contract calls for: the signal bar's close for the close-side
forms, the next signal bar's open for ``next_open``.

**Time exits.** ``TimeExit(duration=...)`` is measured in wall-clock time and is evaluated
on the execution grid directly, so it needs no translation. ``TimeExit(bars=N)`` counts
*bars of the strategy clock* (the signal grid) — the only definition that stays meaningful
on irregular (dollar/event) signal bars — and cannot be reconstructed as a fixed execution
bar count once entries can land inside a coarse bar. A two-grid run therefore rejects it and
points at the duration form; a single-grid run is unaffected.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, cast

import numpy as np
import pandas as pd

from ube.core.data import MarketData
from ube.core.errors import ConfigError, DataShapeError, InvalidSignalError
from ube.core.execution import ExecutionTiming
from ube.core.risk.aux import _align_aux
from ube.core.risk.exits import Exit, TimeExit
from ube.core.signals import Signals

__all__ = ["ExecutionPlan", "build_execution_plan", "slice_fine_to_coarse"]


@dataclass(frozen=True)
class ExecutionPlan:
    """The translated single-instrument inputs for a two-grid run.

    Attributes:
        data: The execution-grid bars the adapter runs on (windowed to the signal period).
        signals: The four decision-time columns expanded onto the execution grid.
        aux_data: ``aux_data`` with every precomputed array projected causally onto the
            execution grid; a ``MarketData`` value is passed through for the adapter to
            project itself; ``None`` when the caller supplied no aux data.
        execution_timing: The timing the adapter must run with: ``next_open`` for the
            open-side form, ``same_close`` for either close-side form.
        warmup_bars: ``warmup_bars`` translated from signal bars to execution bars, so the
            same wall-clock start is excluded from the result curve and benchmark.
    """

    data: MarketData
    signals: Signals
    aux_data: Mapping[str, Any] | None
    execution_timing: ExecutionTiming
    warmup_bars: int


def _ns(index: pd.DatetimeIndex) -> np.ndarray:
    """The index as int64 epoch nanoseconds."""
    return cast(np.ndarray, index.as_unit("ns").asi8)


def slice_fine_to_coarse(
    fine: MarketData,
    coarse: MarketData,
    *,
    coarse_full_index: pd.DatetimeIndex | None = None,
) -> MarketData:
    """Window ``fine`` to the calendar span covered by the (already-sliced) ``coarse`` bars.

    The execution data must cover exactly the time the signal bars cover — no leading bars
    before the first signal bar (which would extend the equity curve backwards) and no
    bars past the last included signal bar's own span. The fine bars of an *interior*
    signal bar run up to the next signal bar's formation time; the final included signal
    bar's span runs to end-of-data, or to the next formation time in ``coarse_full_index``
    when a ``date_range`` dropped later signal bars.

    Args:
        fine: The full execution-grid bars.
        coarse: The signal bars actually run (already ``date_range``-sliced).
        coarse_full_index: The *unsliced* signal index, used to find the end boundary of
            the last included signal bar when it is not the last signal bar overall.

    Returns:
        The execution bars in ``[coarse.timestamps[0], boundary)``.

    Raises:
        DataShapeError: when no execution bar falls in the window.
    """
    c_ts = _ns(coarse.timestamps)
    f_ts = _ns(fine.timestamps)
    start = int(c_ts[0])
    end: int | None = None
    if coarse_full_index is not None:
        full = _ns(coarse_full_index)
        pos = int(np.searchsorted(full, c_ts[-1], side="left"))
        if pos + 1 < len(full):
            end = int(full[pos + 1])
    mask = f_ts >= start
    if end is not None:
        mask &= f_ts < end
    if not mask.any():
        raise DataShapeError(
            "execution_data has no bars inside the signal period "
            f"[{coarse.timestamps[0]}, {coarse.timestamps[-1]}]"
        )
    return MarketData(
        open=fine.open[mask],
        high=fine.high[mask],
        low=fine.low[mask],
        close=fine.close[mask],
        volume=fine.volume[mask],
        index=fine.index[mask],
    )


def _bar_extents(coarse: MarketData, fine: MarketData) -> tuple[np.ndarray, np.ndarray]:
    """Per-signal-bar half-open ranges of execution bars: ``(start, end)``.

    ``start[b]`` is the first execution bar whose timestamp is signal bar ``b``'s formation
    time; ``end[b]`` is the first execution bar of signal bar ``b + 1`` (exclusive), or the
    bar count for the last signal bar (its trailing execution bars are all its own). When
    the input is aligned every signal bar owns at least one execution bar.
    """
    c_ts = _ns(coarse.timestamps)
    f_ts = _ns(fine.timestamps)
    n = len(c_ts)
    start = np.searchsorted(f_ts, c_ts, side="left")
    found = start < len(f_ts)
    aligned = np.zeros(n, dtype=bool)
    aligned[found] = f_ts[start[found]] == c_ts[found]
    if not aligned.all():
        b = int(np.argmax(~aligned))
        raise DataShapeError(
            "execution_data must share the signal bar boundaries: signal bar "
            f"{b} forms at {coarse.timestamps[b]} but no execution bar does"
        )
    if n >= 2 and np.any(np.diff(start) <= 0):
        b = int(np.argmax(np.diff(start) <= 0))
        raise DataShapeError(
            "each signal bar must contain at least one execution bar: signal bar "
            f"{b} ({coarse.timestamps[b]}) spans no execution bar"
        )
    end = np.empty(n, dtype=np.int64)
    end[:-1] = start[1:]
    end[-1] = len(f_ts)
    return start, end


def _place(
    column: np.ndarray, start: np.ndarray, end: np.ndarray, timing: ExecutionTiming
) -> np.ndarray:
    """Expand one signal-grid bool column onto the execution grid (§6.1)."""
    n = column.shape[0]
    m = int(end[-1])
    out = np.zeros(m, dtype=bool)
    true_bars = np.nonzero(column)[0]
    if true_bars.size == 0:
        return out
    if timing == "same_close":
        out[end[true_bars] - 1] = True
        return out
    # next_open / next_close need signal bar t+1; a decision on the final bar never fills.
    has_next = true_bars[true_bars + 1 <= n - 1]
    if has_next.size == 0:
        return out
    if timing == "next_open":
        # Fill at the first execution bar of t+1 (its open); place the flag one bar earlier
        # so the adapter's native one-bar shift lands the fill on the open.
        out[start[has_next + 1] - 1] = True
    else:  # next_close
        out[end[has_next + 1] - 1] = True
    return out


def _adapter_timing(timing: ExecutionTiming) -> ExecutionTiming:
    """The adapter timing that fills a flag placed by :func:`_place` at the right price."""
    return "next_open" if timing == "next_open" else "same_close"


def _project_aux(
    aux_data: Mapping[str, Any] | None,
    coarse: MarketData,
    fine: MarketData,
) -> Mapping[str, Any] | None:
    """Project every precomputed aux array causally onto the execution grid.

    A ``MarketData`` value is forwarded unchanged: the risk layer already projects a
    coarser OHLCV series onto whatever grid it is handed (shifting one aux bar and
    forward-filling), so passing the fine bars through produces the causal fine-grid series
    for free. A precomputed 1-D array of signal-bar length is projected the same way
    (:func:`~ube.core.risk.aux._align_aux`); an array already of execution-bar length is
    used verbatim. Any other length is a shape error.
    """
    if aux_data is None:
        return None
    out: dict[str, Any] = {}
    for name, value in aux_data.items():
        if isinstance(value, MarketData):
            out[name] = value
            continue
        arr = np.asarray(value)
        if arr.ndim != 1:
            raise DataShapeError(f"aux_data[{name!r}] must be 1-D; got shape {arr.shape}")
        if arr.shape[0] == coarse.n_bars:
            out[name] = _align_aux(arr, coarse.timestamps, fine.timestamps)
        elif arr.shape[0] == fine.n_bars:
            out[name] = np.asarray(arr, dtype=np.float64)
        else:
            raise DataShapeError(
                f"aux_data[{name!r}] has length {arr.shape[0]}, matching neither the "
                f"{coarse.n_bars} signal bars nor the {fine.n_bars} execution bars"
            )
    return out


def _reject_bar_time_exits(exits: Sequence[Exit]) -> None:
    """Reject signal-bar ``TimeExit(bars=...)`` on a two-grid run (see the module docstring)."""
    for ex in exits:
        if isinstance(ex, TimeExit) and ex.bars is not None:
            raise ConfigError(
                "TimeExit(bars=...) counts signal bars and cannot be mapped onto "
                "execution_data once entries can fall inside a signal bar; use "
                "TimeExit(duration=...) for a two-grid run (an exact wall-clock hold), "
                "or omit execution_data"
            )


def build_execution_plan(
    coarse: MarketData,
    fine: MarketData,
    signals: Signals,
    aux_data: Mapping[str, Any] | None,
    *,
    execution_timing: ExecutionTiming,
    warmup_bars: int,
    exits: Sequence[Exit] = (),
    coarse_full_index: pd.DatetimeIndex | None = None,
) -> ExecutionPlan:
    """Translate one single-instrument two-grid run into fine-grid adapter inputs.

    Args:
        coarse: The signal-grid bars actually run (already ``date_range``-sliced).
        fine: The *full* execution-grid bars; windowed to the signal period here.
        signals: Decision-time signals on ``coarse`` (length ``coarse.n_bars``).
        aux_data: Named derived series referenced by exits/sizing; precomputed arrays are
            projected onto the execution grid.
        execution_timing: The caller's timing, measured on the signal timeframe.
        warmup_bars: ``BacktestConfig.warmup_bars`` in signal bars.
        exits: The configured exits; a signal-bar ``TimeExit`` is rejected here.
        coarse_full_index: The unsliced signal index, to bound the final included signal
            bar when ``date_range`` dropped later bars.

    Returns:
        The :class:`ExecutionPlan` the adapter should run.

    Raises:
        InvalidSignalError: ``signals`` is not aligned to ``coarse``.
        DataShapeError: ``execution_data`` is misaligned or does not cover the period.
        ConfigError: a signal-bar ``TimeExit`` is configured.
    """
    if signals.n_bars != coarse.n_bars:
        raise InvalidSignalError(
            f"signals cover {signals.n_bars} bars but the signal data has "
            f"{coarse.n_bars}; signal rows must be row-aligned with the signal bars"
        )
    if not (isinstance(warmup_bars, int) and warmup_bars >= 0):
        raise ConfigError(f"warmup_bars must be a non-negative integer; got {warmup_bars!r}")
    _reject_bar_time_exits(exits)

    windowed = slice_fine_to_coarse(
        fine, coarse, coarse_full_index=coarse_full_index
    )
    start, end = _bar_extents(coarse, windowed)

    n = coarse.n_bars
    m = windowed.n_bars
    expanded = Signals(
        long_entry=_place(signals.long_entry, start, end, execution_timing),
        long_exit=_place(signals.long_exit, start, end, execution_timing),
        short_entry=_place(signals.short_entry, start, end, execution_timing),
        short_exit=_place(signals.short_exit, start, end, execution_timing),
    )

    if warmup_bars <= 0:
        fine_warmup = 0
    elif warmup_bars >= n:
        fine_warmup = m
    else:
        fine_warmup = int(start[warmup_bars])

    return ExecutionPlan(
        data=windowed,
        signals=expanded,
        aux_data=_project_aux(aux_data, coarse, windowed),
        execution_timing=_adapter_timing(execution_timing),
        warmup_bars=fine_warmup,
    )
