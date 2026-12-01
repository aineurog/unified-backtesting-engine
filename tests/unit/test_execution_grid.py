"""Two-grid kernel tests (§6.1, §8): signal-grid → execution-grid translation.

Covers the pure, vectorized :mod:`ube.core.execution_grid` translation with no engine in
the loop: the bar-extent windowing, the per-timing flag placement, the adapter-timing
rewrite, causal aux projection, warm-up translation, and the ``TimeExit(bars=...)``
rejection. The end-to-end behaviour on a real engine lives in
``tests/integration/test_two_grid.py``.
"""

from __future__ import annotations

from datetime import timedelta

import numpy as np
import pandas as pd
import pytest

from ube.core.data import MarketData
from ube.core.errors import ConfigError, DataShapeError, InvalidSignalError
from ube.core.execution_grid import build_execution_plan, slice_fine_to_coarse
from ube.core.risk.exits import TimeExit
from ube.core.signals import Signals


def _fine(n: int = 12) -> MarketData:
    """A clean hourly grid: open==close==100+i, high/low a tick either side."""
    index = pd.date_range("2024-01-01", periods=n, freq="h", tz="UTC")
    close = 100.0 + np.arange(n, dtype=float)
    return MarketData(
        open=close.copy(),
        high=close + 1.0,
        low=close - 1.0,
        close=close,
        volume=np.ones(n),
        index=index,
    )


def _aggregate(fine: MarketData, k: int) -> MarketData:
    """Aggregate every ``k`` fine bars into one coarse bar (first open, last close)."""
    n = fine.n_bars // k
    o = fine.open.reshape(n, k)
    h = fine.high.reshape(n, k)
    low = fine.low.reshape(n, k)
    c = fine.close.reshape(n, k)
    v = fine.volume.reshape(n, k)
    return MarketData(
        open=o[:, 0].copy(),
        high=h.max(axis=1),
        low=low.min(axis=1),
        close=c[:, -1].copy(),
        volume=v.sum(axis=1),
        index=fine.index[::k],
    )


def _signals(n: int, *, long_entry=None) -> Signals:
    z = np.zeros(n, dtype=bool)
    le = z if long_entry is None else np.asarray(long_entry, dtype=bool)
    return Signals(long_entry=le, long_exit=z.copy(), short_entry=z.copy(), short_exit=z.copy())


# ---------------------------------------------------------------------------
# Placement (bar timestamps are left edges; a signal bar t closes at C[t+1]).
# 12 fine hourly bars, k=4 → coarse bars at 00:00, 04:00, 08:00 with fine extents
# [0,4), [4,8), [8,12).
# ---------------------------------------------------------------------------


def test_same_close_places_flag_on_last_fine_bar_of_the_decision_bar():
    fine = _fine()
    coarse = _aggregate(fine, 4)
    sig = _signals(3, long_entry=[True, False, False])
    plan = build_execution_plan(
        coarse, fine, sig, None, execution_timing="same_close", warmup_bars=0
    )
    assert np.nonzero(plan.signals.long_entry)[0].tolist() == [3]  # end[0]-1
    assert plan.execution_timing == "same_close"


def test_next_close_places_flag_on_last_fine_bar_of_the_next_signal_bar():
    fine = _fine()
    coarse = _aggregate(fine, 4)
    sig = _signals(3, long_entry=[True, False, False])
    plan = build_execution_plan(
        coarse, fine, sig, None, execution_timing="next_close", warmup_bars=0
    )
    assert int(np.argmax(plan.signals.long_entry)) == 7  # end[1]-1
    # The flag now sits on the fill bar, so the adapter must use same_close timing.
    assert plan.execution_timing == "same_close"


def test_next_open_places_flag_one_fine_bar_before_the_next_open():
    fine = _fine()
    coarse = _aggregate(fine, 4)
    sig = _signals(3, long_entry=[True, False, False])
    plan = build_execution_plan(
        coarse, fine, sig, None, execution_timing="next_open", warmup_bars=0
    )
    assert int(np.argmax(plan.signals.long_entry)) == 3  # start[1]-1
    # The adapter's native one-bar shift lands the fill on the next open (fine bar 4).
    assert plan.execution_timing == "next_open"


def test_next_timings_drop_a_decision_on_the_final_signal_bar():
    for timing in ("next_open", "next_close"):
        fine = _fine()
        coarse = _aggregate(fine, 4)
        sig = _signals(3, long_entry=[False, False, True])
        plan = build_execution_plan(
            coarse, fine, sig, None, execution_timing=timing, warmup_bars=0
        )
        assert not plan.signals.long_entry.any(), timing


def test_same_close_fills_a_decision_on_the_final_signal_bar():
    fine = _fine()
    coarse = _aggregate(fine, 4)
    sig = _signals(3, long_entry=[False, False, True])
    plan = build_execution_plan(
        coarse, fine, sig, None, execution_timing="same_close", warmup_bars=0
    )
    assert int(np.argmax(plan.signals.long_entry)) == 11  # end[2]-1


def test_all_four_columns_are_expanded_independently():
    fine = _fine()
    coarse = _aggregate(fine, 4)
    sig = Signals(
        long_entry=np.array([True, False, False]),
        long_exit=np.array([False, True, False]),
        short_entry=np.array([False, False, True]),
        short_exit=np.array([True, False, False]),
    )
    plan = build_execution_plan(
        coarse, fine, sig, None, execution_timing="same_close", warmup_bars=0
    )
    assert np.nonzero(plan.signals.long_entry)[0].tolist() == [3]
    assert np.nonzero(plan.signals.long_exit)[0].tolist() == [7]
    assert np.nonzero(plan.signals.short_entry)[0].tolist() == [11]
    assert np.nonzero(plan.signals.short_exit)[0].tolist() == [3]


# ---------------------------------------------------------------------------
# Windowed execution data.
# ---------------------------------------------------------------------------


def test_plan_data_is_the_windowed_fine_grid():
    fine = _fine(16)
    coarse = _aggregate(fine, 4)
    plan = build_execution_plan(
        coarse, fine, _signals(4), None, execution_timing="next_open", warmup_bars=0
    )
    assert plan.data.n_bars == 16
    assert plan.data.timestamps[0] == fine.timestamps[0]


def test_slice_fine_to_coarse_bounds_the_final_bar_with_the_full_index():
    fine = _fine(16)  # 00:00 .. 15:00
    full_coarse_index = fine.index[::4]  # 00, 04, 08, 12
    coarse = _aggregate(fine, 4)
    # Pretend a date_range dropped the last coarse bar (12:00); its span still runs to 12:00.
    sliced = MarketData(
        open=coarse.open[:3],
        high=coarse.high[:3],
        low=coarse.low[:3],
        close=coarse.close[:3],
        volume=coarse.volume[:3],
        index=coarse.index[:3],
    )
    windowed = slice_fine_to_coarse(fine, sliced, coarse_full_index=full_coarse_index)
    assert windowed.n_bars == 12  # 00:00 .. 11:00, exclusive of the next formation (12:00)
    assert windowed.timestamps[-1] == pd.Timestamp("2024-01-01 11:00", tz="UTC")

    # Without the full index the final slice runs to end-of-data.
    unbounded = slice_fine_to_coarse(fine, sliced)
    assert unbounded.n_bars == 16


def test_slice_fine_to_coarse_rejects_a_window_with_no_execution_bar():
    fine = _fine(12)
    late = pd.Timestamp("2024-01-01 20:00", tz="UTC")
    coarse = MarketData(
        open=np.array([100.0]),
        high=np.array([101.0]),
        low=np.array([99.0]),
        close=np.array([100.0]),
        volume=np.array([1.0]),
        index=pd.DatetimeIndex([late]),
    )
    with pytest.raises(DataShapeError):
        slice_fine_to_coarse(fine, coarse)


# ---------------------------------------------------------------------------
# Alignment validation.
# ---------------------------------------------------------------------------


def test_misaligned_signal_boundary_raises():
    fine = _fine(12)
    coarse = _aggregate(fine, 4)
    bad_index = pd.DatetimeIndex(
        [fine.index[0], fine.index[4] + pd.Timedelta(minutes=30), fine.index[8]]
    )
    bad = MarketData(
        open=coarse.open,
        high=coarse.high,
        low=coarse.low,
        close=coarse.close,
        volume=coarse.volume,
        index=bad_index,
    )
    with pytest.raises(DataShapeError):
        build_execution_plan(
            bad, fine, _signals(3), None, execution_timing="next_open", warmup_bars=0
        )


def test_signals_length_mismatch_raises_invalid_signal():
    fine = _fine()
    coarse = _aggregate(fine, 4)
    with pytest.raises(InvalidSignalError):
        build_execution_plan(
            coarse, fine, _signals(2), None, execution_timing="next_open", warmup_bars=0
        )


# ---------------------------------------------------------------------------
# Warm-up translation (signal bars → execution bars).
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("warmup", "expected"),
    [(0, 0), (1, 4), (2, 8), (3, 12), (99, 12)],
)
def test_warmup_translates_to_execution_bars(warmup, expected):
    fine = _fine()
    coarse = _aggregate(fine, 4)
    plan = build_execution_plan(
        coarse, fine, _signals(3), None, execution_timing="next_open", warmup_bars=warmup
    )
    assert plan.warmup_bars == expected


def test_negative_warmup_raises():
    fine = _fine()
    coarse = _aggregate(fine, 4)
    with pytest.raises(ConfigError):
        build_execution_plan(
            coarse, fine, _signals(3), None, execution_timing="next_open", warmup_bars=-1
        )


# ---------------------------------------------------------------------------
# Causal aux projection onto the execution grid.
# ---------------------------------------------------------------------------


def test_coarse_length_aux_array_is_shifted_then_forward_filled():
    fine = _fine()
    coarse = _aggregate(fine, 4)
    aux = {"atr": np.array([1.0, 2.0, 3.0])}
    plan = build_execution_plan(
        coarse, fine, _signals(3), aux, execution_timing="next_open", warmup_bars=0
    )
    # shift one coarse bar (seeding the first), then ffill onto hourly bars: coarse ts
    # 00→1, 04→1, 08→2; the trailing coarse value 3 is never visible.
    assert plan.aux_data["atr"].tolist() == [1.0] * 8 + [2.0] * 4


def test_fine_length_aux_array_is_used_verbatim():
    fine = _fine()
    coarse = _aggregate(fine, 4)
    values = np.arange(12, dtype=float)
    plan = build_execution_plan(
        coarse, fine, _signals(3), {"vol": values}, execution_timing="next_open", warmup_bars=0
    )
    assert np.array_equal(plan.aux_data["vol"], values)
    assert plan.aux_data["vol"].dtype == np.float64


def test_aux_marketdata_is_forwarded_unchanged():
    fine = _fine()
    coarse = _aggregate(fine, 4)
    aux_md = _fine(4)
    plan = build_execution_plan(
        coarse, fine, _signals(3), {"atr": aux_md}, execution_timing="next_open", warmup_bars=0
    )
    assert plan.aux_data["atr"] is aux_md


def test_aux_array_of_wrong_length_raises():
    fine = _fine()
    coarse = _aggregate(fine, 4)
    with pytest.raises(DataShapeError):
        build_execution_plan(
            coarse,
            fine,
            _signals(3),
            {"x": np.zeros(5)},
            execution_timing="next_open",
            warmup_bars=0,
        )


def test_aux_array_must_be_one_dimensional():
    fine = _fine()
    coarse = _aggregate(fine, 4)
    with pytest.raises(DataShapeError):
        build_execution_plan(
            coarse,
            fine,
            _signals(3),
            {"x": np.zeros((3, 2))},
            execution_timing="next_open",
            warmup_bars=0,
        )


# ---------------------------------------------------------------------------
# TimeExit on two grids: bars form rejected, wall-clock duration accepted.
# ---------------------------------------------------------------------------


def test_bar_time_exit_is_rejected_on_a_two_grid_run():
    fine = _fine()
    coarse = _aggregate(fine, 4)
    with pytest.raises(ConfigError, match="TimeExit"):
        build_execution_plan(
            coarse,
            fine,
            _signals(3),
            None,
            execution_timing="next_open",
            warmup_bars=0,
            exits=(TimeExit(bars=2),),
        )


def test_duration_time_exit_is_accepted_on_a_two_grid_run():
    fine = _fine()
    coarse = _aggregate(fine, 4)
    plan = build_execution_plan(
        coarse,
        fine,
        _signals(3),
        None,
        execution_timing="next_open",
        warmup_bars=0,
        exits=(TimeExit(duration=timedelta(hours=2)),),
    )
    assert plan.data.n_bars == 12
