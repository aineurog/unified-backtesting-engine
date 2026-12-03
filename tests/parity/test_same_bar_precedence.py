"""Same-bar exit precedence: every engine must produce a *physically realisable* fill
sequence (no "exit at the stop level AND reverse at the open in one bar").

A reversal decided on bar *t* executes on bar *t+1* under ``next_open``. If that execution
bar also wicks through the open position's stop, the two engines disagreed on precedence:
one booked the long's exit at the stop *level* (below the open) while *also* opening the
reversal short at the bar's *open* — a sequence no real broker can print, because the long
would have been flattened at the open (100) before price ever reached the 98 stop. The
shared rule (:func:`ube.core.risk.exits.open_precedence_exit`) makes the open win.

This suite asserts the *invariant* rather than a cross-engine equality: a touched stop fills
at the open price only when the open gapped through it, so an engine that opens a short at
the open cannot also report the long leaving at a level below that open. It also asserts the
reversal leg is actually booked: vectorbt's fold synthesises the leg its native stop used to
drop, so it must now open the short on the execution bar just like backtrader and nautilus.
"""

from __future__ import annotations

import numpy as np
import pytest

import ube
from ube.core.config import BacktestConfig, SignalConfig
from ube.core.data import MarketData
from ube.core.ledger import EventType
from ube.core.risk.exits import RiskConfig, StopLoss
from ube.core.signals import from_target
from ube.testing.synthetic import PRESETS

ENGINE_NAMES = ("vectorbt", "backtrader", "nautilus")

#: The reversal exec bar (bar 3) is the collision; bar 1 fills the initial long at 100.
_EXEC_BAR = 3


def _scenario(exec_open: float, exec_low: float, exec_close: float) -> MarketData:
    """Long entry fills bar 1 @100, reversal decided bar 2, executes bar 3 (caller-shaped)."""
    return MarketData.from_records(
        [
            {"open": 100.0, "high": 100.0, "low": 100.0, "close": 100.0,
             "volume": 1000.0, "timestamp": "2024-01-01T00:00:00Z"},
            {"open": 100.0, "high": 100.5, "low": 99.5, "close": 100.0,
             "volume": 1000.0, "timestamp": "2024-01-01T01:00:00Z"},  # long entry @100
            {"open": 100.0, "high": 100.5, "low": 99.5, "close": 100.0,
             "volume": 1000.0, "timestamp": "2024-01-01T02:00:00Z"},  # reversal decision
            {"open": exec_open, "high": 100.5, "low": exec_low, "close": exec_close,
             "volume": 1000.0, "timestamp": "2024-01-01T03:00:00Z"},  # exec bar
            {"open": exec_close, "high": max(exec_close, 99.5), "low": min(exec_close, 99.0),
             "close": exec_close, "volume": 1000.0, "timestamp": "2024-01-01T04:00:00Z"},
            {"open": exec_close, "high": max(exec_close, 99.5), "low": min(exec_close, 99.0),
             "close": exec_close, "volume": 1000.0, "timestamp": "2024-01-01T05:00:00Z"},
        ]
    )


def _adjacent_scenario(exec_low: float, exec_close: float) -> MarketData:
    """Long entry fills bar 1; the reversal is decided ON the entry bar and executes bar 2.

    The entry bar (bar 1) and the reversal's execution bar (bar 2) are adjacent, so the
    stop is submitted and must be pre-empted within the very next bar — the case where a
    cancel issued on the entry bar is not yet reflected in the order cache.
    """
    return MarketData.from_records(
        [
            {"open": 100.0, "high": 100.0, "low": 100.0, "close": 100.0,
             "volume": 1000.0, "timestamp": "2024-01-01T00:00:00Z"},
            {"open": 100.0, "high": 100.5, "low": 99.5, "close": 100.0,
             "volume": 1000.0, "timestamp": "2024-01-01T01:00:00Z"},  # long entry; flip decided
            {"open": 100.0, "high": 100.5, "low": exec_low, "close": exec_close,
             "volume": 1000.0, "timestamp": "2024-01-01T02:00:00Z"},  # reversal exec bar
            {"open": exec_close, "high": max(exec_close, 99.5), "low": min(exec_close, 99.0),
             "close": exec_close, "volume": 1000.0, "timestamp": "2024-01-01T03:00:00Z"},
            {"open": exec_close, "high": max(exec_close, 99.5), "low": min(exec_close, 99.0),
             "close": exec_close, "volume": 1000.0, "timestamp": "2024-01-01T04:00:00Z"},
            {"open": exec_close, "high": max(exec_close, 99.5), "low": min(exec_close, 99.0),
             "close": exec_close, "volume": 1000.0, "timestamp": "2024-01-01T05:00:00Z"},
        ]
    )


def _run(tmp_path, engine: str, md: MarketData, targets: np.ndarray, tag: str = "sb"):
    cfg = BacktestConfig(
        instrument=PRESETS["crypto_perp"].instrument,
        engine=engine,
        signal=SignalConfig(on_opposite_signal="reverse"),
        risk=RiskConfig(exit=(StopLoss(percent=0.02),)),
        engine_overrides={"starting_balance": 100_000.0},
    )
    signals = from_target(targets)
    return ube.run(md, signals, cfg, log_path=str(tmp_path / f"{tag}_{engine}.db"))


def _fills_by_bar(md: MarketData, result) -> dict[int, list[tuple[int, float, str | None]]]:
    ts_to_idx = {int(ts): i for i, ts in enumerate(md.timestamps.as_unit("ns").asi8)}
    out: dict[int, list[tuple[int, float, str | None]]] = {}
    for e in result.ledger.events:
        if e.event_type is not EventType.FILL:
            continue
        idx = ts_to_idx.get(int(e.timestamp))
        out.setdefault(idx, []).append((e.side, float(e.price), e.exit_reason))
    return out


def _assert_no_impossible_hybrid(
    md: MarketData, result, *, open_price: float, exec_bar: int = _EXEC_BAR
) -> None:
    """If a short opened on the exec bar at the open, the long cannot also leave below it."""
    fills = _fills_by_bar(md, result).get(exec_bar, [])
    opened_short = any(side == -1 and reason is None for side, _px, reason in fills)
    if not opened_short:
        return  # engine did not reverse on this bar — nothing impossible to assert.
    closed_long = [px for side, px, reason in fills if side == -1 and reason is not None]
    assert closed_long, "reversal opened but the long's closing fill is missing"
    # A real exit books at/above the open (slippage is a few basis points, not the whole
    # stop distance); exiting at the 98 level while shorting at the 100 open is the bug.
    tol = 0.01 * open_price
    assert all(px >= open_price - tol for px in closed_long), (
        f"impossible same-bar sequence: long closed at {closed_long} below open "
        f"{open_price} while a short opened at the open"
    )


def _assert_reversal_booked(md: MarketData, result, *, exec_bar: int) -> None:
    """Every engine — vectorbt included — must book the reversal leg on the exec bar."""
    fills = _fills_by_bar(md, result).get(exec_bar, [])
    assert any(
        side == -1 and reason is None for side, _px, reason in fills
    ), f"reversal leg dropped on bar {exec_bar}: {fills}"


@pytest.mark.parametrize("engine", ENGINE_NAMES)
def test_no_gap_reversal_is_physically_valid(engine: str, tmp_path) -> None:
    # Open 100 is above the 98 stop; the bar merely wicks to 97. The signal at the open
    # must pre-empt the intra-bar stop — the long leaves at ~100, no level fill below it.
    md = _scenario(exec_open=100.0, exec_low=97.0, exec_close=99.5)
    result = _run(tmp_path, engine, md, np.array([1, 1, -1, -1, -1, 0]))
    _assert_no_impossible_hybrid(md, result, open_price=100.0)
    _assert_reversal_booked(md, result, exec_bar=_EXEC_BAR)


@pytest.mark.parametrize("engine", ENGINE_NAMES)
def test_gap_reversal_is_physically_valid(engine: str, tmp_path) -> None:
    # Open 97 gapped through the 98 stop; the stop fires at the open. A valid engine never
    # fills the long at the (better) 98 level on the same bar it reverses at the open.
    md = _scenario(exec_open=97.0, exec_low=96.0, exec_close=99.0)
    result = _run(tmp_path, engine, md, np.array([1, 1, -1, -1, -1, 0]))
    _assert_no_impossible_hybrid(md, result, open_price=97.0)
    _assert_reversal_booked(md, result, exec_bar=_EXEC_BAR)


@pytest.mark.parametrize("engine", ENGINE_NAMES)
def test_adjacent_reversal_is_physically_valid(engine: str, tmp_path) -> None:
    # The reversal is decided on the entry bar (flip 1 -> -1 at bar 1) and executes bar 2,
    # whose low (97) wicks through the 98 stop. The stop submitted on the entry bar must
    # be pre-empted, not fill at 98 while the reversal shorts at the 100 open.
    md = _adjacent_scenario(exec_low=97.0, exec_close=99.5)
    result = _run(
        tmp_path, engine, md, np.array([1, -1, -1, -1, 0, 0]), tag="adj"
    )
    _assert_no_impossible_hybrid(md, result, open_price=100.0, exec_bar=2)
    _assert_reversal_booked(md, result, exec_bar=2)
