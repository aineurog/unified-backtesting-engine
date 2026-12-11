"""Same-bar entry+exit re-entry, identical across every engine (backtest + paper).

Under ``next_open`` a decision fills at the *next* bar's open, so the position exists for
that whole bar and its high/low must be checked for a touched take-profit/stop
(:func:`ube.core.execution.first_risk_check_bar` returns the entry bar). vectorbt's native
``sl_stop``/``tp_stop`` deliberately ignore the entry bar, so a position that takes profit
on its own entry bar stays *open* in vectorbt where backtrader/nautilus have already closed
it. A later same-side entry signal is then swallowed: vectorbt sees itself as "already
positioned" and opens nothing, while the reference engines (flat again) take it.

This is the reported "vbt/vbtpro skip a trade when the trade opens and hits its exit on the
same bar" bug. Two discrete long signals, each filling and taking profit on its own entry
bar, must yield two round trips in every engine — no same-side re-entry may be dropped.
"""

from __future__ import annotations

import numpy as np

import ube
from ube.core.config import BacktestConfig, SignalConfig
from ube.core.data import MarketData
from ube.core.ledger import EventType
from ube.core.risk.exits import RiskConfig, StopLoss, TakeProfit
from ube.core.signals import Signals
from ube.papertrading import init, step
from ube.papertrading.config import PaperConfig
from ube.testing.synthetic import PRESETS

ENGINES = ("vectorbt", "backtrader", "nautilus")

INSTR = PRESETS["crypto_perp"].instrument
START = 100_000.0

# Bars 2 and 4 each open at 100 and wick to 103.5 — through the 3% take-profit (103) — so
# the long filling on that bar's open takes profit on the *same* bar. Bars 1 and 3 carry
# the discrete entry pulses (a decision on bar 1 fills on bar 2, etc.).
ROWS = [
    (100.0, 100.5, 99.5, 100.0),  # 0 history
    (100.0, 100.5, 99.5, 100.0),  # 1 signal A (fills bar 2)
    (100.0, 103.5, 99.9, 101.0),  # 2 entry A -> same-bar take-profit
    (100.0, 100.5, 99.5, 100.0),  # 3 signal B (fills bar 4)
    (100.0, 103.5, 99.9, 101.0),  # 4 entry B -> same-bar take-profit
    (100.0, 100.5, 99.5, 100.0),  # 5
]
LONG_ENTRY = [False, True, False, True, False, False]

# (side, entry_bar, exit_bar, reason) for both round trips.
EXPECTED_TRADES = ((1, 2, 2, "take_profit"), (1, 4, 4, "take_profit"))


def _market_data() -> MarketData:
    return MarketData.from_records(
        [
            {
                "open": o,
                "high": h,
                "low": lo,
                "close": c,
                "volume": 1000.0,
                "timestamp": f"2024-01-01T13:{13 + i:02d}:00Z",
            }
            for i, (o, h, lo, c) in enumerate(ROWS)
        ]
    )


def _signals() -> Signals:
    long_entry = np.array(LONG_ENTRY, dtype=bool)
    z = np.zeros(len(long_entry), dtype=bool)
    return Signals(long_entry=long_entry, long_exit=z, short_entry=z, short_exit=z)


def _exits() -> tuple[TakeProfit, StopLoss]:
    return (TakeProfit(percent=0.03), StopLoss(percent=0.05))


def _bar_index(md: MarketData) -> dict[int, int]:
    return {int(ts): i for i, ts in enumerate(md.timestamps.as_unit("ns").asi8)}


def _backtest_structures() -> dict[str, tuple[tuple[int, int, int, str], ...]]:
    md = _market_data()
    bars = _bar_index(md)
    out: dict[str, tuple[tuple[int, int, int, str], ...]] = {}
    for engine in ENGINES:
        cfg = BacktestConfig(
            instrument=INSTR,
            engine=engine,
            signal=SignalConfig(on_opposite_signal="reverse"),
            risk=RiskConfig(exit=_exits()),
            execution_timing="next_open",
            engine_overrides={"starting_balance": START},
        )
        result = ube.run(md, _signals(), cfg, log_path=None)
        out[engine] = tuple(
            (
                t.side,
                bars[int(t.entry_timestamp)],
                bars[int(t.exit_timestamp)],
                t.exit_reason,
            )
            for t in result.trades
        )
    return out


def _paper_fills() -> dict[str, tuple[tuple[int, int, str | None], ...]]:
    md = _market_data()
    bars = _bar_index(md)
    base = BacktestConfig(
        instrument=INSTR,
        signal=SignalConfig(on_opposite_signal="reverse"),
        risk=RiskConfig(exit=_exits()),
        execution_timing="next_open",
    )
    out: dict[str, tuple[tuple[int, int, str | None], ...]] = {}
    for engine in ENGINES:
        cfg = PaperConfig(base=base, engine=engine, starting_balance=START)
        _, events = step(md, _signals(), init(cfg), cfg)
        out[engine] = tuple(
            (e.side, bars[int(e.timestamp)], e.exit_reason)
            for e in events
            if e.event_type is EventType.FILL
        )
    return out


def test_backtest_keeps_same_side_reentry() -> None:
    structures = _backtest_structures()
    # Every engine agrees, and every engine keeps both round trips.
    assert len(set(structures.values())) == 1, structures
    assert structures["backtrader"] == EXPECTED_TRADES, structures


def test_paper_keeps_same_side_reentry() -> None:
    fills = _paper_fills()
    # Every paper engine books the identical causal fill sequence.
    assert len(set(fills.values())) == 1, fills

    # Entry then same-bar exit on bar 2, then entry then same-bar exit on bar 4 — the
    # second same-side entry must not be swallowed while vectorbt thought it was still long.
    expected = (
        (1, 2, None),
        (-1, 2, "take_profit"),
        (1, 4, None),
        (-1, 4, "take_profit"),
    )
    assert fills["nautilus"] == expected, fills
