"""Risk-exit timing & gap pricing, identical across every engine (backtest + paper).

One physical rule, shared by vectorbt / backtrader / nautilus:

- A position can only be stopped/taken-profit on a bar whose high/low prints *after* it
  exists (:func:`ube.core.execution.first_risk_check_bar`). ``next_open`` fills at the
  entry bar's open, so that bar is checkable; a close fill (``same_close``/``next_close``)
  only exposes the next bar onward.
- A touched level fills at the bar **open** when the bar gaps through it, else at the
  level (:func:`ube.core.risk.exits.touched_fill_price`).

Each fixture is run through all three public backtest engines *and* all three paper
engines per execution timing. The assertions are twofold: every engine reproduces the
physical outcome, and every engine agrees on the ``(side, entry_bar, exit_bar, reason)``
of the round trip — no engine may lag a bar, miss an entry-bar touch, or book a gapped
level at the stale level.
"""

from __future__ import annotations

import numpy as np
import pytest

import ube
from ube.core.config import BacktestConfig, SignalConfig
from ube.core.data import MarketData
from ube.core.ledger import EventType
from ube.core.risk.exits import RiskConfig, StopLoss, TakeProfit
from ube.core.signals import from_target
from ube.papertrading import init, step
from ube.papertrading.config import PaperConfig
from ube.testing.synthetic import PRESETS

ENGINES = ("vectorbt", "backtrader", "nautilus")
TIMINGS = ("next_open", "same_close", "next_close")

INSTR = PRESETS["crypto_perp"].instrument
START = 100_000.0

# OHLC tuples. ``Z`` is flat at 100; ``W`` wicks to 97 (a 98 stop touch); ``G`` gaps below
# the stop; ``GUP`` gaps above a 103 take-profit.
Z = (100.0, 100.0, 100.0, 100.0)
Q = (100.0, 100.5, 99.5, 100.0)
W = (100.0, 100.5, 97.0, 100.0)
G = (95.0, 96.0, 94.0, 96.0)
GUP = (105.0, 106.0, 103.0, 105.0)

CASES: dict[str, list[tuple[float, float, float, float]]] = {
    # The entry bar itself wicks through the stop (bar 1 under next_*; bar 0 is flat under
    # same_close, and bar 1 is history under next_close so the position must survive).
    "entry_wick": [Z, W, Q, Q, Q, Q],
    # Bar 2 opens 95, gapped below the 98 stop.
    "gap_stop": [Z, Q, G, Q, Q, Q],
    # Bar 2 opens 105, gapped above the 103 take-profit.
    "gap_tp": [Z, Q, GUP, Q, Q, Q],
    # Bar 2 merely wicks to 97 — no gap, so the stop fills at its 98 level.
    "nogap_stop": [Z, Q, W, Q, Q, Q],
}

# Entry fill bar per timing (long entry signalled on bar 0).
ENTRY_BAR = {"next_open": 1, "same_close": 0, "next_close": 1}

# Expected round trip per (case, timing): (exit_bar, exit_reason, raw_fill_price). ``None``
# means the position must survive (the touch bar's range is already history).
EXPECTED: dict[tuple[str, str], tuple[int, str, float] | None] = {
    ("entry_wick", "next_open"): (1, "stop_loss", 98.0),
    ("entry_wick", "same_close"): (1, "stop_loss", 98.0),
    ("entry_wick", "next_close"): None,
    ("gap_stop", "next_open"): (2, "stop_loss", 95.0),
    ("gap_stop", "same_close"): (2, "stop_loss", 95.0),
    ("gap_stop", "next_close"): (2, "stop_loss", 95.0),
    ("gap_tp", "next_open"): (2, "take_profit", 105.0),
    ("gap_tp", "same_close"): (2, "take_profit", 105.0),
    ("gap_tp", "next_close"): (2, "take_profit", 105.0),
    ("nogap_stop", "next_open"): (2, "stop_loss", 98.0),
    ("nogap_stop", "same_close"): (2, "stop_loss", 98.0),
    ("nogap_stop", "next_close"): (2, "stop_loss", 98.0),
}


def _market_data(rows: list[tuple[float, float, float, float]]) -> MarketData:
    return MarketData.from_records(
        [
            {
                "open": o,
                "high": h,
                "low": lo,
                "close": c,
                "volume": 1000.0,
                "timestamp": f"2024-01-01T{i:02d}:00:00Z",
            }
            for i, (o, h, lo, c) in enumerate(rows)
        ]
    )


def _exits() -> tuple[StopLoss, TakeProfit]:
    return (StopLoss(percent=0.02), TakeProfit(percent=0.03))


def _bar_index(md: MarketData) -> dict[int, int]:
    return {int(ts): i for i, ts in enumerate(md.timestamps.as_unit("ns").asi8)}


def _run_backtest(engine: str, md: MarketData, timing: str):
    cfg = BacktestConfig(
        instrument=INSTR,
        engine=engine,
        signal=SignalConfig(on_opposite_signal="reverse"),
        risk=RiskConfig(exit=_exits()),
        execution_timing=timing,  # type: ignore[arg-type]
        engine_overrides={"starting_balance": START},
    )
    signals = from_target(np.array([1, 1, 1, 1, 1, 1]))
    return ube.run(md, signals, cfg, log_path=None)


def _run_paper(engine: str, md: MarketData, timing: str):
    base = BacktestConfig(
        instrument=INSTR,
        signal=SignalConfig(on_opposite_signal="reverse"),
        risk=RiskConfig(exit=_exits()),
        execution_timing=timing,  # type: ignore[arg-type]
    )
    cfg = PaperConfig(base=base, engine=engine, starting_balance=START)
    state = init(cfg)
    _, events = step(md, from_target(np.array([1, 1, 1, 1, 1, 1])), state, cfg)
    return events


@pytest.mark.parametrize("timing", TIMINGS)
@pytest.mark.parametrize("case", tuple(CASES))
def test_backtest_risk_timing_is_physical_and_engine_agnostic(case: str, timing: str) -> None:
    md = _market_data(CASES[case])
    bars = _bar_index(md)
    expected = EXPECTED[(case, timing)]

    structures: dict[str, tuple[int, int, int, str]] = {}
    for engine in ENGINES:
        result = _run_backtest(engine, md, timing)
        trades = result.trades
        if expected is None:
            assert trades == (), (
                f"{engine}/{case}/{timing}: position must survive the entry bar, "
                f"got {[(t.side, t.exit_reason) for t in trades]}"
            )
            continue
        assert len(trades) == 1, f"{engine}/{case}/{timing}: {result.trades}"
        t = trades[0]
        entry_bar = bars[int(t.entry_timestamp)]
        exit_bar = bars[int(t.exit_timestamp)]
        want_exit_bar, want_reason, want_fill = expected
        assert t.side == 1
        assert entry_bar == ENTRY_BAR[timing], (engine, case, timing, entry_bar)
        assert exit_bar == want_exit_bar, (engine, case, timing, exit_bar)
        assert t.exit_reason == want_reason, (engine, case, timing, t.exit_reason)
        # Entry fills at the bar open (100) and the exit at the level or the gapped open;
        # slippage is a few basis points, far below the 3-point stop/target distances.
        assert t.entry_price == pytest.approx(100.0, abs=0.2), (engine, case, timing)
        assert t.exit_price == pytest.approx(want_fill, abs=0.2), (
            engine, case, timing, t.exit_price, want_fill
        )
        structures[engine] = (t.side, entry_bar, exit_bar, t.exit_reason)

    if expected is None:
        assert structures == {}, structures
    else:
        assert len(set(structures.values())) == 1, structures


@pytest.mark.parametrize("timing", TIMINGS)
@pytest.mark.parametrize("case", tuple(CASES))
def test_paper_risk_timing_matches_backtest(case: str, timing: str) -> None:
    md = _market_data(CASES[case])
    bars = _bar_index(md)
    expected = EXPECTED[(case, timing)]

    fills_by_engine: dict[str, tuple[tuple[int, int, float, str | None], ...]] = {}
    for engine in ENGINES:
        events = _run_paper(engine, md, timing)
        fills = tuple(
            (e.side, bars[int(e.timestamp)], round(float(e.price), 6), e.exit_reason)
            for e in events
            if e.event_type is EventType.FILL
        )
        fills_by_engine[engine] = fills

    # Paper books the exact raw fold price (no slippage in the paper event), so all three
    # paper engines must agree on every fill to the tick.
    assert len(set(fills_by_engine.values())) == 1, fills_by_engine

    fills = fills_by_engine["vectorbt"]
    entries = [f for f in fills if f[0] == 1 and f[3] is None]
    assert len(entries) == 1 and entries[0][1] == ENTRY_BAR[timing]
    assert entries[0][2] == pytest.approx(100.0)

    exits = [f for f in fills if f[3] is not None]
    if expected is None:
        assert exits == [], f"{case}/{timing}: entry-bar wick must not fire: {fills}"
    else:
        want_exit_bar, want_reason, want_fill = expected
        assert len(exits) == 1, fills
        side, bar, price, reason = exits[0]
        assert side == -1
        assert bar == want_exit_bar
        assert reason == want_reason
        assert price == pytest.approx(want_fill)


# ---------------------------------------------------------------------------
# Close-trigger exits (trigger="close"): a decision at the *close*, executed at
# the timing's execution price. The entry bar's own close is a valid decision
# under next_open (the fill exists from that bar's open) but must execute on the
# next bar — never be booked back onto the entry bar's close.
# ---------------------------------------------------------------------------

# Bar 1 closes at 97, below the 98 entry-anchored stop; the stop is close-triggered.
_CLOSE_TRIGGER_ROWS = [
    Z,
    (100.0, 100.5, 96.0, 97.0),
    (97.0, 98.0, 96.5, 97.5),
    (97.5, 98.0, 97.0, 97.8),
    (97.8, 98.2, 97.3, 98.0),
    (98.0, 98.4, 97.6, 98.2),
]


@pytest.mark.parametrize(
    ("timing", "expected"),
    [
        # Decision close[1]=97 (<98) executes at bar 2's open (97) under next_open.
        ("next_open", (1, 2, "stop_loss", 97.0)),
        # Entry fills at bar 0's close; the decision and fill coincide on bar 1's close.
        ("same_close", (0, 1, "stop_loss", 97.0)),
        # next_close: the entry fills at close[1]=97 (stop level 95.06); no later close
        # breaches it, so the position survives.
        ("next_close", None),
    ],
)
def test_close_trigger_exit_timing_is_engine_agnostic(
    timing: str, expected: tuple[int, int, str, float] | None
) -> None:
    md = _market_data(_CLOSE_TRIGGER_ROWS)
    bars = _bar_index(md)
    exits = (StopLoss(percent=0.02, trigger="close"),)
    signals = from_target(np.array([1, 1, 1, 1, 1, 1]))

    structures: dict[str, tuple[int, int, int, str]] = {}
    for engine in ENGINES:
        cfg = BacktestConfig(
            instrument=INSTR,
            engine=engine,
            signal=SignalConfig(on_opposite_signal="reverse"),
            risk=RiskConfig(exit=exits),
            execution_timing=timing,  # type: ignore[arg-type]
            engine_overrides={"starting_balance": START},
        )
        result = ube.run(md, signals, cfg, log_path=None)
        trades = result.trades
        if expected is None:
            assert trades == (), f"{engine}/{timing}: {result.trades}"
            continue
        assert len(trades) == 1, f"{engine}/{timing}: {result.trades}"
        t = trades[0]
        entry_bar = bars[int(t.entry_timestamp)]
        exit_bar = bars[int(t.exit_timestamp)]
        want_entry_bar, want_exit_bar, want_reason, want_fill = expected
        assert entry_bar == want_entry_bar, (engine, timing, entry_bar)
        assert exit_bar == want_exit_bar, (engine, timing, exit_bar)
        assert t.exit_reason == want_reason, (engine, timing, t.exit_reason)
        # Slippage differs per engine by a few basis points; the bar/level must not.
        assert t.exit_price == pytest.approx(want_fill, abs=0.2), (
            engine, timing, t.exit_price, want_fill
        )
        structures[engine] = (t.side, entry_bar, exit_bar, t.exit_reason)

    if expected is None:
        assert structures == {}, structures
    else:
        assert len(set(structures.values())) == 1, structures

    # Paper must book the same decision on the same bar, at the raw execution price
    # (no slippage in the paper event) — including the entry-bar close under next_open.
    paper_fills: dict[str, tuple[tuple[int, int, float, str | None], ...]] = {}
    base = BacktestConfig(
        instrument=INSTR,
        signal=SignalConfig(on_opposite_signal="reverse"),
        risk=RiskConfig(exit=exits),
        execution_timing=timing,  # type: ignore[arg-type]
    )
    for engine in ENGINES:
        pcfg = PaperConfig(base=base, engine=engine, starting_balance=START)
        state = init(pcfg)
        _, events = step(md, signals, state, pcfg)
        paper_fills[engine] = tuple(
            (e.side, bars[int(e.timestamp)], round(float(e.price), 6), e.exit_reason)
            for e in events
            if e.event_type is EventType.FILL
        )
    assert len(set(paper_fills.values())) == 1, paper_fills

    fills = paper_fills["vectorbt"]
    if expected is None:
        assert [f for f in fills if f[3] is not None] == [], fills
    else:
        _, want_exit_bar, want_reason, want_fill = expected
        exits_booked = [f for f in fills if f[3] is not None]
        assert len(exits_booked) == 1, fills
        side, bar, price, reason = exits_booked[0]
        assert side == -1
        assert (bar, reason) == (want_exit_bar, want_reason), fills
        assert price == pytest.approx(want_fill), fills


# ---------------------------------------------------------------------------
# Signal-exit regression: the (already-correct) open/close fill is identical
# across engines, so the risk-timing change above didn't disturb it.
# ---------------------------------------------------------------------------

# No bar breaches the 98 stop, so both round trips are pure signal exits.
_REVERSAL_ROWS = [
    Z,
    Q,
    (100.0, 100.5, 99.5, 99.8),
    (99.8, 100.0, 99.5, 99.7),
    (99.7, 99.9, 99.4, 99.6),
    (99.6, 99.8, 99.3, 99.5),
]
_REVERSAL_TARGETS = [1, 1, -1, -1, -1, 0]


@pytest.mark.parametrize(
    ("timing", "expected"),
    [
        # next_open: entry bar 1 open 100; flip executes bar 3 open 99.8.
        ("next_open", ((1, 1, 3, "signal"),)),
        # same_close: entry bar 0 close (100); flip bar 2 close 99.8; short exit bar 5
        # close 99.5.
        ("same_close", ((1, 0, 2, "signal"), (-1, 2, 5, "signal"))),
    ],
)
def test_signal_exit_timing_is_engine_agnostic(
    timing: str, expected: tuple[tuple[int, int, int, str], ...]
) -> None:
    md = _market_data(_REVERSAL_ROWS)
    bars = _bar_index(md)
    structures: dict[str, tuple[tuple[int, int, int, str], ...]] = {}
    for engine in ENGINES:
        cfg = BacktestConfig(
            instrument=INSTR,
            engine=engine,
            signal=SignalConfig(on_opposite_signal="reverse"),
            risk=RiskConfig(exit=(StopLoss(percent=0.02),)),
            execution_timing=timing,  # type: ignore[arg-type]
            engine_overrides={"starting_balance": START},
        )
        result = ube.run(
            md, from_target(np.array(_REVERSAL_TARGETS)), cfg, log_path=None
        )
        structures[engine] = tuple(
            (
                t.side,
                bars[int(t.entry_timestamp)],
                bars[int(t.exit_timestamp)],
                t.exit_reason,
            )
            for t in result.trades
        )
    assert len(set(structures.values())) == 1, structures
    assert structures["vectorbt"] == expected


# ---------------------------------------------------------------------------
# Gapped risk exit on a *reversal* bar (§8). Under next_open the decision order
# and a resting level both act at the bar open. When the open has already gapped
# through the level, the risk exit wins and is labelled by its level — not
# "signal". Regression: Backtrader preferred the decision exit unconditionally,
# mislabelling a gapped-through take-profit/stop as a signal exit.
# ---------------------------------------------------------------------------

# Post-gap bars sit between the flipped short's stop and target, so only the long round
# trip closes; the short leg is left open (unrealized) and does not add a second trade.
_HOLD = [(104.0, 104.5, 103.5, 104.0)] * 3
_GAP_REVERSAL_ROWS = {
    # Bar 2 opens 105, gapped above the 103 take-profit (its low, 104, never reaches
    # the level); the flip decided on bar 1 executes on this same bar.
    "take_profit": [Z, Q, (105.0, 106.0, 104.0, 105.0), *_HOLD],
    # Bar 2 opens 97, gapped below the 98 stop; the flip executes on this bar.
    "stop_loss": [
        Z,
        Q,
        (97.0, 98.0, 96.0, 97.0),
        (98.0, 98.5, 97.5, 98.0),
        (98.0, 98.4, 97.6, 98.0),
        (98.0, 98.4, 97.6, 98.0),
    ],
}
_GAP_REVERSAL_FILL = {"take_profit": 105.0, "stop_loss": 97.0}


@pytest.mark.parametrize("reason", tuple(_GAP_REVERSAL_ROWS))
def test_gapped_risk_exit_on_reversal_bar_is_labelled_by_level(reason: str) -> None:
    md = _market_data(_GAP_REVERSAL_ROWS[reason])
    bars = _bar_index(md)
    targets = from_target(np.array([1, -1, -1, -1, -1, 0]))
    want_fill = _GAP_REVERSAL_FILL[reason]
    structures: dict[str, tuple[int, int, int, str]] = {}
    for engine in ENGINES:
        cfg = BacktestConfig(
            instrument=INSTR,
            engine=engine,
            signal=SignalConfig(on_opposite_signal="reverse"),
            risk=RiskConfig(exit=_exits()),
            execution_timing="next_open",
            engine_overrides={"starting_balance": START},
        )
        result = ube.run(md, targets, cfg, log_path=None)
        assert len(result.trades) == 1, (engine, reason, result.trades)
        t = result.trades[0]
        assert t.side == 1
        assert bars[int(t.exit_timestamp)] == 2, (engine, reason, t.exit_timestamp)
        assert t.exit_reason == reason, (engine, reason, t.exit_reason)
        assert t.exit_price == pytest.approx(want_fill, abs=0.2), (
            engine, reason, t.exit_price
        )
        structures[engine] = (
            t.side,
            bars[int(t.entry_timestamp)],
            bars[int(t.exit_timestamp)],
            t.exit_reason,
        )
    assert len(set(structures.values())) == 1, structures


@pytest.mark.parametrize("reason", tuple(_GAP_REVERSAL_ROWS))
def test_paper_gapped_reversal_books_entry_then_level_close(reason: str) -> None:
    """Paper books the entry, then the gapped level close, then the flip — causally.

    Regression: the Nautilus paper backend closed the not-yet-filled entry at the open as
    a ``signal`` *before* the entry fill, producing a phantom exit and an oversized flip.
    It must land the entry first, close it at the gap open labelled by the resting level,
    then open the opposite leg on the same bar.
    """
    md = _market_data(_GAP_REVERSAL_ROWS[reason])
    bars = _bar_index(md)
    want_fill = _GAP_REVERSAL_FILL[reason]
    targets = from_target(np.array([1, -1, -1, -1, -1, 0]))
    fills_by_engine: dict[str, tuple[tuple[int, int, float, str | None], ...]] = {}
    for engine in ENGINES:
        base = BacktestConfig(
            instrument=INSTR,
            signal=SignalConfig(on_opposite_signal="reverse"),
            risk=RiskConfig(exit=_exits()),
            execution_timing="next_open",
        )
        cfg = PaperConfig(base=base, engine=engine, starting_balance=START)
        _, events = step(md, targets, init(cfg), cfg)
        fills_by_engine[engine] = tuple(
            (e.side, bars[int(e.timestamp)], round(float(e.price), 6), e.exit_reason)
            for e in events
            if e.event_type is EventType.FILL
        )

    # Every paper engine agrees to the tick.
    assert len(set(fills_by_engine.values())) == 1, fills_by_engine
    fills = fills_by_engine["nautilus"]
    assert len(fills) == 3, fills

    # Entry on bar 1, then the gapped level close on bar 2, then the flip open on bar 2.
    entry = fills[0]
    assert (entry[0], entry[1], entry[3]) == (1, 1, None), fills
    assert entry[2] == pytest.approx(100.0), fills
    exit_fills = [f for f in fills if f[3] is not None]
    assert len(exit_fills) == 1, fills
    side, bar, price, booked = exit_fills[0]
    assert (side, bar, booked) == (-1, 2, reason), fills
    assert price == pytest.approx(want_fill), fills
    # The flip opens on the bar the close booked, at the gapped price, and stays open.
    flips = [f for f in fills if f[0] == -1 and f[3] is None]
    assert len(flips) == 1 and flips[0][1] == 2, fills
    assert flips[0][2] == pytest.approx(want_fill), fills
    # No phantom ``signal``-labelled close from the old fill-lag workaround.
    assert [f for f in fills if f[3] == "signal"] == [], fills


# ---------------------------------------------------------------------------
# Same-bar entry + take-profit fold order. A fresh entry and the take-profit
# that closes it can fill on the same bar. Nautilus's fills report lists them by
# internal index, sometimes the exit before the entry; the fold must order them by
# causal trade sequence so the round trip is one take_profit trade, not a phantom
# opposite position labelled "signal" (the reported "gap TP classified as signal").
# ---------------------------------------------------------------------------

_SAME_BAR_ENTRY_TP_ROWS = [
    (100.0, 100.0, 100.0, 100.0),
    (100.52, 100.78, 99.68, 100.2),
    (100.77, 101.25, 99.39, 99.98),
    (99.99, 100.75, 98.5, 99.12),
    (99.93, 102.69, 99.03, 101.86),
    (102.33, 104.67, 101.85, 103.96),
    (114.36, 115.09, 113.28, 113.52),
    (113.39, 113.56, 112.35, 113.49),
]


def test_same_bar_entry_and_take_profit_fold_as_one_trade() -> None:
    md = _market_data(_SAME_BAR_ENTRY_TP_ROWS)
    bars = _bar_index(md)
    targets = from_target(np.array([-1, -1, 1, 0, 1, 1, 1, -1]))
    exits = (StopLoss(percent=0.02), TakeProfit(percent=0.02))

    structures: dict[str, tuple[tuple[int, int, int, str], ...]] = {}
    for engine in ("vectorbt", "nautilus"):
        cfg = BacktestConfig(
            instrument=INSTR,
            engine=engine,
            signal=SignalConfig(on_opposite_signal="reverse"),
            risk=RiskConfig(exit=exits),
            execution_timing="next_open",
            compute_stats=False,
            engine_overrides={"starting_balance": START},
        )
        result = ube.run(md, targets, cfg, log_path=None)
        structures[engine] = tuple(
            (
                t.side,
                bars[int(t.entry_timestamp)],
                bars[int(t.exit_timestamp)],
                t.exit_reason,
            )
            for t in result.trades
        )

    assert structures["nautilus"] == structures["vectorbt"], structures
    # The bar-5 long opened and took profit on the same bar; it must fold as a
    # take_profit long, not a phantom short labelled "signal".
    assert structures["nautilus"][-1] == (1, 5, 5, "take_profit"), structures
