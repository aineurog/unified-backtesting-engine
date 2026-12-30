"""Integration tests for the vectorbt paper backend (``ube.papertrading`` ``engine="vectorbt"``).

Drives the real :class:`~ube.adapters.vectorbt_adapter.adapter.VectorbtAdapter` through the
paper ``init``/``run`` API over synthetic ``crypto_perp`` bars, and asserts the defining
property of the recomputable backend: folding a long history in *multiple* windows produces
exactly the ledger a single full-window run produces (including same-bar flips and carried
positions), because every window re-derives its start and checkpoint balance from state.
"""

from __future__ import annotations

from math import inf, nextafter
from pathlib import Path

import numpy as np
import pytest

from ube.core.config import BacktestConfig, SignalConfig
from ube.core.data import MarketData
from ube.core.errors import EngineError
from ube.core.execution import ExecutionTiming
from ube.core.ledger import EventLedger, EventType, LedgerEvent, trades
from ube.core.risk import RiskConfig
from ube.core.risk.exits import ATRStop, RiskRewardTP, TakeProfit, TrailingStop
from ube.core.risk.sizing import SizeModel
from ube.core.signals import Signals, from_target
from ube.papertrading import get_paper_engine, get_state_class, init, run
from ube.papertrading.config import PaperConfig
from ube.papertrading.core import _open_position_from_ledger, run_auto, step
from ube.papertrading.vbt.backend import (
    VbtPaperEngine,
    _apply_policy,
    _max_atr_period,
    _zero_at_or_before,
)
from ube.papertrading.vbt.state import VbtPaperState, checkpoint_balance
from ube.testing.synthetic import PRESETS, synthetic_bars

AC = "crypto_perp"


def _config(
    *, execution_timing: ExecutionTiming = "next_open", **kw: object
) -> PaperConfig:
    instr = PRESETS[AC].instrument
    bc = BacktestConfig(
        instrument=instr,
        execution_timing=execution_timing,
        signal=SignalConfig(on_opposite_signal="reverse"),
    )
    return PaperConfig(base=bc, engine="vectorbt", starting_balance=10_000.0, **kw)


def _slice_md(md: MarketData, sl: slice) -> MarketData:
    sliced = MarketData.__new__(MarketData)  # type: ignore[call-arg]
    object.__setattr__(sliced, "open", md.open[sl])
    object.__setattr__(sliced, "high", md.high[sl])
    object.__setattr__(sliced, "low", md.low[sl])
    object.__setattr__(sliced, "close", md.close[sl])
    object.__setattr__(sliced, "volume", md.volume[sl])
    object.__setattr__(sliced, "index", md.index[sl])
    return sliced


def _slice_sig(sig: Signals, sl: slice) -> Signals:
    return Signals(
        long_entry=sig.long_entry[sl],
        long_exit=sig.long_exit[sl],
        short_entry=sig.short_entry[sl],
        short_exit=sig.short_exit[sl],
    )


def _summary(state: VbtPaperState, cfg: PaperConfig) -> list[tuple[int, float, int, int]]:
    instr = cfg.base.instrument
    return [
        (t.side, round(t.net_pnl, 6), t.entry_timestamp, t.exit_timestamp)
        for t in trades(state.ledger, instruments={instr.symbol: instr})
    ]


def _run_windows(
    bounds: list[tuple[int, int]], *, n: int = 24, target: np.ndarray | None = None
) -> tuple[list[tuple[int, float, int, int]], object]:
    if target is None:
        target = np.zeros(n, dtype=int)
        target[4:10] = 1
        target[10:18] = -1
        target[20:24] = 1
    data = synthetic_bars(PRESETS[AC], n_bars=n)
    signals = from_target(target)
    cfg = _config()
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as td:
        db = str(Path(td) / "s.db")
        init(cfg, run_id="x", db_path=db)
        state: VbtPaperState | None = None
        for a, b in bounds:
            state, _ = run(
                "x",
                _slice_md(data, slice(a, b)),
                _slice_sig(signals, slice(a, b)),
                cfg,
                db_path=db,
            )
    assert state is not None
    return _summary(state, cfg), state.open_position


# ---------------------------------------------------------------------------
# registration
# ---------------------------------------------------------------------------


def test_engine_and_state_class_registered() -> None:
    assert get_paper_engine("vectorbt") is VbtPaperEngine
    assert get_state_class("vectorbt") is VbtPaperState


@pytest.mark.parametrize("timing", ["next_open", "next_close"])
def test_pending_decisions_execute_across_single_bar_polls(
    timing: ExecutionTiming,
) -> None:
    data = synthetic_bars(PRESETS[AC], n_bars=6, seed=3)
    signals = from_target(np.array([1, 1, 0, 0, 0, 0]))
    cfg = _config(execution_timing=timing)
    state = init(cfg)
    events: list[LedgerEvent] = []
    timestamps = data.timestamps.as_unit("ns").asi8

    for i in range(data.n_bars):
        state, new_events = step(
            _slice_md(data, slice(0, i + 1)),
            _slice_sig(signals, slice(0, i + 1)),
            state,
            cfg,
        )
        events.extend(new_events)
        if i == 0:
            assert state.pending_decision is not None
            assert state.pending_decision["ts"] == int(timestamps[0])
        elif i == 1:
            assert state.pending_decision is None
        elif i == 2:
            assert state.pending_decision is not None
            assert state.pending_decision["ts"] == int(timestamps[2])
        elif i == 3:
            assert state.pending_decision is None

    fills = [event for event in events if event.event_type is EventType.FILL]
    assert len(fills) == 2
    expected_entry = float(data.open[1] if timing == "next_open" else data.close[1])
    expected_exit = float(data.open[3] if timing == "next_open" else data.close[3])
    assert fills[0].timestamp == int(timestamps[1])
    assert fills[1].timestamp == int(timestamps[3])
    assert fills[0].price == pytest.approx(expected_entry)
    assert fills[1].price == pytest.approx(expected_exit)
    decisions = [
        event
        for event in events
        if event.event_type is EventType.SIGNAL_EVALUATED
    ]
    assert [(event.timestamp, event.action) for event in decisions] == [
        (int(timestamps[0]), "long_entry"),
        (int(timestamps[2]), "long_exit"),
    ]
    assert state.open_position is None


@pytest.mark.parametrize("timing", ["next_open", "next_close"])
def test_run_auto_streams_across_a_carried_position(
    timing: ExecutionTiming,
) -> None:
    data = synthetic_bars(PRESETS[AC], n_bars=6, seed=3)
    targets = (1, 1, 0, 0, 0, 0)
    cfg = _config(execution_timing=timing)
    state = init(cfg)
    events: list[LedgerEvent] = []
    timestamps = data.timestamps.as_unit("ns").asi8

    for i in range(data.n_bars):
        events.extend(
            run_auto(data.head(i + 1), lambda md: targets[md.n_bars - 1], cfg, state)
        )

    fills = [event for event in events if event.event_type is EventType.FILL]
    assert len(fills) == 2
    expected_entry = float(data.open[1] if timing == "next_open" else data.close[1])
    expected_exit = float(data.open[3] if timing == "next_open" else data.close[3])
    assert fills[0].timestamp == int(timestamps[1])
    assert fills[1].timestamp == int(timestamps[3])
    assert fills[0].price == pytest.approx(expected_entry)
    assert fills[1].price == pytest.approx(expected_exit)
    assert state.open_position is None


def test_pending_decision_survives_save_and_load(tmp_path: Path) -> None:
    data = synthetic_bars(PRESETS[AC], n_bars=6, seed=3)
    signals = from_target(np.array([1, 1, 0, 0, 0, 0]))
    state_path = tmp_path / "paper.sqlite"
    cfg = _config(state_path=str(state_path))
    state = init(cfg)

    state, _ = step(
        _slice_md(data, slice(0, 1)), _slice_sig(signals, slice(0, 1)), state, cfg
    )
    assert state.pending_decision is not None

    loaded = type(state).load(str(state_path))
    assert loaded.pending_decision == state.pending_decision

    events: list[LedgerEvent] = []
    for i in range(1, data.n_bars):
        loaded, new_events = step(
            _slice_md(data, slice(0, i + 1)),
            _slice_sig(signals, slice(0, i + 1)),
            loaded,
            cfg,
        )
        events.extend(new_events)

    timestamps = data.timestamps.as_unit("ns").asi8
    fills = [event for event in events if event.event_type is EventType.FILL]
    assert len(fills) == 2
    assert fills[0].timestamp == int(timestamps[1])
    assert fills[1].timestamp == int(timestamps[3])
    assert loaded.open_position is None


# ---------------------------------------------------------------------------
# pure helpers
# ---------------------------------------------------------------------------


def test_apply_policy_opens_and_holds_long() -> None:
    sig = Signals(
        long_entry=np.array([True, True, False, False]),
        long_exit=np.zeros(4, dtype=bool),
        short_entry=np.zeros(4, dtype=bool),
        short_exit=np.zeros(4, dtype=bool),
    )
    out = _apply_policy(sig, allow_short=True, policy="reverse")
    # Same-direction entries pass through: the engine opens on the first and ignores the
    # redundant one while long, but emitting it is what lets a later entry re-arm after a
    # *risk* exit (the encoder cannot see the engine's stop/time exits).
    assert list(out.long_entry) == [True, True, False, False]
    assert not out.long_exit.any()


def test_apply_policy_reverse_emits_close_and_opposite_entry() -> None:
    sig = Signals(
        long_entry=np.array([True, False, False]),
        long_exit=np.zeros(3, dtype=bool),
        short_entry=np.array([False, True, False]),
        short_exit=np.zeros(3, dtype=bool),
    )
    out = _apply_policy(sig, allow_short=True, policy="reverse")
    assert list(out.long_entry) == [True, False, False]
    assert list(out.long_exit) == [False, True, False]
    assert list(out.short_entry) == [False, True, False]


def test_apply_policy_exit_only_does_not_open_opposite() -> None:
    sig = Signals(
        long_entry=np.array([True, False, False]),
        long_exit=np.zeros(3, dtype=bool),
        short_entry=np.array([False, True, False]),
        short_exit=np.zeros(3, dtype=bool),
    )
    out = _apply_policy(sig, allow_short=True, policy="exit_only")
    assert list(out.long_exit) == [False, True, False]
    assert not out.short_entry.any()


def test_apply_policy_respects_allow_short() -> None:
    sig = Signals(
        long_entry=np.zeros(1, dtype=bool),
        long_exit=np.zeros(1, dtype=bool),
        short_entry=np.array([True]),
        short_exit=np.zeros(1, dtype=bool),
    )
    out = _apply_policy(sig, allow_short=False, policy="reverse")
    assert not out.short_entry.any()


def test_zero_at_or_before_drops_bound_bar() -> None:
    sig = Signals(
        long_entry=np.array([True, False, True]),
        long_exit=np.zeros(3, dtype=bool),
        short_entry=np.zeros(3, dtype=bool),
        short_exit=np.zeros(3, dtype=bool),
    )
    ts = np.array([10, 20, 30])
    out = _zero_at_or_before(sig, ts, 20)
    assert list(out.long_entry) == [False, False, True]


def test_max_atr_period() -> None:
    class Risk:
        exit = (ATRStop(14, period=14), TakeProfit(percent=0.05))

    assert _max_atr_period(Risk()) == 14
    assert _max_atr_period(None) == 0

    class NestedRisk:
        exit = (RiskRewardTP(2.0, ATRStop(14, period=21, atr="atr_x")),)

    # A ``RiskRewardTP`` references its nested stop's ATR series.
    assert _max_atr_period(NestedRisk()) == 21


# ---------------------------------------------------------------------------
# full run vs. multi-window resume
# ---------------------------------------------------------------------------


def test_full_run_produces_flip_trades() -> None:
    got, open_pos = _run_windows([(0, 24)])
    assert [t[0] for t in got] == [1, -1]
    # Target turns long on bar 4; the default next_open timing fills on bar 5.
    assert got[0][2] == 1_704_085_200_000_000_000  # entry bar 5
    assert open_pos is not None and open_pos.side == 1  # bar-20 long still open


@pytest.mark.parametrize(
    "bounds",
    [
        # Decision bars sit one before the fill bars: a window ending at N includes the
        # decision at N but not its fill on N+1, so a carried entry fills on N+1 and the
        # next window must start at or before it.
        [(0, 12), (5, 24)],  # window 1 ends on the flip fill bar
        [(0, 11), (5, 19), (10, 24)],  # open carry; resume at the entry fill bar
        [(0, 12), (5, 20), (10, 24)],
        [(0, 6), (5, 14), (10, 24)],
        [(0, 11), (5, 20), (20, 24)],
    ],
)
def test_split_windows_match_full_run(bounds: list[tuple[int, int]]) -> None:
    full, full_open = _run_windows([(0, 24)])
    got, open_pos = _run_windows(bounds)
    assert got == full
    assert open_pos == full_open


def test_resume_requires_entry_bar_in_window() -> None:
    # After window 1 (bars 0..9) the long decided on bar 4 and filled on bar 5 is still
    # open. A window that starts after bar 5 (i.e. omits the entry fill bar) cannot
    # re-open the carried trade.
    data = synthetic_bars(PRESETS[AC], n_bars=24)
    target = np.zeros(24, dtype=int)
    target[4:10] = 1
    target[10:18] = -1
    signals = from_target(target)
    cfg = _config()
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as td:
        db = str(Path(td) / "s.db")
        init(cfg, run_id="x", db_path=db)
        run("x", _slice_md(data, slice(0, 10)), _slice_sig(signals, slice(0, 10)), cfg, db_path=db)
        with pytest.raises(EngineError, match="carried entry"):
            run(
                "x",
                _slice_md(data, slice(6, 24)),
                _slice_sig(signals, slice(6, 24)),
                cfg,
                db_path=db,
            )


def test_resume_carries_entry_when_signal_fn_does_not_reemit_it() -> None:
    # Crash-2 regression: the live GBPUSD engine died on `EngineError: vectorbt window
    # does not re-emit the carried entry signal` because the *stateful* signal function
    # (a wall-clock minute rule) did not reproduce the entry when the window restarted at
    # the entry bar. The persisted ledger is authoritative, so the backend must carry the
    # open trade forward (with a warning) instead of aborting the live worker.
    data = synthetic_bars(PRESETS[AC], n_bars=24)
    # Window 1 (bars 0..11): the wall-clock fn originally emitted a long entry decision
    # at bar 3 (filled on bar 4 by the default next_open timing) and holds it — the
    # reference leg we must resume.
    first = from_target(np.array([0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1]))
    # Window 2: the same "wall-clock minute" re-derives a FLAT signal at bar 3 (the entry
    # is not re-emitted at its own bar), but the next leg — a short at bar 15 — is.
    signal_fn_target = np.zeros(24, dtype=int)
    signal_fn_target[15:20] = -1
    signals = from_target(signal_fn_target)
    cfg = _config()
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as td:
        db = str(Path(td) / "s.db")
        init(cfg, run_id="x", db_path=db)
        run("x", _slice_md(data, slice(0, 12)), _slice_sig(first, slice(0, 12)), cfg, db_path=db)
        # Window 2 restarts at the carried entry fill bar (bar 4); the wall-clock fn
        # re-derives a flat signal there, so the window must be carried from the ledger,
        # not crash.
        with pytest.warns(UserWarning, match="not re-emitted"):
            state, _ = run(
                "x",
                _slice_md(data, slice(4, 24)),
                _slice_sig(signals, slice(4, 24)),
                cfg,
                db_path=db,
            )

    got = _summary(state, cfg)
    # Long entered bar 4, closed by the short decided on bar 15 — both legs survive.
    assert [t[0] for t in got] == [1, -1]
    assert got[0][2] == 1_704_081_600_000_000_000  # entry bar 4
    assert state.open_position is None  # the bar-15 short is closed by bar 20's 0


def test_gapped_resume_does_not_double_book_starting_balance() -> None:
    # Regression: a warm window whose first bar falls strictly after the cursor (a data
    # gap right after the flat last-close bar, e.g. the missing 1m bars observed in real
    # XAUUSD history) used to leak the window-start ``+starting_balance`` cash event into
    # the persisted ledger on every resume — inflating the ledger and the next checkpoint
    # by exactly the checkpoint amount, on top of the single initial deposit.
    data = synthetic_bars(PRESETS[AC], n_bars=24)
    # Window 1: long entered at bar 4, closed (flat) at bar 9.
    first = from_target(np.array([0, 0, 0, 0, 1, 1, 1, 1, 1, 0, 0, 0]))
    cfg = _config()
    import tempfile
    from pathlib import Path

    from ube.core.ledger import EventType

    with tempfile.TemporaryDirectory() as td:
        db = str(Path(td) / "s.db")
        init(cfg, run_id="x", db_path=db)
        run("x", _slice_md(data, slice(0, 12)), _slice_sig(first, slice(0, 12)), cfg, db_path=db)
        # Window 2 SKIPS bars 10-11 (10m missing histogram) and re-enters at bar 12 — the
        # resume window starts at bar 12, strictly after the cursor at bar 11.
        second_full = np.zeros(24, dtype=int)
        second_full[12:18] = 1
        second = from_target(second_full)
        state, _ = run(
            "x",
            _slice_md(data, slice(12, 24)),
            _slice_sig(second, slice(12, 24)),
            cfg,
            db_path=db,
        )

    # The +10000 initial deposit may be booked EXACTLY ONCE. Entry/exit cash legs are
    # legitimate; the bug was a second window-start re-seed (amount == the checkpoint,
    # not the initial 10000) when a warm window's first bar fell strictly after the
    # cursor.
    seeds = [
        e
        for e in state.ledger.events
        if e.event_type is EventType.CASH_MOVEMENT
        and e.amount is not None
        and abs(float(e.amount) - 10_000.0) < 1e-9
    ]
    assert len(seeds) == 1, (
        f"initial deposit booked {len(seeds)} times (double-booking leak): "
        f"{[c.amount for c in seeds]}"
    )


# ---------------------------------------------------------------------------
# ATR exits via aux_data (§5.2)
# ---------------------------------------------------------------------------


def _atr_config(**kw: object) -> PaperConfig:
    instr = PRESETS[AC].instrument
    risk = RiskConfig(exit=(ATRStop(mult=0.05, period=3, atr="atr_1m"),))
    bc = BacktestConfig(
        instrument=instr,
        signal=SignalConfig(on_opposite_signal="reverse"),
        risk=risk,
    )
    return PaperConfig(base=bc, engine="vectorbt", starting_balance=10_000.0, **kw)


def test_atr_exit_without_aux_data_fails_fast() -> None:
    # The adapter refuses an ATR exit whose named series is absent (never derives ATR from
    # the signal bars). The paper path must surface that, not silently drop the exit.
    data = synthetic_bars(PRESETS[AC], n_bars=24)
    signals = from_target(np.array([0, 0, 0, 0, 1] + [0] * 19))
    cfg = _atr_config()
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as td:
        db = str(Path(td) / "s.db")
        init(cfg, run_id="x", db_path=db)
        with pytest.raises(EngineError, match="atr_1m"):
            run("x", data, signals, cfg, db_path=db)


def test_atr_exit_with_aux_data_closes_the_trade() -> None:
    # The same run with `aux_data={"atr_1m": md}` supplied: the named series resolves, the
    # ATR stop becomes a live sl_stop fraction, and the long is closed by `atr_stop`.
    data = synthetic_bars(PRESETS[AC], n_bars=24)
    signals = from_target(np.array([0, 0, 0, 0, 1] + [0] * 19))
    cfg = _atr_config()
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as td:
        db = str(Path(td) / "s.db")
        init(cfg, run_id="x", db_path=db)
        state, _ = run("x", data, signals, cfg, db_path=db, aux_data={"atr_1m": data})

    # aux is persisted for the next window to reuse (the engine also stamps its own
    # ``vbt`` marker key, so assert membership rather than the whole dict).
    assert "atr_1m" in state.aux_data
    assert isinstance(state.aux_data["atr_1m"], MarketData)

    got = _summary(state, cfg)
    assert got, "ATR stop never fired — the named aux series was not consumed"
    assert got[0][0] == 1
    assert state.open_position is None


def test_atr_exit_survives_windowed_resume_with_aux() -> None:
    # Split windows: the aux MarketData spans the full frame on every step, so the adapter
    # re-aligns it to each sliced window by timestamp. Without that re-alignment the
    # length check in `atr_series_for_exit` would fail on the shorter resume window.
    data = synthetic_bars(PRESETS[AC], n_bars=24)
    signals = from_target(np.array([0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1] + [0] * 12))
    cfg = _atr_config()
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as td:
        db = str(Path(td) / "s.db")
        init(cfg, run_id="x", db_path=db)
        run(
            "x",
            _slice_md(data, slice(0, 12)),
            _slice_sig(signals, slice(0, 12)),
            cfg,
            db_path=db,
            aux_data={"atr_1m": data},
        )
        # Window 2 is short but the aux still carries the full 24-bar frame.
        state, _ = run(
            "x",
            _slice_md(data, slice(0, 24)),
            _slice_sig(signals, slice(0, 24)),
            cfg,
            db_path=db,
aux_data={"atr_1m": data},
            )

    assert state.open_position is None


# ---------------------------------------------------------------------------
# float-residue close (live GBPUSD: stuck open trade)
# ---------------------------------------------------------------------------


def test_ulp_residue_close_does_not_resurrect_a_closed_trade() -> None:
    # Live GBPUSD regression. A cover fill settled a 75382.2076-unit short one float-ulp
    # short of exact, leaving a 1.46e-11 residue. The paper layer judged flatness with an
    # *absolute* 1e-12 floor, so the residue was folded as a live long and the trade read
    # as still open. The next warm window then force-reopened that closed long at its old
    # entry bar; that entry's fill was cut by the ``ts <= cursor`` filter while the trade's
    # already-committed exit survived, so an orphan sell was committed against a position
    # the ledger did not have. The orphan credited phantom cash, inflating the next
    # checkpoint ~21x, which oversized every following entry until the ATR stop could no
    # longer settle the position flat -- the run was stuck holding a trade that no fill
    # stream supported.
    instr = PRESETS["forex"].instrument
    iid = instr.symbol
    n = 12
    data = synthetic_bars(PRESETS["forex"], n_bars=n)
    ts = np.asarray(data.timestamps.as_unit("ns").asi8, dtype=np.int64)

    # Bar 2 opens a short, bar 4 closes it, and bar 6 carries the live pattern: the MT5
    # signal function is stateful and emitted ``long_exit + short_entry`` on one bar while
    # the ledger was flat -- exactly the bar the orphan sell was mis-executed against. A
    # `long_exit` while flat must book nothing; only the short entry may be booked.
    z = np.zeros(n, dtype=bool)
    le, lx, se, sx = z.copy(), z.copy(), z.copy(), z.copy()
    lx[6] = True
    se[6] = True
    signals = Signals(long_entry=le, long_exit=lx, short_entry=se, short_exit=sx)

    short = 75_382.2076
    cover = nextafter(short, inf)
    assert cover - short > 1e-12  # the fixture must leave an above-floor residue

    def _fill(at: int, side: int, qty: float, px: float) -> LedgerEvent:
        return LedgerEvent(
            EventType.FILL, int(ts[at]), iid, side=side, quantity=qty, price=px
        )

    prefix = EventLedger(
        [
            LedgerEvent(
                EventType.CASH_MOVEMENT,
                int(ts[0]),
                iid,
                amount=10_000.0,
                currency="USD",
            ),
            _fill(0, 1, 75_275.1306, float(data.close[0])),
            _fill(2, -1, 75_275.1306, float(data.close[2])),
            _fill(2, -1, short, float(data.open[2])),
            _fill(4, 1, cover, float(data.close[4])),
        ]
    )
    bc = BacktestConfig(
        instrument=instr,
        signal=SignalConfig(on_opposite_signal="reverse"),
        risk=RiskConfig(
            sizing=SizeModel(kind="fixed_fraction", value=0.10, leverage=100.0)
        ),
    )
    cfg = PaperConfig(base=bc, engine="vectorbt", starting_balance=10_000.0)
    multiplier = (
        1.0 if instr.contract_multiplier is None else float(instr.contract_multiplier)
    )
    before = checkpoint_balance(prefix, iid, None, 10_000.0, multiplier=multiplier)

    # The persisted state after that window: cursor at the close bar, and the open position
    # folded from the ledger exactly as ``core.step`` persists it.
    state = VbtPaperState(
        instrument_id=iid,
        ledger=prefix,
        last_processed_ns=int(ts[4]),
        last_price=float(data.close[4]),
        open_position=_open_position_from_ledger(prefix, iid),
    )
    assert state.open_position is None, (
        "a 1-ulp residue on the close bar was folded as a live position: "
        f"{state.open_position}"
    )

    state, new_events = step(
        _slice_md(data, slice(4, n)),
        _slice_sig(signals, slice(4, n)),
        state,
        cfg,
    )

    fills = [e for e in new_events if e.event_type is EventType.FILL]
    # Only the genuine short entry (decided on bar 6, filled on bar 7) may be booked:
    # no exit fill without its entry.
    booked = [
        (int(e.timestamp), int(e.side or 0), round(float(e.quantity or 0.0), 5), e.exit_reason)
        for e in fills
    ]
    assert len(fills) == 1, (
        f"orphan fill committed against a position the ledger did not hold: {booked}"
    )
    assert (int(fills[0].timestamp), int(fills[0].side or 0)) == (int(ts[7]), -1)
    assert state.open_position is not None and state.open_position.side == -1

    # The phantom cash is gone: equity moved by the trade's own PnL, not by ~100k.
    after = checkpoint_balance(
        state.ledger, iid, state.open_position, 10_000.0, multiplier=multiplier
    )
    assert after < 2.0 * before, f"checkpoint inflated {before:.2f} -> {after:.2f}"


def test_fresh_start_from_ns_suppresses_pre_anchor_entries() -> None:
    # A live launch fetches bars for indicator warmup (ATR aux); on a fresh session those
    # warmup bars must *not* open trades. Fold the same window with and without the fresh
    # live anchor (``start_from_ns``) and compare the resulting ledgers.
    import tempfile
    from pathlib import Path

    n, anchor_idx = 24, 12
    target = np.zeros(n, dtype=int)
    target[4:11] = 1    # pre-anchor long entry � must be suppressed on a fresh session
    target[14:20] = -1  # post-anchor short entry (flips the phantom long if unfixed)
    target[20:24] = 1   # post-anchor long entry (flips the short back to long)
    data = synthetic_bars(PRESETS[AC], n_bars=n)
    signals = from_target(target)
    cfg = _config()
    anchor_ns = int(np.asarray(data.timestamps.as_unit("ns").asi8, dtype=np.int64)[anchor_idx])

    with tempfile.TemporaryDirectory() as td:
        db = str(Path(td) / "s.db")
        init(cfg, run_id="x", db_path=db)
        state, _ = run("x", data, signals, cfg, db_path=db, start_from_ns=anchor_ns)
        anchored = _summary(state, cfg)
        anchored_pos = state.open_position

    # The pre-anchor long opened nothing: every folded trade (and the carried entry, if
    # any) starts at/after the anchor.
    assert anchored, "expected at least the post-anchor short round trip"
    assert all(entry_ts >= anchor_ns for _, _, entry_ts, _ in anchored), anchored
    if anchored_pos is not None:
        assert anchored_pos.entry_ns >= anchor_ns

    # Control: the legacy fresh replay (no anchor) still books the pre-anchor long pair.
    with tempfile.TemporaryDirectory() as td2:
        db2 = str(Path(td2) / "s.db")
        init(cfg, run_id="x", db_path=db2)
        state2, _ = run("x", data, signals, cfg, db_path=db2)
        legacy = _summary(state2, cfg)
    assert any(entry_ts < anchor_ns for _, _, entry_ts, _ in legacy), legacy


def test_trailing_stop_activation_holds_static_stop() -> None:
    """An activated trailing stop keeps the entry stop until the move arms it."""
    md = MarketData.from_records(
        [
            {"open": 100.0, "high": 100.0, "low": 100.0, "close": 100.0,
             "volume": 1000.0, "timestamp": "2024-01-01T00:00:00Z"},
            {"open": 100.0, "high": 101.0, "low": 99.0, "close": 100.5,
             "volume": 1000.0, "timestamp": "2024-01-01T01:00:00Z"},
            {"open": 100.5, "high": 103.0, "low": 95.5, "close": 100.0,
             "volume": 1000.0, "timestamp": "2024-01-01T02:00:00Z"},
            {"open": 103.0, "high": 106.0, "low": 103.0, "close": 105.0,
             "volume": 1000.0, "timestamp": "2024-01-01T03:00:00Z"},
            {"open": 105.0, "high": 105.0, "low": 99.0, "close": 100.0,
             "volume": 1000.0, "timestamp": "2024-01-01T04:00:00Z"},
            {"open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0,
             "volume": 1000.0, "timestamp": "2024-01-01T05:00:00Z"},
        ]
    )
    signals = from_target(np.array([1, 1, 1, 1, 1, 1]))
    bar_of = {int(t): i for i, t in enumerate(md.timestamps.as_unit("ns").asi8)}
    instr = PRESETS[AC].instrument

    def _run(exit_cfg):
        bc = BacktestConfig(
            instrument=instr,
            signal=SignalConfig(on_opposite_signal="reverse"),
            risk=RiskConfig(exit=(exit_cfg,)),
        )
        cfg = PaperConfig(base=bc, engine="vectorbt", starting_balance=10_000.0)
        state = init(cfg)
        _, events = step(md, signals, state, cfg)
        return [
            e
            for e in events
            if e.event_type is EventType.FILL and e.exit_reason == "trailing_stop"
        ]

    (plain,) = _run(TrailingStop(0.05))
    (activated,) = _run(TrailingStop(0.05, activation=0.05))

    # Plain trails off bar 2's high (103 * 0.95 = 97.85); activation survives bar 2's
    # 95.5 low with the static 95 stop and exits on bar 4 at 106 * 0.95 = 100.7.
    assert (bar_of[int(plain.timestamp)], plain.price) == (2, pytest.approx(97.85))
    assert (bar_of[int(activated.timestamp)], activated.price) == (4, pytest.approx(100.7))


def test_next_open_reversal_collision_is_idempotent_across_windows() -> None:
    # A flip executing on a bar whose range also touches the long's stop: the adapter now
    # books the open fill and synthesises the reversal leg. Replaying the flip across
    # split windows must reproduce the single full-window ledger exactly (stable order
    # ids, no double-booked leg), and the reversal must be present, not dropped.
    rows = [
        (100.0, 100.0, 100.0, 100.0),
        (100.0, 100.5, 99.5, 100.0),   # long entry exec
        (100.0, 100.5, 99.5, 100.0),   # flip decision
        (100.0, 100.5, 97.0, 99.5),    # flip exec: wicks through the 98 stop
        (99.5, 99.5, 99.0, 99.5),
        (99.5, 99.5, 99.0, 99.5),
        (99.5, 99.5, 99.0, 99.5),      # flat decision
        (99.5, 99.5, 99.0, 99.5),      # short exit exec
    ]
    md = MarketData.from_records(
        [
            {"open": o, "high": h, "low": lo, "close": c, "volume": 1000.0,
             "timestamp": f"2024-01-01T{i:02d}:00:00Z"}
            for i, (o, h, lo, c) in enumerate(rows)
        ]
    )
    signals = from_target(np.array([1, 1, -1, -1, -1, -1, 0, 0]))
    cfg = _config()

    def _run_shape(bounds: list[tuple[int, int]]) -> VbtPaperState:
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as td:
            db = str(Path(td) / "s.db")
            init(cfg, run_id="x", db_path=db)
            state: VbtPaperState | None = None
            for a, b in bounds:
                state, _ = run(
                    "x",
                    _slice_md(md, slice(a, b)),
                    _slice_sig(signals, slice(a, b)),
                    cfg,
                    db_path=db,
                )
        assert state is not None
        return state

    full = _run_shape([(0, 8)])
    split = _run_shape([(0, 4), (2, 8)])
    assert _summary(split, cfg) == _summary(full, cfg)
    sides = [
        t.side
        for t in trades(
            full.ledger, instruments={cfg.base.instrument.symbol: cfg.base.instrument}
        )
    ]
    assert sides == [1, -1]  # long and the reversal both booked


def test_window_replay_drops_phantom_reentry_from_an_early_native_stop() -> None:
    """Growing-window polls must book one core leg despite vectorbt's early native stop.

    Reported BTC-USDT bug: the entry fills at open[1]=100 while the entry bar closes at
    110, so vectorbt's frozen entry-anchored stop sits near 98 and fires on bar 2 (ATR
    widens, core level 94, so the core holds). A second long signal fills a fresh vectorbt
    leg on bar 3 while the core still holds the first; the window replay folded that
    phantom leg, doubled the position and corrupted the carried paper state. Each poll
    must book only the core leg and agree with the single full-window run.
    """
    rows = [
        (100.0, 101.0, 99.0, 100.0),
        (100.0, 110.5, 99.5, 110.0),  # entry fill at open=100, close=110
        (110.0, 110.5, 97.0, 110.0),  # vbt frozen stop fires; core level 94 holds
        (110.0, 110.5, 103.0, 110.0),  # phantom second entry fills here
        (110.0, 110.5, 103.0, 110.0),
        (110.0, 110.5, 97.5, 110.0),  # ATR back to 1.0: core level 98 triggers
    ]
    md = MarketData.from_records(
        [
            {"open": o, "high": h, "low": lo, "close": c, "volume": 1000.0,
             "timestamp": f"2024-01-01T{i:02d}:00:00Z"}
            for i, (o, h, lo, c) in enumerate(rows)
        ]
    )
    # The aux MarketData's true range supplies the shifted ATR series: at the main bars
    # the aligned ATR is [1.1, 1.1, 3.0, 3.0, 3.0, 1.0], so the entry-bar fraction is
    # 2*1.1/110 = 0.02 (native stop 98) and the core level moves 97.8 -> 94 -> 98.
    true_range = [1.1, 3.0, 3.0, 3.0, 1.0, 1.0]
    aux_md = MarketData.from_records(
        [
            {"open": 100.0, "high": 100.0 + tr / 2, "low": 100.0 - tr / 2,
             "close": 100.0, "volume": 1000.0,
             "timestamp": f"2024-01-01T{i:02d}:00:00Z"}
            for i, tr in enumerate(true_range)
        ]
    )
    n = len(rows)
    long_entry = np.zeros(n, dtype=bool)
    long_entry[0] = True
    long_entry[2] = True
    signals = Signals(
        long_entry=long_entry,
        long_exit=np.zeros(n, dtype=bool),
        short_entry=np.zeros(n, dtype=bool),
        short_exit=np.zeros(n, dtype=bool),
    )
    instr = PRESETS[AC].instrument
    cfg = PaperConfig(
        base=BacktestConfig(
            instrument=instr,
            execution_timing="next_open",
            signal=SignalConfig(on_opposite_signal="reverse"),
            risk=RiskConfig(exit=(ATRStop(atr="atr_1h", mult=2.0, period=1),)),
            engine_overrides={"starting_balance": 100_000.0},
        ),
        engine="vectorbt",
        starting_balance=100_000.0,
    )
    stamps = md.timestamps.as_unit("ns").asi8

    def _fills(state: VbtPaperState) -> list[tuple[int, int, float, float, str | None]]:
        return [
            (int(e.timestamp), int(e.side or 0), float(e.quantity or 0.0),
             float(e.price or 0.0), e.exit_reason)
            for e in state.ledger.events
            if e.event_type is EventType.FILL
        ]

    import tempfile

    with tempfile.TemporaryDirectory() as td:
        db = str(Path(td) / "s.db")
        init(cfg, run_id="x", db_path=db)
        state: VbtPaperState | None = None
        for b in (3, 4, 5, 6):
            state, _ = run(
                "x",
                _slice_md(md, slice(0, b)),
                _slice_sig(signals, slice(0, b)),
                cfg,
                db_path=db,
                aux_data={"atr_1h": aux_md},
            )
            assert state is not None
            # The derived open position always agrees with the fill stream.
            assert state.open_position == _open_position_from_ledger(
                state.ledger, instr.symbol
            )
            pcs = [
                e for e in state.ledger.events
                if e.event_type is EventType.POSITION_CHANGE
            ]
            net_fill = sum(
                float(e.side) * float(e.quantity)
                for e in state.ledger.events
                if e.event_type is EventType.FILL
            )
            if pcs:
                assert float(pcs[-1].position_after) == pytest.approx(net_fill)
            fills = _fills(state)
            if b < n:
                # Still the single carried long: the phantom entry at bar 3 is dropped.
                assert len(fills) == 1, fills
                assert state.open_position is not None
                assert state.open_position.side == 1
                assert state.open_position.entry_ns == int(stamps[1])
            else:
                assert [
                    (ts, side, reason) for ts, side, _, _, reason in fills
                ] == [
                    (int(stamps[1]), 1, None),
                    (int(stamps[5]), -1, "atr_stop"),
                ]
                assert fills[0][3] == pytest.approx(100.0)
                assert fills[1][3] == pytest.approx(98.0)
                assert state.open_position is None
        windowed_fills = _fills(state)
        windowed_summary = _summary(state, cfg)

    with tempfile.TemporaryDirectory() as td:
        db = str(Path(td) / "s.db")
        init(cfg, run_id="x", db_path=db)
        full_state, _ = run(
            "x", md, signals, cfg, db_path=db, aux_data={"atr_1h": aux_md}
        )
    assert _fills(full_state) == windowed_fills
    assert _summary(full_state, cfg) == windowed_summary
    assert full_state.open_position is None
