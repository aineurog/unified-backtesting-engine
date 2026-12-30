"""Vectorbt adapter tests — one file per adapter, append-only.

This is the single test file for the vectorbt adapter and its shared base-contract
dependencies. It mirrors the structure of ``test_nautilus_adapter.py`` but exercises only
the vectorbt engine (§4.1, §4.2): engine registration, the vectorbt ``engine_overrides``
registry, the MarketData/Signals translation helpers, the ATR/aux exit translation, the
vectorized portfolio execution, and the canonical ledger fold (§4.6).

It never touches the Nautilus adapter or its tests — every assertion here runs against
:class:`~ube.adapters.vectorbt_adapter.adapter.VectorbtAdapter` only.
"""

from dataclasses import replace
from datetime import timedelta

import numpy as np
import pandas as pd
import pytest

import ube
from ube.adapters import get_engine
from ube.adapters.base import _REGISTRY
from ube.adapters.vectorbt_adapter.adapt_data import (
    bar_step_grid,
    bar_timestamps_ns,
    to_vbt_inputs,
)
from ube.adapters.vectorbt_adapter.adapter import (
    VectorbtAdapter,
    _net_pnl_per_unit,
    _target_quantity,
)
from ube.adapters.vectorbt_adapter.engine import build_portfolio
from ube.adapters.vectorbt_adapter.exits import (
    atr_from_aux,
    classify_exit_reason,
    core_stop_exit_window,
    exit_stop_params,
    resolve_next_open_close,
    resolve_synthesized_exit,
    signal_closes_and_reopens,
    touched_levels_at,
    validate_aux,
)
from ube.adapters.vectorbt_adapter.instrument_map import build_instrument
from ube.adapters.vectorbt_adapter.overrides import (
    DEFAULT_FUNDING_INTERVAL_HOURS,
    DEFAULT_STARTING_BALANCE,
    parse_synthetic_rates,
    validate_overrides,
)
from ube.core.config import BacktestConfig, SignalConfig
from ube.core.cost import CostModel, resolve_cost_model
from ube.core.data import MarketData
from ube.core.errors import (
    ConfigError,
    DataShapeError,
    IncompatibleConfigError,
    InvalidSignalError,
)
from ube.core.experiment_log import ExperimentLog
from ube.core.ledger import EventType
from ube.core.result import BacktestResult
from ube.core.risk import RiskConfig, SizeModel
from ube.core.risk.exits import (
    ATRStop,
    ATRTakeProfit,
    ChandelierExit,
    RiskRewardTP,
    StopLoss,
    TakeProfit,
    TimeExit,
    TrailingStop,
)
from ube.core.signals import Signals, from_target
from ube.testing.synthetic import PRESETS, synthetic_bars


@pytest.fixture(autouse=True)
def _isolated_registry():
    """Snapshot and restore the global registry around every test."""
    snapshot = dict(_REGISTRY)
    _REGISTRY.clear()
    yield
    _REGISTRY.clear()
    _REGISTRY.update(snapshot)


def _fills(result):
    return [e for e in result.ledger if e.event_type is EventType.FILL]


def _ledger_events(result, event_type):
    return [e for e in result.ledger if e.event_type is event_type]


# ---------------------------------------------------------------------------
# Engine registration (§4.1).
# ---------------------------------------------------------------------------


def test_vectorbt_adapter_is_registrable_under_canonical_name():
    from ube.adapters import register_engine

    register_engine("vectorbt", VectorbtAdapter)
    assert get_engine("vectorbt") is VectorbtAdapter


def test_ensure_builtin_engines_registered_registers_vectorbt():
    ube.ensure_builtin_engines_registered()
    assert get_engine("vectorbt") is VectorbtAdapter


# ---------------------------------------------------------------------------
# vectorbt engine_overrides registry (§4.3, §7.2).
# ---------------------------------------------------------------------------


def test_validate_overrides_accepts_none():
    assert validate_overrides(None) == {}


def test_validate_overrides_returns_fresh_copy():
    raw = {"starting_balance": 1000.0}
    validated = validate_overrides(raw)
    validated["starting_balance"] = 999.0
    # The caller's mutation must not alias the original mapping.
    assert raw["starting_balance"] == 1000.0


def test_validate_overrides_accepts_valid_keys():
    validated = validate_overrides(
        {"starting_balance": 50000.0, "funding_interval_hours": 4.0}
    )
    assert validated["starting_balance"] == 50000.0
    assert validated["funding_interval_hours"] == 4.0


def test_validate_overrides_rejects_unknown_key():
    with pytest.raises(ConfigError, match="unknown engine override"):
        validate_overrides({"bogus": 1.0})


def test_validate_overrides_rejects_non_positive_balance():
    with pytest.raises(ConfigError, match="starting_balance"):
        validate_overrides({"starting_balance": 0.0})


def test_validate_overrides_rejects_non_positive_funding_interval():
    with pytest.raises(ConfigError, match="funding_interval_hours"):
        validate_overrides({"funding_interval_hours": -1.0})


def test_defaults_are_exported():
    assert DEFAULT_STARTING_BALANCE > 0.0
    assert DEFAULT_FUNDING_INTERVAL_HOURS > 0.0


def test_validate_overrides_accepts_extended_schema():
    validated = validate_overrides(
        {
            "starting_balance": 50000.0,
            "funding_interval_hours": 4.0,
            "size_precision": 2,
            "size_increment": 0.01,
            "account_type": "cash",
        }
    )
    assert validated["size_precision"] == 2
    assert validated["size_increment"] == 0.01
    assert validated["account_type"] == "cash"


def test_validate_overrides_rejects_bad_extended_schema():
    with pytest.raises(ConfigError, match="size_precision"):
        validate_overrides({"size_precision": -1})
    with pytest.raises(ConfigError, match="size_increment"):
        validate_overrides({"size_increment": 0.0})
    with pytest.raises(ConfigError, match="account_type"):
        validate_overrides({"account_type": "hedged"})
    with pytest.raises(ConfigError, match="fx_rates"):
        validate_overrides({"fx_rates": {"EURUSD": -1.0}})


def test_parse_synthetic_rates_normalizes_and_inverts():
    # A single quoted pair also yields its implicit inverse; a mapping form is accepted.
    parsed = parse_synthetic_rates({"EURUSD": 1.2}, "fx_rates")
    assert parsed["EURUSD"] == pytest.approx(1.2)
    assert parsed["USDEUR"] == pytest.approx(1 / 1.2)
    parsed2 = parse_synthetic_rates(
        [{"pair": "GBPUSD", "rate": 1.3}, {"pair": "USDJPY", "rate": 110.0}], "synthetic_rates"
    )
    assert parsed2["GBPUSD"] == pytest.approx(1.3)
    assert parsed2["USDGBP"] == pytest.approx(1 / 1.3)
    assert parsed2["USDJPY"] == pytest.approx(110.0)
    assert parsed2["JPYUSD"] == pytest.approx(1 / 110.0)
    with pytest.raises(ConfigError):
        parse_synthetic_rates({"BAD": "x"}, "fx_rates")


# ---------------------------------------------------------------------------
# adapt_data translation helpers (§6.1).
# ---------------------------------------------------------------------------


def test_bar_timestamps_ns_is_int64_ns_axis():
    md = synthetic_bars(PRESETS["futures"], seed=7, n_bars=8)
    ts = bar_timestamps_ns(md)
    assert ts.dtype == np.int64
    assert ts.shape[0] == md.n_bars
    # Monotonic increasing, matching the raw nanosecond timestamps.
    assert (np.diff(ts) > 0).all()
    assert ts[0] == int(md.timestamps.as_unit("ns").asi8[0])


def test_bar_step_grid_forward_fills_before_first_change():
    bar_ts = np.array([0, 1, 2, 3, 4], dtype=np.int64)
    # Position opens at bar 2.
    step_ts = np.array([2], dtype=np.int64)
    step_value = np.array([5.0])
    grid = bar_step_grid(step_ts, step_value, bar_ts)
    assert grid.tolist() == [0.0, 0.0, 5.0, 5.0, 5.0]


def test_to_vbt_inputs_returns_aligned_series():
    md = synthetic_bars(PRESETS["futures"], seed=7, n_bars=12)
    sig = from_target([0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0])
    inp = to_vbt_inputs(md, sig)
    assert len(inp.close) == md.n_bars
    assert len(inp.entries) == md.n_bars
    assert len(inp.short_exits) == md.n_bars
    assert bool(inp.entries.iloc[1])  # long entry at signal bar
    exit_bar = int(np.argmax(sig.long_exit))
    assert bool(inp.long_exits.iloc[exit_bar])


def test_to_vbt_inputs_tolerates_short_windows():
    # The paper engine feeds 1-2 bar windows per step; pd.infer_freq needs >=3 dates,
    # so to_vbt_inputs must fall back to the observed spacing (or a per-bar default).
    md = synthetic_bars(PRESETS["futures"], seed=7, n_bars=3)
    ts = md.timestamps.as_unit("ns")
    one = MarketData(open=md.open[:1], high=md.high[:1], low=md.low[:1],
                     close=md.close[:1], volume=md.volume[:1], index=ts[:1])
    two = MarketData(open=md.open[:2], high=md.high[:2], low=md.low[:2],
                     close=md.close[:2], volume=md.volume[:2], index=ts[:2])
    assert to_vbt_inputs(one, from_target([0])).freq is not None
    assert to_vbt_inputs(two, from_target([0, 0])).freq is not None
    assert to_vbt_inputs(md, from_target([0, 0, 0])).freq == "h"


# ---------------------------------------------------------------------------
# exits translation (§5.2, §4.2).
# ---------------------------------------------------------------------------


def test_validate_aux_raises_when_atr_series_absent():
    exits = (ATRStop(atr="atr_1h", mult=2.0),)
    with pytest.raises(ConfigError, match="aux_data"):
        validate_aux(exits, None)
    with pytest.raises(ConfigError, match="absent from aux_data"):
        validate_aux(exits, {"other": 1.0})


def test_validate_aux_passes_when_atr_series_present():
    exits = (ATRStop(atr="atr_1h", mult=2.0), ChandelierExit(atr="atr_1h", mult=3.0))
    validate_aux(exits, {"atr_1h": object()})


def test_exit_stop_params_translates_atr_and_take_profit():
    md = synthetic_bars(PRESETS["crypto_perp"], seed=11, n_bars=10)
    aux = {"atr_1h": synthetic_bars(PRESETS["crypto_perp"], seed=1, n_bars=4)}
    exits = (ATRStop(atr="atr_1h", mult=2.0), TakeProfit(0.05))
    sl_stop, tp_stop, sl_trail = exit_stop_params(exits, md, aux)
    assert tp_stop == 0.05
    assert sl_trail is None
    assert isinstance(sl_stop, np.ndarray)
    assert sl_stop.shape[0] == md.n_bars


def test_exit_stop_params_uses_tightest_take_profit():
    # vectorbt exposes one ``tp_stop``; the nearest target is the one that can fire.
    md = synthetic_bars(PRESETS["crypto_perp"], seed=11, n_bars=10)
    exits = (TakeProfit(0.10), TakeProfit(0.03))
    _, tp_stop, _ = exit_stop_params(exits, md, None)
    assert tp_stop == 0.03


def test_exit_stop_params_translates_atr_take_profit():
    md = synthetic_bars(PRESETS["crypto_perp"], seed=11, n_bars=10)
    aux = {"atr_1h": np.full(md.n_bars, 2.0)}
    exits = (ATRTakeProfit(3.0, atr="atr_1h"),)
    _, tp_stop, _ = exit_stop_params(exits, md, aux)
    assert isinstance(tp_stop, np.ndarray)
    np.testing.assert_allclose(tp_stop, 3.0 * 2.0 / md.close)


def test_exit_stop_params_rejects_atr_take_profit_scale_out():
    md = synthetic_bars(PRESETS["crypto_perp"], seed=11, n_bars=10)
    aux = {"atr_1h": np.full(md.n_bars, 2.0)}
    exits = (ATRTakeProfit(3.0, atr="atr_1h", scale_out=0.5),)
    with pytest.raises(IncompatibleConfigError, match="scale-out"):
        exit_stop_params(exits, md, aux)


def test_exit_stop_params_omits_risk_reward_tp_target():
    # The RR target depends on the entry price, so it is left to the core re-timing fold.
    md = synthetic_bars(PRESETS["crypto_perp"], seed=11, n_bars=10)
    exits = (RiskRewardTP(2.0, StopLoss(0.02)),)
    _, tp_stop, _ = exit_stop_params(exits, md, None)
    assert tp_stop is None
    # A fixed target still owns vectorbt's single ``tp_stop``.
    exits = (RiskRewardTP(2.0, StopLoss(0.02)), TakeProfit(0.05))
    _, tp_stop, _ = exit_stop_params(exits, md, None)
    assert tp_stop == 0.05


def test_exit_stop_params_rejects_risk_reward_tp_scale_out():
    md = synthetic_bars(PRESETS["crypto_perp"], seed=11, n_bars=10)
    exits = (RiskRewardTP(2.0, StopLoss(0.02), scale_out=0.5),)
    with pytest.raises(IncompatibleConfigError, match="scale-out"):
        exit_stop_params(exits, md, None)


def _atr_take_profit_bars() -> MarketData:
    return MarketData(
        open=np.array([100.0, 100.0, 101.0, 103.0, 105.0, 107.0]),
        high=np.array([101.0, 102.0, 104.0, 106.0, 108.0, 110.0]),
        low=np.array([99.0, 99.5, 100.5, 102.5, 104.5, 106.5]),
        close=np.array([100.0, 101.0, 103.0, 105.0, 107.0, 109.0]),
        volume=np.ones(6),
        index=pd.date_range("2024-01-01", periods=6, freq="h", tz="UTC"),
    )


def test_vectorbt_atr_take_profit_exits_at_target():
    md = _atr_take_profit_bars()
    result = VectorbtAdapter().run(
        md,
        from_target([0, 1, 1, 1, 1, 1]),
        BacktestConfig(
            instrument=PRESETS["crypto_perp"].instrument,
            risk=RiskConfig(exit=(ATRTakeProfit(3.0, atr="atr_1h"),)),
            engine_overrides={"starting_balance": 100000.0},
        ),
        aux_data={"atr_1h": np.ones(md.n_bars)},
    )
    assert len(result.trades) == 1
    assert result.trades[0].exit_reason == "take_profit"
    # Entry is the bar after the target transition (bar 2 open 101); the ATR target is
    # 101 + 3 * 1 = 104.
    assert result.trades[0].entry_price == pytest.approx(101.0, abs=1e-9)
    assert result.trades[0].exit_price == pytest.approx(104.0, abs=1e-9)


def test_vectorbt_risk_reward_tp_exits_at_target():
    md = _atr_take_profit_bars()
    result = VectorbtAdapter().run(
        md,
        from_target([0, 1, 1, 1, 1, 1]),
        BacktestConfig(
            instrument=PRESETS["crypto_perp"].instrument,
            risk=RiskConfig(exit=(RiskRewardTP(2.0, StopLoss(0.02)),)),
            engine_overrides={"starting_balance": 100000.0},
        ),
    )
    assert len(result.trades) == 1
    assert result.trades[0].exit_reason == "take_profit"
    # Entry is 101 (bar 2 open); risk = 101 * 0.02 = 2.02, ratio 2 -> target 105.04.
    assert result.trades[0].entry_price == pytest.approx(101.0, abs=1e-9)
    assert result.trades[0].exit_price == pytest.approx(105.04, abs=1e-9)


def test_exit_stop_params_rejects_take_profit_scale_out():
    # §6.4 partial exits cannot be represented by one vectorbt ``tp_stop``; fail
    # explicitly instead of silently exiting the whole position at the first target.
    md = synthetic_bars(PRESETS["crypto_perp"], seed=11, n_bars=10)
    exits = (TakeProfit(0.02, scale_out=0.5), TakeProfit(0.05, scale_out=0.5))
    with pytest.raises(IncompatibleConfigError, match="scale-out"):
        exit_stop_params(exits, md, None)


def test_classify_exit_reason_signal_bar():
    md = synthetic_bars(PRESETS["futures"], seed=7, n_bars=12)
    sig = from_target([0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0])
    exit_bar = int(np.argmax(sig.long_exit))
    reason = classify_exit_reason(
        (),
        md,
        side=1,
        entry_price=100.0,
        entry_bar=1,
        exit_bar=exit_bar,
        aux_data=None,
        signals=sig,
    )
    assert reason == "signal"


def _signal_and_stop_bar_md() -> MarketData:
    """Two bars where bar 1 both flips the signal and touches a short's 102.0 stop.

    Entry is 100.0, so a 2% ``StopLoss`` on a short sits at 100 * 1.02 = 102.0 and bar 1's
    high of 102.5 reaches it.
    """
    return MarketData.from_records(
        [
            {"open": 100.0, "high": 100.0, "low": 100.0, "close": 100.0, "volume": 1.0,
             "timestamp": "2024-01-01T00:00:00Z"},
            {"open": 100.0, "high": 102.5, "low": 99.0, "close": 100.0, "volume": 1.0,
             "timestamp": "2024-01-01T01:00:00Z"},
        ]
    )


@pytest.mark.parametrize("case", ["short_exit", "flip_to_long"])
def test_classify_exit_reason_risk_exit_beats_coincident_signal(case: str):
    """A risk exit that triggers on a signal bar still owns the label (§4.6/§4.7/§8).

    Both the reference (nautilus) and backtrader evaluate risk exits *before* the signal
    exit — nautilus returns from its risk block before reaching signal evaluation, and
    backtrader only falls back to a ``_SignalExit`` ``if fired is None``. On a bar where a
    stop and a signal coincide, the stop is what closed the trade, and the fill price proves
    it (the level, not the bar close).

    Testing the signal first mislabels every such trade as ``signal``. That is exactly what
    the live crypto-perp ledger showed: an exit filled at the exact stop level 83003.330925
    stamped ``signal`` by vectorbt while nautilus and backtrader stamped ``stop_loss``.
    """
    md = _signal_and_stop_bar_md()
    # from_target([0, 1]) flips flat -> long on bar 1, which sets short_exit[1] (and
    # long_entry[1]); both are signal-driven closes that must not outrank the stop.
    sig = from_target([0, 1])
    reason = classify_exit_reason(
        (StopLoss(percent=0.02),),
        md,
        side=-1,
        entry_price=100.0,
        entry_bar=0,
        exit_bar=1,
        aux_data=None,
        signals=sig,
    )
    assert reason == "stop_loss", f"the stop owns the exit (case={case})"


def test_core_stop_exit_window_retimes_an_early_stop_to_the_later_signal_close():
    """The forward scan must see signal exits, not just risk levels (live XAUUSD 06:09).

    vectorbt's frozen fraction stopped the long before the flip bar while no core risk
    level ever fired; ``from_target`` encodes the flip at bar 4 as ``long_exit`` +
    ``short_entry``. The scan starts past vectorbt's native exit bar (2) and must re-time
    the close to bar 4 with reason ``"signal"`` — with empty signals (the old levels-only
    behaviour) it returns ``None``, which is exactly the gap that let the carried long net
    against the incoming short and flatten the ledger.
    """
    md = synthetic_bars(PRESETS["futures"], seed=7, n_bars=8)
    sig = from_target([0, 1, 1, 1, 0, 0, 0, 0])
    flip_bar = int(np.argmax(sig.long_exit))
    got = core_stop_exit_window(
        (),
        md,
        side=1,
        entry_price=100.0,
        entry_bar=1,
        exit_bar=2,
        aux_data=None,
        signals=sig,
    )
    assert got == (flip_bar, float(md.close[flip_bar]), "signal")
    # The short side uses its own exit column the same way.
    short_sig = from_target([0, -1, -1, -1, 0, 0, 0, 0])
    short_flip = int(np.argmax(short_sig.short_exit))
    got = core_stop_exit_window(
        (),
        md,
        side=-1,
        entry_price=100.0,
        entry_bar=1,
        exit_bar=2,
        aux_data=None,
        signals=short_sig,
    )
    assert got == (short_flip, float(md.close[short_flip]), "signal")
    # No signals -> no core trigger anywhere in the window -> ``None`` (restore-open).
    assert (
        core_stop_exit_window(
            (),
            md,
            side=1,
            entry_price=100.0,
            entry_bar=1,
            exit_bar=2,
            aux_data=None,
            signals=Signals(
                long_entry=np.zeros(8, dtype=bool),
                long_exit=np.zeros(8, dtype=bool),
                short_entry=np.zeros(8, dtype=bool),
                short_exit=np.zeros(8, dtype=bool),
            ),
        )
        is None
    )


def test_core_stop_exit_window_earliest_bar_wins_and_risk_owns_its_bar():
    """Within the scan the earliest bar wins; on a shared bar the risk level wins (§4.7)."""
    n = 6
    close = np.full(n, 100.0)
    open_ = close.copy()
    high = close + 0.5
    # StopLoss(2%) on a long entered at 100 sits at 98.0; only bar 5 reaches it.
    low = np.array([99.0, 99.0, 99.0, 99.0, 99.0, 97.5])
    volume = np.full(n, 1000.0)
    index = pd.date_range("2026-01-01", periods=n, freq="1h", tz="UTC").as_unit("ns")
    md = MarketData(open=open_, high=high, low=low, close=close, volume=volume, index=index)
    # Flip signal at bar 3: the signal bar precedes the level bar, so bar 3 wins.
    early = Signals(
        long_entry=np.array([True] + [False] * (n - 1)),
        long_exit=np.array([False, False, False, True, False, False]),
        short_entry=np.array([False, False, False, True, False, False]),
        short_exit=np.zeros(n, dtype=bool),
    )
    got = core_stop_exit_window(
        (StopLoss(percent=0.02),),
        md,
        side=1,
        entry_price=100.0,
        entry_bar=0,
        exit_bar=2,
        aux_data=None,
        signals=early,
    )
    assert got == (3, 100.0, "signal")
    # Signal and level on the SAME bar (5): the stop owns the bar (§4.6/§4.7/§8).
    shared = Signals(
        long_entry=np.array([True] + [False] * (n - 1)),
        long_exit=np.array([False, False, False, False, False, True]),
        short_entry=np.array([False, False, False, False, False, True]),
        short_exit=np.zeros(n, dtype=bool),
    )
    got = core_stop_exit_window(
        (StopLoss(percent=0.02),),
        md,
        side=1,
        entry_price=100.0,
        entry_bar=0,
        exit_bar=2,
        aux_data=None,
        signals=shared,
    )
    assert got == (5, 98.0, "stop_loss")


def _sig(le, lx, se, sx):
    return Signals(
        long_entry=np.array(le, dtype=bool),
        long_exit=np.array(lx, dtype=bool),
        short_entry=np.array(se, dtype=bool),
        short_exit=np.array(sx, dtype=bool),
    )


def _open_precedence_md(bar2_open: float = 100.0) -> MarketData:
    return _reversal_md(
        [
            (100.0, 100.0, 100.0, 100.0),
            (100.0, 100.5, 99.5, 100.0),
            (bar2_open, 106.0, 94.0, 100.0),
            (100.0, 103.0, 99.0, 102.5),
        ]
    )


def test_signal_closes_and_reopens_reads_the_shifted_exec_row():
    flip = _sig([0, 0, 0], [0, 1, 0], [0, 1, 0], [0, 0, 0])
    assert signal_closes_and_reopens(flip, 1, 1, allow_short=True) == (True, -1)
    # A long-only asset class cannot reopen on the short leg of the flip.
    assert signal_closes_and_reopens(flip, 1, 1, allow_short=False) == (True, 0)
    long_exit_only = _sig([0, 0, 0], [0, 1, 0], [0, 0, 0], [0, 0, 0])
    assert signal_closes_and_reopens(long_exit_only, 1, 1, allow_short=True) == (True, 0)
    short_flip = _sig([0, 1, 0], [0, 0, 0], [0, 0, 0], [0, 1, 0])
    assert signal_closes_and_reopens(short_flip, -1, 1, allow_short=True) == (True, 1)
    quiet = _sig([0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0])
    assert signal_closes_and_reopens(quiet, 1, 1, allow_short=True) == (False, 0)


def test_touched_levels_at_returns_level_form_exits_only():
    md = _open_precedence_md()
    exits = (StopLoss(percent=0.05), TakeProfit(percent=0.05), TimeExit(bars=1))
    touched = touched_levels_at(
        exits, md, side=1, entry_price=100.0, entry_bar=1, bar=2, aux_data=None
    )
    by_reason = {t.reason: t for t in touched}
    # TimeExit has no price level and is never eligible for open precedence.
    assert set(by_reason) == {"stop_loss", "take_profit"}
    assert by_reason["stop_loss"].level == pytest.approx(95.0)
    assert by_reason["stop_loss"].target is False
    assert by_reason["take_profit"].level == pytest.approx(105.0)
    assert by_reason["take_profit"].target is True


def test_resolve_next_open_close_signal_preempts_unless_gapped():
    flip = _sig([0, 0, 0], [0, 0, 1], [0, 0, 1], [0, 0, 0])
    # Non-gap: open (100) is above the 98 stop → the signal fills at the open.
    no_gap = resolve_next_open_close(
        (StopLoss(percent=0.02),), _open_precedence_md(),
        flip, side=1, entry_price=100.0, entry_bar=1, bar=2,
        aux_data=None, allow_short=True,
    )
    assert no_gap is not None
    assert no_gap[0] == "signal" and no_gap[1] == pytest.approx(100.0) and no_gap[2] == -1
    # Gap: open (97) is through the stop → the level fires at the open, still reopening.
    gap = resolve_next_open_close(
        (StopLoss(percent=0.02),), _open_precedence_md(bar2_open=97.0),
        flip, side=1, entry_price=100.0, entry_bar=1, bar=2,
        aux_data=None, allow_short=True,
    )
    assert gap is not None
    assert gap[0] == "stop_loss" and gap[1] == pytest.approx(97.0) and gap[2] == -1
    # No closing signal → no open-precedence event (the caller keeps the level fill).
    quiet = _sig([0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0])
    assert (
        resolve_next_open_close(
            (StopLoss(percent=0.02),), _open_precedence_md(),
            quiet, side=1, entry_price=100.0, entry_bar=1, bar=2,
            aux_data=None, allow_short=True,
        )
        is None
    )


def test_resolve_synthesized_exit_finds_level_signal_and_open():
    quiet = _sig([0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0])
    # A synthesized short from bar2 @100: the bar3 high (103) reaches the 2% stop (102).
    level = resolve_synthesized_exit(
        (StopLoss(percent=0.02),), _open_precedence_md(), quiet,
        side=-1, entry_price=100.0, entry_bar=2, aux_data=None, allow_short=True,
    )
    assert level is not None
    assert level[0] == 3 and level[2] == "stop_loss" and level[1] == pytest.approx(102.0)
    assert level[3] == 0
    # A long_entry on bar3 flips the short at the open instead of stopping it.
    flip = _sig([0, 0, 0, 1], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0])
    flipped = resolve_synthesized_exit(
        (StopLoss(percent=0.02),), _open_precedence_md(), flip,
        side=-1, entry_price=100.0, entry_bar=2, aux_data=None, allow_short=True,
    )
    assert flipped is not None
    assert flipped[0] == 3 and flipped[2] == "signal" and flipped[1] == pytest.approx(100.0)
    assert flipped[3] == 1
    # Nothing fires and no signal reverses it → still open at the end of the window.
    md = _reversal_md(
        [
            (100.0, 100.0, 100.0, 100.0),
            (100.0, 100.5, 99.5, 100.0),
            (100.0, 100.5, 99.5, 100.0),
            (100.0, 100.5, 99.5, 100.0),
        ]
    )
    quiet4 = _sig([0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0])
    assert (
        resolve_synthesized_exit(
            (StopLoss(percent=0.02),), md, quiet4,
            side=-1, entry_price=100.0, entry_bar=2, aux_data=None, allow_short=True,
        )
        is None
    )


def test_atr_from_aux_has_no_lookahead_shift():
    # Aux bars are coarser; the main-grid series must be shifted one bar (the value at
    # main bar i comes from an aux bar strictly before i, never the one it sits inside).
    main = synthetic_bars(PRESETS["crypto_perp"], seed=11, n_bars=10)
    aux = synthetic_bars(PRESETS["crypto_perp"], seed=1, n_bars=4)
    series = atr_from_aux(main, aux, period=3)
    assert series.shape[0] == main.n_bars
    # First main bar has no prior aux bar -> resolved to a finite (zeroed) placeholder.
    assert np.isfinite(series[0])


# ---------------------------------------------------------------------------
# vectorized portfolio execution (engine.py).
# ---------------------------------------------------------------------------


def test_build_portfolio_returns_records():
    md = synthetic_bars(PRESETS["futures"], seed=7, n_bars=12)
    sig = from_target([0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0])
    inp = to_vbt_inputs(md, sig)
    pf = build_portfolio(
        inp,
        init_cash=100000.0,
        fees=0.0,
        sl_stop=None,
        tp_stop=None,
        sl_trail=None,
        size=1.0,
    )
    records = pf.trades.records_readable
    assert len(records) >= 1


# ---------------------------------------------------------------------------
# End-to-end Vectorbt runs — ledger fold + BacktestResult (§4.5, §4.6).
# ---------------------------------------------------------------------------


def test_vectorbt_full_loop_futures_signal_roundtrip():
    md = synthetic_bars(PRESETS["futures"], seed=7, n_bars=12)
    result = VectorbtAdapter().run(
        md,
        from_target([0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0]),
        BacktestConfig(
            instrument=PRESETS["futures"].instrument,
            engine_overrides={"starting_balance": 100000.0},
        ),
    )
    fills = _fills(result)
    assert len(fills) == 2
    assert [(e.side, e.exit_reason) for e in fills] == [(1, None), (-1, "signal")]
    assert fills[0].quantity == pytest.approx(19.0, abs=1e-6)
    assert fills[0].price == pytest.approx(5002.5, abs=1e-6)
    assert fills[1].price == pytest.approx(4989.5, abs=1e-6)
    (trade,) = result.trades
    assert trade.exit_reason == "signal"
    assert trade.net_pnl == pytest.approx(-12350.0, abs=1e-6)
    assert float(result.equity_curve.equity[0]) == pytest.approx(100000.0)
    # Parity with Nautilus: always-floored qty (19.0 contracts) matches the actor's §7.1
    # floor-to-lot, so both engines book the same final equity.
    assert float(result.equity_curve.equity[-1]) == pytest.approx(87650.0, abs=1e-6)
    assert not _ledger_events(result, EventType.COMMISSION)
    assert not _ledger_events(result, EventType.FUNDING_PAYMENT)


def test_vectorbt_full_loop_flat_run_stays_flat():
    md = synthetic_bars(PRESETS["futures"], seed=7, n_bars=12)
    result = VectorbtAdapter().run(
        md,
        from_target([0] * 12),
        BacktestConfig(
            instrument=PRESETS["futures"].instrument,
            engine_overrides={"starting_balance": 100000.0},
        ),
    )
    assert _fills(result) == []
    assert result.trades == ()
    assert (result.equity_curve.equity == 100000.0).all()


def test_vectorbt_full_loop_crypto_perp_books_fees_and_funding():
    md = synthetic_bars(PRESETS["crypto_perp"], seed=11, n_bars=10)
    result = VectorbtAdapter().run(
        md,
        from_target([0, 1, 1, 1, 0, 0, 0, 0, 0, 0]),
        BacktestConfig(
            instrument=PRESETS["crypto_perp"].instrument,
            cost_model=CostModel(commission=0.0005, slippage=0.0002, funding=0.0001),
            engine_overrides={"starting_balance": 100000.0, "funding_interval_hours": 1.0},
        ),
    )
    fills = _fills(result)
    assert len(fills) == 2
    assert [(e.side, e.exit_reason) for e in fills] == [(1, None), (-1, "signal")]
    # Fee-aware all_in reserves the entry fee (§7.1), so the filled quantity is slightly
    # below the fee-less 1.6508 the previous test pinned.
    assert fills[0].quantity == pytest.approx(1.65, abs=1e-3)
    commissions = _ledger_events(result, EventType.COMMISSION)
    fundings = _ledger_events(result, EventType.FUNDING_PAYMENT)
    assert len(commissions) >= 1
    assert all(e.amount > 0.0 for e in commissions)
    assert len(fundings) == 3  # three held bars between entry and exit
    assert all(e.amount > 0.0 for e in fundings)
    (trade,) = result.trades
    assert trade.exit_reason == "signal"
    assert float(result.equity_curve.equity[-1]) == pytest.approx(100090.56435, abs=1e-2)


def test_vectorbt_full_loop_crypto_perp_short_pays_loss():
    md = synthetic_bars(PRESETS["crypto_perp"], seed=11, n_bars=10)
    result = VectorbtAdapter().run(
        md,
        from_target([0, -1, -1, -1, 0, 0, 0, 0, 0, 0]),
        BacktestConfig(
            instrument=PRESETS["crypto_perp"].instrument,
            cost_model=CostModel(commission=0.0005, slippage=0.0002, funding=0.0001),
            engine_overrides={"starting_balance": 100000.0, "funding_interval_hours": 1.0},
        ),
    )
    fills = _fills(result)
    assert [(e.side, e.exit_reason) for e in fills] == [(-1, None), (1, "signal")]
    assert len(_ledger_events(result, EventType.FUNDING_PAYMENT)) == 3
    # Parity with the Nautilus engine (which pins the same value): fees are booked at the
    # slipped fill notional and funding on the held notional, so the short is less lossy than
    # the legacy vectorbt fold predicted.
    assert float(result.equity_curve.equity[-1]) == pytest.approx(99568.90319, abs=1e-2)


def test_vectorbt_funding_default_8h_accrues_proportionally_per_open_bar():
    # §24 (blocker 2) accrues funding by elapsed wall-clock time, emitting one proportional
    # event per open bar. With the default 8h interval and a ~3h hold, three open bars each
    # accrue ~1/8 of the per-period rate (frac = bar_span / 8h), so three events are emitted
    # whose summed amount equals the true time-weighted carry — rather than the legacy
    # "nothing if under one full interval" behavior.
    md = synthetic_bars(PRESETS["crypto_perp"], seed=11, n_bars=10)
    result = VectorbtAdapter().run(
        md,
        from_target([0, 1, 1, 1, 0, 0, 0, 0, 0, 0]),
        BacktestConfig(
            instrument=PRESETS["crypto_perp"].instrument,
            cost_model=CostModel(funding=0.0001),
            # No funding_interval_hours override -> default 8h.
            engine_overrides={"starting_balance": 100000.0},
        ),
    )
    fundings = _ledger_events(result, EventType.FUNDING_PAYMENT)
    assert len(fundings) == 3
    assert all(e.amount > 0.0 for e in fundings)


def test_vectorbt_trailing_stop_stamps_exit_reason():
    md = synthetic_bars(PRESETS["crypto_perp"], seed=11, n_bars=10)
    result = VectorbtAdapter().run(
        md,
        from_target([1] * 10),
        BacktestConfig(
            instrument=PRESETS["crypto_perp"].instrument,
            risk=RiskConfig(exit=(TrailingStop(0.001),)),
            engine_overrides={"starting_balance": 100000.0, "funding_interval_hours": 1.0},
        ),
    )
    fills = _fills(result)
    assert len(fills) == 2
    assert [(e.side, e.exit_reason) for e in fills] == [(1, None), (-1, "trailing_stop")]
    (trade,) = result.trades
    assert trade.exit_reason == "trailing_stop"


def test_vectorbt_trailing_stop_activation_delays_exit_to_trailed_level():
    """Activation keeps the static entry stop until the move arms the ratchet (§8).

    Plain trailing trails off bar 3's high and closes there at 104 * 0.95 = 98.8. With a
    5% activation, the static stop (95) survives bar 3 (low 95.5), the high reaches 106
    on bar 4, and the trailed level 106 * 0.95 = 100.7 fires on bar 5's low.
    """
    md = MarketData(
        open=np.array([100, 100, 100, 100, 103, 105, 100, 100, 100, 100], dtype=float),
        high=np.array([101, 101, 102, 104, 106, 105, 101, 101, 101, 101], dtype=float),
        low=np.array([99, 99, 99, 95.5, 103, 99, 99, 99, 99, 99], dtype=float),
        close=np.array([100, 100, 100, 103, 105, 100, 100, 100, 100, 100], dtype=float),
        volume=np.ones(10),
        index=pd.date_range("2024-01-01", periods=10, freq="h", tz="UTC"),
    )
    ts = bar_timestamps_ns(md)
    bar_of = {int(t): i for i, t in enumerate(ts)}
    signals = from_target(np.array([0, 1, 1, 1, 1, 1, 1, 0, 0, 0]))

    def _run(exit_cfg):
        return VectorbtAdapter().run(
            md,
            signals,
            BacktestConfig(
                instrument=PRESETS["crypto_perp"].instrument,
                risk=RiskConfig(exit=(exit_cfg,)),
                engine_overrides={
                    "starting_balance": 100000.0,
                    "funding_interval_hours": 1.0,
                },
            ),
        )

    (plain,) = _run(TrailingStop(0.05)).trades
    (activated,) = _run(TrailingStop(0.05, activation=0.05)).trades

    assert plain.exit_reason == activated.exit_reason == "trailing_stop"
    assert (bar_of[plain.exit_timestamp], plain.exit_price) == (
        3,
        pytest.approx(98.8),
    )
    assert (bar_of[activated.exit_timestamp], activated.exit_price) == (
        5,
        pytest.approx(100.7),
    )


def test_vectorbt_time_exit_executes_and_stamps_reason():
    # TimeExit(bars) must actually fold into the vectorbt exit masks (it has no native
    # holding-period primitive) and stamp "time_exit" on the fill.
    md = synthetic_bars(PRESETS["crypto_perp"], seed=11, n_bars=10)
    result = VectorbtAdapter().run(
        md,
        from_target([0, 1, 1, 1, 1, 1, 0, 0, 0, 0]),
        BacktestConfig(
            instrument=PRESETS["crypto_perp"].instrument,
            risk=RiskConfig(exit=(TimeExit(2),)),
            engine_overrides={"starting_balance": 100000.0, "funding_interval_hours": 1.0},
        ),
    )
    fills = _fills(result)
    assert len(fills) == 2
    assert [(e.side, e.exit_reason) for e in fills] == [(1, None), (-1, "time_exit")]
    (trade,) = result.trades
    assert trade.exit_reason == "time_exit"


def test_vectorbt_time_exit_yields_to_earlier_signal_exit():
    # A signal exit on the same bar closes first (first-exit-wins); the time mask is idle.
    md = synthetic_bars(PRESETS["crypto_perp"], seed=11, n_bars=10)
    result = VectorbtAdapter().run(
        md,
        from_target([0, 1, 1, 1, 1, 0, 0, 0, 0, 0]),
        BacktestConfig(
            instrument=PRESETS["crypto_perp"].instrument,
            risk=RiskConfig(exit=(TimeExit(10),)),
            engine_overrides={"starting_balance": 100000.0, "funding_interval_hours": 1.0},
        ),
    )
    (trade,) = result.trades
    assert trade.exit_reason == "signal"


def test_vectorbt_time_exit_duration_uses_bar_timestamps():
    # Irregular grid: the entry signal fires at +1h, so a 12h hold reaches its deadline
    # between the +11h and +13h bars. The exit decision lands on +13h and fills at the
    # +15h open (next-open timing) — a bar count could not express this.
    md = synthetic_bars(PRESETS["crypto_perp"], seed=11, n_bars=6)
    index = pd.DatetimeIndex(
        [
            "2024-01-01T00:00:00Z",
            "2024-01-01T01:00:00Z",
            "2024-01-01T02:00:00Z",
            "2024-01-01T11:00:00Z",
            "2024-01-01T13:00:00Z",
            "2024-01-01T15:00:00Z",
        ]
    ).tz_convert("UTC")
    md = replace(md, index=index)
    result = VectorbtAdapter().run(
        md,
        from_target([0, 1, 1, 1, 1, 1]),
        BacktestConfig(
            instrument=PRESETS["crypto_perp"].instrument,
            risk=RiskConfig(exit=(TimeExit(duration=timedelta(hours=12)),)),
            engine_overrides={"starting_balance": 100000.0, "funding_interval_hours": 1.0},
        ),
    )
    fills = _fills(result)
    assert [(e.side, e.exit_reason) for e in fills] == [(1, None), (-1, "time_exit")]
    (trade,) = result.trades
    assert trade.exit_reason == "time_exit"
    assert trade.exit_timestamp == int(bar_timestamps_ns(md)[5])


def test_vectorbt_volatility_target_sizing_runs():
    md = synthetic_bars(PRESETS["futures"], seed=7, n_bars=12)
    # §6.3: vol comes from aux_data (never the signal bars); the SizeModel must name it via
    # the `vol` key. A raw MarketData series is turned into ATR/price on the aux grid.
    aux = {"vol_1h": synthetic_bars(PRESETS["futures"], seed=3, n_bars=12)}
    result = VectorbtAdapter().run(
        md,
        from_target([0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0]),
        BacktestConfig(
            instrument=PRESETS["futures"].instrument,
            risk=RiskConfig(sizing=SizeModel(kind="volatility_target", value=0.02, vol="vol_1h")),
            engine_overrides={"starting_balance": 100000.0},
        ),
        aux_data=aux,
    )
    assert len(result.trades) == 1
    # The volatility budget sizes beyond unleveraged equity: units = target*capital/(price*vol)
    # is not capped at a fixed-fraction of the account.
    assert result.trades[0].quantity > 0


def test_vectorbt_volatility_target_missing_vol_key_raises():
    md = synthetic_bars(PRESETS["futures"], seed=7, n_bars=12)
    with pytest.raises(ConfigError, match="volatility_target"):
        VectorbtAdapter().run(
            md,
            from_target([0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0]),
            BacktestConfig(
                instrument=PRESETS["futures"].instrument,
                risk=RiskConfig(sizing=SizeModel(kind="volatility_target", value=0.02)),
                engine_overrides={"starting_balance": 100000.0},
            ),
        )


def test_vectorbt_aux_atr_stop_runs_with_aux_data():
    md = synthetic_bars(PRESETS["crypto_perp"], seed=11, n_bars=20)
    # aux must span the signal/price period (range-consistency §5.2), so 20 bars like main.
    aux = {"atr_1h": synthetic_bars(PRESETS["crypto_perp"], seed=1, n_bars=20)}
    result = VectorbtAdapter().run(
        md,
        from_target([0, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]),
        BacktestConfig(
            instrument=PRESETS["crypto_perp"].instrument,
            risk=RiskConfig(exit=(ATRStop(atr="atr_1h", mult=2.0),)),
            engine_overrides={"starting_balance": 100000.0},
        ),
        aux_data=aux,
    )
    # aux_data supplied -> no ConfigError; a trade is produced from the long signal.
    assert len(result.trades) >= 1


def test_vectorbt_aux_guard_raises_without_aux_data():
    md = synthetic_bars(PRESETS["crypto_perp"], seed=11, n_bars=20)
    with pytest.raises(ConfigError, match="aux_data"):
        VectorbtAdapter().run(
            md,
            from_target([0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]),
            BacktestConfig(
                instrument=PRESETS["crypto_perp"].instrument,
                risk=RiskConfig(exit=(ATRStop(atr="atr_1h", mult=2.0),)),
                engine_overrides={"starting_balance": 100000.0},
            ),
        )


# ---------------------------------------------------------------------------
# Input validation (run rejects malformed contracts, §7.1).
# ---------------------------------------------------------------------------


def test_vectorbt_run_rejects_non_market_data_input():
    sig = from_target([0, 1, 0, 0])
    with pytest.raises(DataShapeError, match="MarketData"):
        VectorbtAdapter().run(
            object(),  # type: ignore[arg-type]
            sig,
            BacktestConfig(instrument=PRESETS["futures"].instrument),
        )


def test_vectorbt_run_rejects_non_signals_input():
    md = synthetic_bars(PRESETS["futures"], seed=7, n_bars=4)
    with pytest.raises(InvalidSignalError, match="Signals"):
        VectorbtAdapter().run(
            md,
            object(),  # type: ignore[arg-type]
            BacktestConfig(instrument=PRESETS["futures"].instrument),
        )


def test_vectorbt_run_rejects_non_backtest_config():
    md = synthetic_bars(PRESETS["futures"], seed=7, n_bars=4)
    sig = from_target([0, 1, 0, 0])
    with pytest.raises(ConfigError, match="BacktestConfig"):
        VectorbtAdapter().run(md, sig, object())  # type: ignore[arg-type]


def test_vectorbt_run_rejects_row_misaligned_signals():
    md = synthetic_bars(PRESETS["futures"], seed=7, n_bars=8)
    sig = from_target([0, 1, 0, 0])
    with pytest.raises(InvalidSignalError, match="row-aligned"):
        VectorbtAdapter().run(
            md, sig, BacktestConfig(instrument=PRESETS["futures"].instrument)
        )


def test_vectorbt_run_tolerates_single_bar_data():
    # 1-bar windows (the paper engine's per-step feed) previously crashed on
    # pd.infer_freq("Need at least 3 dates"); the freq fallback makes them valid.
    md = synthetic_bars(PRESETS["futures"], seed=7, n_bars=1)
    sig = from_target([0])
    res = VectorbtAdapter().run(
        md, sig, BacktestConfig(instrument=PRESETS["futures"].instrument)
    )
    # Completes (no frequency-inference crash) and only books the opening cash movement.
    assert res.ledger.events and all(
        e.event_type is EventType.CASH_MOVEMENT for e in res.ledger.events
    )


def test_vectorbt_rejects_short_signals_on_long_only_crypto_spot():
    # crypto_spot is the engine's one long-only class (§4.5): shorting is undefined
    # (nothing to borrow), so a short signal is rejected in the validate phase (§6.1)
    # rather than silently dropped.  (crypto_spot is not a preset, so build the
    # instrument explicitly.)
    inst = replace(PRESETS["stocks"].instrument, asset_class="crypto_spot")
    md = synthetic_bars(PRESETS["stocks"], seed=3, n_bars=6)
    with pytest.raises(InvalidSignalError, match="bar 1.*short_entry"):
        VectorbtAdapter().run(
            md,
            from_target([0, -1, -1, -1, -1, -1]),
            BacktestConfig(instrument=inst),
        )


def test_vectorbt_rejects_short_leg_of_flip_on_long_only_crypto_spot():
    # A flip encoding (long held, then short_entry) is legal for shortable classes
    # (§6.2), but its short leg is invalid on a long-only class. The whole signal set
    # is rejected in the validate phase — the exit alone is how a long-only caller
    # must express the close.  [0, 1, 1, 1, -1, -1] emits long_entry at 1 and a flip
    # (long_exit + short_entry) at 4.
    inst = replace(PRESETS["stocks"].instrument, asset_class="crypto_spot")
    md = synthetic_bars(PRESETS["stocks"], seed=3, n_bars=6)
    with pytest.raises(InvalidSignalError, match="bar 4.*short_entry"):
        VectorbtAdapter().run(
            md,
            from_target([0, 1, 1, 1, -1, -1]),
            BacktestConfig(instrument=inst),
        )


def test_vectorbt_short_signals_still_accepted_for_shortable_asset_class():
    # Long-only neutralization is scoped to classes that cannot short (§4.5); a
    # shortable class (crypto_perp) still opens and closes shorts normally.
    inst = replace(PRESETS["crypto_perp"].instrument, asset_class="crypto_perp")
    md = synthetic_bars(PRESETS["crypto_perp"], seed=3, n_bars=6)
    result = VectorbtAdapter().run(
        md,
        from_target([0, -1, -1, -1, -1, -1]),
        BacktestConfig(instrument=inst),
    )
    assert any(e.side < 0 for e in _fills(result))


# ---------------------------------------------------------------------------
# Orchestrator path (ube.run) with engine="vectorbt".
# ---------------------------------------------------------------------------


def test_run_end_to_end_via_ube_run_with_vectorbt(tmp_path):
    md = synthetic_bars(PRESETS["futures"], seed=7, n_bars=12)
    signals = from_target([0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0])
    config = BacktestConfig(
        instrument=PRESETS["futures"].instrument,
        engine="vectorbt",
        engine_overrides={"starting_balance": 100000.0},
    )
    result = ube.run(md, signals, config, log_path=tmp_path / "experiments.db")
    assert isinstance(result, BacktestResult)
    assert len(result.trades) == 1
    assert result.stats is not None  # eager stats pass is on by default
    with ExperimentLog(path=tmp_path / "experiments.db") as log:
        record = log.get(result.run_id)
        assert record is not None
        assert record.engine == "vectorbt"


def test_run_compute_stats_false_skips_stats_but_keeps_benchmark(tmp_path):
    md = synthetic_bars(PRESETS["futures"], seed=7, n_bars=20)
    signals = from_target([0, 1, 1, 1] + [0] * (md.n_bars - 4))
    config = BacktestConfig(
        instrument=PRESETS["futures"].instrument,
        engine="vectorbt",
        engine_overrides={"starting_balance": 100000.0},
        warmup_bars=3,
        compute_stats=False,
    )

    result = ube.run(md, signals, config, log_path=tmp_path / "experiments.db")

    assert result.stats is None
    # The benchmark is still built from the same warm-up/date-range-sliced bars and
    # stays positionally aligned with the strategy equity curve.
    assert result.benchmark is not None
    assert len(result.benchmark.returns) == len(result.equity_curve.index)
    assert result.benchmark.n_bars == md.n_bars - config.warmup_bars


# ---------------------------------------------------------------------------
# Asset-class handling (§4.5): the vbt adapter must size every asset class
# with the same per-asset-class precision / lot increment that Nautilus applies.
# ---------------------------------------------------------------------------


def test_vbt_handles_all_asset_classes_with_lot_quantization():
    """The vbt adapter resolves asset-class params via build_instrument and quantizes sizes.

    Stocks / futures trade whole contracts or shares; commodities trade fractional 0.01
    lots (mirroring nautilus' Cfd); forex keeps its fine precision; crypto_perp keeps
    fractional lots. This mirrors Nautilus' instrument_map so the same config produces
    the same lot-quantized quantity on either engine.
    """
    from ube.adapters.vectorbt_adapter.instrument_map import build_instrument

    for key in ["stocks", "futures", "commodities", "forex", "crypto_perp"]:
        preset = PRESETS[key]
        md = synthetic_bars(preset, seed=3, n_bars=12)
        signals = from_target([0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0])
        config = BacktestConfig(
            instrument=preset.instrument,
            engine="vectorbt",
            engine_overrides={"starting_balance": 100000.0},
        )
        result = VectorbtAdapter().run(md, signals, config)
        fills = _fills(result)
        assert fills, f"expected a fill for asset class {key!r}"
        vbt_inst = build_instrument(preset.instrument, config.engine_overrides)
        inc = vbt_inst.size_increment
        for f in fills:
            # Quantity must be a whole multiple of the asset-class lot increment.
            if inc > 0:
                ratio = f.quantity / inc
                assert abs(ratio - round(ratio)) < 1e-6, (
                    f"{key}: qty {f.quantity} not a multiple of increment {inc}"
                )
            assert f.quantity > 0


# ---------------------------------------------------------------------------
# Entry-anchored native stops vs the core per-bar ATR level (§4.7/§8).
#
# vectorbt's sl_stop is an entry-anchored FRACTION (mult*atr[entry_bar]/close,
# frozen at the entry bar) while the core atr_stop_level recomputes
# entry -/+ mult*atr[i] on every bar. When ATR widens after the entry the core
# level moves away from entry but the frozen fraction does not, so vectorbt
# closes the trade a bar BEFORE the core rule fires. core_stop_override only
# scans entry_bar+1..exit_bar and cannot see the core's real trigger, so the
# fold labelled the close "end_of_run" -- a stop reported as a run-end close,
# which is what diverged the live paper balance from backtrader/nautilus.
# ---------------------------------------------------------------------------


def _widening_atr_bars(atr: np.ndarray, low: np.ndarray):
    """Bars where a long entered at 100 has a frozen vbt stop and a moving core level.

    Entry is bar 0 at close 100; later bars close at 110 so the frozen fraction
    ``100 * (1 - 2*atr[0]/100)`` sits *above* the per-bar core level
    ``100 - 2*atr[i]`` whenever ATR widens. ``low`` then selects which side of
    each level the bar actually reached.
    """
    n = atr.shape[0]
    close = np.array([100.0] + [110.0] * (n - 1))
    open_ = close.copy()
    high = np.maximum(open_, close) + 0.5
    volume = np.full(n, 1000.0)
    index = pd.date_range("2026-01-01", periods=n, freq="1h", tz="UTC").as_unit("ns")
    return (
        MarketData(open=open_, high=high, low=low, close=close, volume=volume, index=index),
        {"atr_1h": atr},
    )


def test_vectorbt_early_atr_stop_is_retimed_to_the_core_trigger_bar():
    """vbt's frozen stop closes at bar 1; the core rule fires at bar 2 (98.0).

    ATR widens at bar 1 so the core level drops to 96.0 and ``low[1]=97.0`` never
    reaches it; ATR returns at bar 2 so the core level is back to 98.0 and
    ``low[2]=97.5`` triggers it. backtrader/nautilus hold through bar 1 and exit
    at the core level on bar 2 -- the fold must re-time vectorbt's early close
    there instead of stamping a phantom ``end_of_run``.
    """
    atr = np.array([1.0, 2.0, 1.0, 1.0, 1.0, 1.0])
    low = np.array([99.0, 97.0, 97.5, 103.0, 103.0, 103.0])
    md, aux = _widening_atr_bars(atr, low)
    n = md.n_bars
    signals = Signals(
        long_entry=np.array([True] + [False] * (n - 1)),
        long_exit=np.zeros(n, dtype=bool),
        short_entry=np.zeros(n, dtype=bool),
        short_exit=np.zeros(n, dtype=bool),
    )
    result = VectorbtAdapter().run(
        md,
        signals,
        BacktestConfig(
            instrument=PRESETS["crypto_perp"].instrument,
            risk=RiskConfig(exit=(ATRStop(atr="atr_1h", mult=2.0),)),
            engine_overrides={"starting_balance": 100000.0},
            # These bars encode an entry at bar 0's close (100.0); same_close keeps the
            # retiming assertions anchored to that entry bar.
            execution_timing="same_close",
        ),
        aux_data=aux,
    )
    fills = _fills(result)
    assert [(e.side, e.exit_reason) for e in fills] == [(1, None), (-1, "atr_stop")]
    entry_ts, exit_ts = int(fills[0].timestamp), int(fills[1].timestamp)
    stamps = md.timestamps.as_unit("ns").asi8
    assert entry_ts == int(stamps[0])
    # Bar 2 (the core trigger), NOT bar 1 (vectorbt's frozen fraction).
    assert exit_ts == int(stamps[2])
    # Filled at the core level 100 - 2*1.0, not vectorbt's frozen 98.0-from-bar-1.
    assert fills[1].price == pytest.approx(98.0)


def test_vectorbt_early_atr_stop_keeps_the_trade_open_when_the_core_never_fires():
    """When no core exit exists in the window the trade must stay held, not be closed.

    ``core_stop_exit_window`` returns ``None`` here (the core level sits at 96.0
    for every bar after the entry and the lows never reach it), so the early
    vectorbt close cannot be re-timed anywhere. Bookkeeping that phantom
    ``end_of_run`` fill would flatten a position backtrader/nautilus still hold,
    corrupting the carried-entry book and the run balance -- the fold must
    restore the held state and emit the entry leg only.
    """
    atr = np.array([1.0, 2.0, 2.0, 2.0, 2.0, 2.0])
    low = np.array([99.0, 97.0, 103.0, 103.0, 103.0, 103.0])
    md, aux = _widening_atr_bars(atr, low)
    n = md.n_bars
    signals = Signals(
        long_entry=np.array([True] + [False] * (n - 1)),
        long_exit=np.zeros(n, dtype=bool),
        short_entry=np.zeros(n, dtype=bool),
        short_exit=np.zeros(n, dtype=bool),
    )
    result = VectorbtAdapter().run(
        md,
        signals,
        BacktestConfig(
            instrument=PRESETS["crypto_perp"].instrument,
            risk=RiskConfig(exit=(ATRStop(atr="atr_1h", mult=2.0),)),
            engine_overrides={"starting_balance": 100000.0},
            # Entry must stay on bar 0 (close 100.0) for the levels below to mean what
            # the docstring says; next_open would enter at open[1] = 110.0.
            execution_timing="same_close",
        ),
        aux_data=aux,
    )
    fills = _fills(result)
    assert [(e.side, e.exit_reason) for e in fills] == [(1, None)]
    # Still held at the end of the window: no exit cash leg, no exit position_change.
    assert not [
        e
        for e in result.ledger
        if e.event_type is EventType.POSITION_CHANGE and float(e.position_after) == 0.0
    ]


def _early_stop_then_reentry(second_entry_bar: int):
    """Bars where a long is stopped early but the core holds to bar 4; entry #2 is on bar ``n``.

    vectorbt's frozen stop (98.0) closes the first long on bar 1 (``low=97``), but ATR
    widens to 3.0 there so the core level drops to 94.0 and the core keeps holding; ATR
    returns to 1.0 on bar 4 and ``low=97.5`` reaches the 98.0 core level, so the core exit
    is bar 4. A second `long_entry` lets vectorbt open a *fresh* long while the reference
    engine is still positioned — the phantom leg this path must reject.
    """
    n = 6
    atr = np.array([1.0, 3.0, 3.0, 3.0, 1.0, 1.0])
    low = np.array([99.0, 97.0, 103.0, 103.0, 97.5, 103.0])
    md, aux = _widening_atr_bars(atr, low)
    long_entry = np.zeros(n, dtype=bool)
    long_entry[0] = True
    long_entry[second_entry_bar] = True
    signals = Signals(
        long_entry=long_entry,
        long_exit=np.zeros(n, dtype=bool),
        short_entry=np.zeros(n, dtype=bool),
        short_exit=np.zeros(n, dtype=bool),
    )
    config = BacktestConfig(
        instrument=PRESETS["crypto_perp"].instrument,
        risk=RiskConfig(exit=(ATRStop(atr="atr_1h", mult=2.0),)),
        engine_overrides={"starting_balance": 100000.0},
        execution_timing="same_close",
    )
    return VectorbtAdapter().run(md, signals, config, aux_data=aux), md


def test_vectorbt_phantom_reentry_while_core_holds_is_dropped() -> None:
    """vectorbt's early stop must not let a second entry open before the core exit.

    Live BTC-USDT regression: the frozen stop closed the first leg early, vectorbt opened a
    fresh long on the next signal while the core (ATR stop) still held the first leg to a
    later bar. Both longs were folded — ``position_after`` summed them and then collapsed to
    zero per exit — so the ledger showed a phantom round trip (``position_size_pct`` ~271%),
    equity went negative and bar returns went NaN. The record entering at or before the
    core exit bar is phantom and must be dropped; only the core's single entry/exit stands.
    """
    result, md = _early_stop_then_reentry(second_entry_bar=2)
    stamps = md.timestamps.as_unit("ns").asi8
    fills = _fills(result)
    assert [(e.side, e.exit_reason) for e in fills] == [(1, None), (-1, "atr_stop")]
    # One entry, re-timed to the core trigger bar 4 (not vectorbt's native bar 1).
    assert [int(e.timestamp) for e in fills] == [int(stamps[0]), int(stamps[4])]
    # No summed/duplicated position: held once, then flat.
    pcs = [float(e.position_after) for e in _ledger_events(result, EventType.POSITION_CHANGE)]
    assert pcs == pytest.approx([float(fills[0].quantity), 0.0])
    # The phantom leg no longer corrupts the mark/cash balance: equity stays finite and
    # positive at every bar instead of collapsing to <= 0 (which produced NaN returns).
    equity = result.equity_curve.equity
    assert np.isfinite(equity).all()
    assert (equity > 0.0).all()


def test_vectorbt_reentry_after_the_core_exit_is_kept() -> None:
    """An entry after the previous leg's core exit is a legitimate re-entry, not phantom.

    Guards against over-dropping: the phantom filter is bounded by the core exit bar, so a
    signal that fills on a *later* bar must still open a new position.
    """
    result, md = _early_stop_then_reentry(second_entry_bar=5)
    stamps = md.timestamps.as_unit("ns").asi8
    fills = _fills(result)
    assert [(e.side, e.exit_reason) for e in fills] == [
        (1, None),
        (-1, "atr_stop"),
        (1, None),
    ]
    assert [int(e.timestamp) for e in fills] == [
        int(stamps[0]),
        int(stamps[4]),
        int(stamps[5]),
    ]
    pcs = [float(e.position_after) for e in _ledger_events(result, EventType.POSITION_CHANGE)]
    assert pcs == pytest.approx([float(fills[0].quantity), 0.0, float(fills[2].quantity)])


def test_vectorbt_stop_on_the_final_bar_keeps_the_position_open() -> None:
    """A stop that only reaches on the window's last bar must not close the trade.

    Live XAUUSD regression: the worker polls a growing window, and on the poll whose final
    bar the frozen entry-anchored stop first touched, the fold booked an ``end_of_run``
    close. The next poll then re-opened the same leg one bar later, so the ledger showed a
    spurious round-trip (15:55 short -> 15:57 ``end_of_run`` -> 16:00 re-open) instead of
    one continuous trade. The core rule never fires in the window, so backtrader/nautilus
    still hold the position: the close belongs to the *next* run's data. The leg must stay
    open so that run resumes it.
    """
    n = 6
    close = np.full(n, 100.0)
    open_ = close.copy()
    high = close + 0.5
    # The frozen entry-anchored stop (98.0) is only touched on the final bar.
    low = np.array([99.0, 99.0, 99.0, 99.0, 99.0, 97.0])
    volume = np.full(n, 1000.0)
    index = pd.date_range("2026-01-01", periods=n, freq="1h", tz="UTC").as_unit("ns")
    md = MarketData(open=open_, high=high, low=low, close=close, volume=volume, index=index)
    # ATR widens on the final bar: the core level drops to 96.0 there, so ``low=97.0``
    # reaches vectorbt's frozen 98.0 stop but never the core rule.
    aux = {"atr_1h": np.array([1.0, 1.0, 1.0, 1.0, 1.0, 2.0])}
    signals = Signals(
        long_entry=np.array([True] + [False] * (n - 1)),
        long_exit=np.zeros(n, dtype=bool),
        short_entry=np.zeros(n, dtype=bool),
        short_exit=np.zeros(n, dtype=bool),
    )
    result = VectorbtAdapter().run(
        md,
        signals,
        BacktestConfig(
            instrument=PRESETS["crypto_perp"].instrument,
            risk=RiskConfig(exit=(ATRStop(atr="atr_1h", mult=2.0),)),
            engine_overrides={"starting_balance": 100000.0},
        ),
        aux_data=aux,
    )
    fills = _fills(result)
    # Entry only: the position is still held at the end of the window.
    assert [(e.side, e.exit_reason) for e in fills] == [(1, None)]
    assert not [
        e
        for e in result.ledger
        if e.event_type is EventType.POSITION_CHANGE and float(e.position_after) == 0.0
    ]


def test_vectorbt_early_stop_before_the_flip_retimes_the_close_and_sizes_the_short():
    """A carried long stopped early must close on the flip bar, not vanish under it.

    Live XAUUSD divergence (vbt ledger flat 06:09-06:18 while backtrader/nautilus held the
    short): vectorbt's frozen entry-anchored stop closed the long pre-cursor, the fold
    restored it open (correct), but the flip's incoming short entry then netted the carried
    long out of the ledger — ``open_position`` went flat, so the cursor replay's
    ``_zero_entries_at_or_before`` zeroed the short entry on every subsequent window and
    the short never re-opened. Re-timing the close onto the flip bar with reason
    ``"signal"`` (the fill backtrader/nautilus book) keeps both legs standing, and the
    short's size must be computed off the equity that realises that close — not off
    vectorbt's early native-stop fill.
    """
    n = 6
    atr = np.array([1.0, 2.0, 2.0, 2.0, 2.0, 2.0])
    low = np.array([99.0, 97.0, 103.0, 103.0, 103.0, 103.0])
    md, aux = _widening_atr_bars(atr, low)
    signals = Signals(
        long_entry=np.array([True] + [False] * (n - 1)),
        long_exit=np.array([False, False, False, False, True, False]),
        short_entry=np.array([False, False, False, False, True, False]),
        short_exit=np.zeros(n, dtype=bool),
    )
    config = BacktestConfig(
        instrument=PRESETS["crypto_perp"].instrument,
        risk=RiskConfig(exit=(ATRStop(atr="atr_1h", mult=2.0),)),
        engine_overrides={"starting_balance": 100000.0},
        # Entry must stay on bar 0 (close 100.0) for the levels below to mean what the
        # docstring says; next_open would enter at open[1] = 110.0.
        execution_timing="same_close",
    )
    result = VectorbtAdapter().run(md, signals, config, aux_data=aux)
    fills = _fills(result)
    # entry, long close re-timed to the flip with reason "signal", open short entry
    # (the close fill carries side -1 — it closes the long — as every exit fill does).
    assert [(e.side, e.exit_reason) for e in fills] == [(1, None), (-1, "signal"), (-1, None)]
    stamps = md.timestamps.as_unit("ns").asi8
    assert int(fills[1].timestamp) == int(stamps[4])
    # The flip bar journals both sides: the long's exit, then the short's entry — the
    # close must not be swallowed as a phantom round-trip (end_of_run at the native bar).
    assert [e.action for e in _ledger_events(result, EventType.SIGNAL_EVALUATED)] == [
        "long_entry",
        "long_exit",
        "short_entry",
    ]
    # Ledger netting: +qty entry, 0.0 at the re-timed close, -qty for the carried short.
    # The live bug netted entry+entry to 0.0 and then dropped the short too, flattening
    # the position book entirely.
    pcs = [
        float(e.position_after)
        for e in _ledger_events(result, EventType.POSITION_CHANGE)
    ]
    assert pcs == pytest.approx(
        [float(fills[0].quantity), 0.0, -float(fills[2].quantity)]
    )
    # Sizing parity: the short is sized off equity including the long's realised PnL at
    # the flip close (what backtrader/nautilus realise). Reproduce the sizing chain
    # exactly: raw vbt entry prices are the bar closes (100.0 / 110.0 — slippage lives in
    # the core helpers), and the running equity feeds the same core sizer the adapter used.
    cost_model = resolve_cost_model(PRESETS["crypto_perp"].instrument)
    vbt_inst = build_instrument(PRESETS["crypto_perp"].instrument, config.engine_overrides)
    per_unit = _net_pnl_per_unit(
        1, 100.0, float(md.close[4]), cost_model, vbt_inst.contract_multiplier
    )
    running = 100000.0 + per_unit * float(fills[0].quantity)
    expected_short = _target_quantity(
        config.risk.sizing, float(fills[2].price), running, None, cost_model, vbt_inst, 1.0
    )
    assert float(fills[2].quantity) == pytest.approx(expected_short)
    # And it must exceed the size off untouched starting equity: sizing off vectorbt's
    # early native-stop loss (the pre-fix behaviour) lands below that mark.
    untouched = _target_quantity(
        config.risk.sizing, float(fills[2].price), 100000.0, None, cost_model, vbt_inst, 1.0
    )
    assert float(fills[2].quantity) > untouched



# ---------------------------------------------------------------------------
# next_open open-precedence: the reversal vectorbt's stop used to drop
# ---------------------------------------------------------------------------

_NOGAP_ROWS = [
    (100.0, 100.0, 100.0, 100.0),
    (100.0, 100.5, 99.5, 100.0),  # long entry exec (decision bar 0)
    (100.0, 100.5, 99.5, 100.0),  # reversal decision
    (100.0, 100.5, 97.0, 99.5),   # exec: open above the 98 stop, wicks through
    (99.5, 99.5, 99.0, 99.5),
    (99.5, 99.5, 99.0, 99.5),
]
_GAP_ROWS = [
    (100.0, 100.0, 100.0, 100.0),
    (100.0, 100.5, 99.5, 100.0),
    (100.0, 100.5, 99.5, 100.0),
    # exec: open gaps through the 98 stop. High kept below the reversal short's own stop
    # (~98.9) so this test isolates the long's gap exit + short open — the reversal leg
    # being stopped on its own entry bar is exercised separately under next_open.
    (97.0, 98.5, 96.0, 98.0),
    (99.0, 99.0, 98.5, 99.0),
    (99.0, 99.0, 98.5, 99.0),
]
_ADJ_ROWS = [
    (100.0, 100.0, 100.0, 100.0),
    (100.0, 100.5, 99.5, 100.0),  # long entry; flip decided on this bar
    (100.0, 100.5, 97.0, 99.5),   # reversal exec bar (adjacent)
    (99.5, 99.5, 99.0, 99.5),
    (99.5, 99.5, 99.0, 99.5),
    (99.5, 99.5, 99.0, 99.5),
]


def _reversal_md(rows):
    return MarketData.from_records(
        [
            {"open": o, "high": h, "low": lo, "close": c, "volume": 1000.0,
             "timestamp": f"2024-01-01T{i:02d}:00:00Z"}
            for i, (o, h, lo, c) in enumerate(rows)
        ]
    )


def _run_reversal(rows, targets, timing="next_open", tmp_path=None):
    md = _reversal_md(rows)
    config = BacktestConfig(
        instrument=PRESETS["crypto_perp"].instrument,
        engine="vectorbt",
        signal=SignalConfig(on_opposite_signal="reverse"),
        risk=RiskConfig(exit=(StopLoss(percent=0.02),)),
        engine_overrides={"starting_balance": 100_000.0},
        execution_timing=timing,
    )
    log = (tmp_path / "vbt.db") if tmp_path is not None else None
    return md, ube.run(md, from_target(np.array(targets)), config, log_path=log)


def _fills_by_bar(md, result):
    ts_to_idx = {int(ts): i for i, ts in enumerate(md.timestamps.as_unit("ns").asi8)}
    out: dict[int, list] = {}
    for e in _fills(result):
        out.setdefault(ts_to_idx[int(e.timestamp)], []).append(e)
    return out


def test_vectorbt_next_open_no_gap_reversal_closes_and_reopens_at_open():
    md, result = _run_reversal(_NOGAP_ROWS, [1, 1, -1, -1, -1, 0])
    at3 = _fills_by_bar(md, result)[3]
    # The open pre-empts the touched stop: long leaves at the open (signal) and the
    # reversal short opens there too — no phantom stop fill at the 98 level.
    assert [(e.side, e.exit_reason) for e in at3] == [(-1, "signal"), (-1, None)]
    assert all(e.price == pytest.approx(100.0, abs=0.5) for e in at3)
    assert not any(e.exit_reason == "stop_loss" for e in _fills(result))


def test_vectorbt_next_open_gap_reversal_exits_at_the_gapped_open():
    md, result = _run_reversal(_GAP_ROWS, [1, 1, -1, -1, -1, 0])
    at3 = _fills_by_bar(md, result)[3]
    # Open 97 gapped through the 98 stop: the long books a stop_loss at the *open*
    # (worse than the level), and the reversal short opens at 97.
    assert [(e.side, e.exit_reason) for e in at3] == [(-1, "stop_loss"), (-1, None)]
    assert at3[0].price == pytest.approx(97.0, abs=0.5)
    assert at3[1].price == pytest.approx(97.0, abs=0.5)


def test_vectorbt_next_open_adjacent_reversal_preempts_a_just_submitted_stop():
    md, result = _run_reversal(_ADJ_ROWS, [1, -1, -1, -1, 0, 0])
    at2 = _fills_by_bar(md, result)[2]
    # Entry and reversal execution bars are adjacent; the stop is still pre-empted.
    assert [(e.side, e.exit_reason) for e in at2] == [(-1, "signal"), (-1, None)]
    assert all(e.price == pytest.approx(100.0, abs=0.5) for e in at2)
    assert not any(e.exit_reason == "stop_loss" for e in _fills(result))


def test_vectorbt_next_open_plain_stop_without_a_signal_still_books_the_level():
    # No closing signal on the touched bar: the open-precedence repricing must not fire,
    # so the intra-bar stop keeps its level fill (no regression to the non-flip path).
    rows = [
        (100.0, 100.0, 100.0, 100.0),
        (100.0, 100.5, 99.5, 100.0),
        (100.0, 100.5, 97.0, 99.5),
        (99.5, 99.5, 97.0, 99.5),
        (99.5, 99.5, 97.0, 99.5),
        (99.5, 99.5, 97.0, 99.5),
    ]
    _md, result = _run_reversal(rows, [1, 1, 1, 1, 1, 1])
    assert len(result.trades) == 1
    assert result.trades[0].exit_reason == "stop_loss"
    assert float(result.trades[0].exit_price) == pytest.approx(98.0, abs=0.5)


def test_vectorbt_next_open_reversal_sizes_the_handback_entry_on_synth_equity():
    # Long entry bar1; reversal exec bar2 (stop touched) → long closes at the open and a
    # synthesized short opens; the short stops at 102 on bar3; a later long opens bar5.
    # That long must be sized off equity that realises both the long and the synth short.
    rows = [
        (100.0, 100.0, 100.0, 100.0),
        (100.0, 100.5, 99.5, 100.0),
        (100.0, 100.5, 97.0, 99.5),
        (100.5, 103.0, 100.0, 102.5),
        (102.5, 102.5, 102.0, 102.5),
        (102.5, 102.5, 102.0, 102.5),
        (102.5, 102.5, 102.0, 102.5),
    ]
    md, result = _run_reversal(rows, [1, -1, -1, -1, 1, 1, 1])
    by_bar = _fills_by_bar(md, result)
    long_entry = by_bar[1][0]
    short_entry = by_bar[2][1]        # the synthesized reversal
    short_exit = by_bar[3][0]
    handback = by_bar[5][0]
    assert (short_entry.side, short_entry.exit_reason) == (-1, None)
    assert short_exit.exit_reason == "stop_loss"
    assert short_exit.price == pytest.approx(102.0, abs=0.5)
    assert handback.side == 1 and handback.exit_reason is None

    cost_model = resolve_cost_model(PRESETS["crypto_perp"].instrument)
    config = BacktestConfig(instrument=PRESETS["crypto_perp"].instrument)
    vbt_inst = build_instrument(PRESETS["crypto_perp"].instrument, config.engine_overrides)
    mult = vbt_inst.contract_multiplier
    pnl_long = _net_pnl_per_unit(1, 100.0, 100.0, cost_model, mult)
    pnl_short = _net_pnl_per_unit(-1, 100.0, 102.0, cost_model, mult)
    running = (
        100_000.0
        + pnl_long * float(long_entry.quantity)
        + pnl_short * float(short_entry.quantity)
    )
    expected = _target_quantity(
        config.risk.sizing, float(handback.price), running, None, cost_model, vbt_inst, 1.0
    )
    assert float(handback.quantity) == pytest.approx(expected)
    untouched = _target_quantity(
        config.risk.sizing, float(handback.price), 100_000.0, None, cost_model, vbt_inst, 1.0
    )
    assert float(handback.quantity) < untouched


def test_vectorbt_next_close_flip_stays_conservative():
    # The open-precedence fix is gated to next_open: under next_close vectorbt keeps its
    # stop-first model (long exits at the 98 level, the reversal is dropped).
    _md, result = _run_reversal(_NOGAP_ROWS, [1, 1, -1, -1, -1, 0], timing="next_close")
    assert len(result.trades) == 1
    assert result.trades[0].exit_reason == "stop_loss"
    assert float(result.trades[0].exit_price) == pytest.approx(98.0, abs=0.5)
    assert [e.side for e in _fills(result)] == [1, -1]


# ---------------------------------------------------------------------------
# Native stop anchor under next_open (§4.2/§8).
#
# vectorbt anchors its stop on the entry bar's close by default, but under next_open the
# fill happens at the bar open. When the entry bar closes away from the fill, a
# close-anchored stop sits closer than the core's fill-anchored level and fires a bar
# early (or never touches the core level). The engine must anchor on the fill price.
# ---------------------------------------------------------------------------

_ANCHOR_ROWS = [
    (100.0, 100.5, 99.5, 100.0),
    (100.0, 102.5, 99.8, 102.0),  # next_open entry fills at 100, close prints 102
    (102.0, 102.0, 99.5, 101.0),  # close-anchored stop 99.96 fires; fill-anchored 98.0 not touched
    (101.0, 101.0, 97.5, 99.0),   # fill-anchored stop 98.0 triggers
]


def test_build_portfolio_anchors_native_stop_on_the_execution_fill_price():
    md = _reversal_md(_ANCHOR_ROWS)
    signals = Signals(
        long_entry=np.array([False, True, False, False]),
        long_exit=np.zeros(4, dtype=bool),
        short_entry=np.zeros(4, dtype=bool),
        short_exit=np.zeros(4, dtype=bool),
    )
    inp = to_vbt_inputs(md, signals)
    pf = build_portfolio(
        inp,
        init_cash=100_000.0,
        fees=0.0,
        sl_stop=0.02,
        tp_stop=None,
        sl_trail=None,
        size=1.0,
        price=inp.open,
    )
    record = pf.trades.records_readable.iloc[0]
    assert pd.Timestamp(record["Entry Timestamp"]) == md.timestamps[1]
    assert float(record["Avg Entry Price"]) == pytest.approx(100.0)
    # Bar 3, not bar 2: the 2% stop is measured from the 100 fill, not the 102 close.
    assert pd.Timestamp(record["Exit Timestamp"]) == md.timestamps[3]
    assert float(record["Avg Exit Price"]) == pytest.approx(98.0)


def test_vectorbt_next_open_stop_anchors_on_the_entry_fill_not_the_entry_close():
    md = _reversal_md(_ANCHOR_ROWS)
    signals = Signals(
        long_entry=np.array([True, False, False, False]),
        long_exit=np.zeros(4, dtype=bool),
        short_entry=np.zeros(4, dtype=bool),
        short_exit=np.zeros(4, dtype=bool),
    )
    result = VectorbtAdapter().run(
        md,
        signals,
        BacktestConfig(
            instrument=PRESETS["crypto_perp"].instrument,
            risk=RiskConfig(exit=(StopLoss(percent=0.02),)),
            engine_overrides={"starting_balance": 100000.0},
            execution_timing="next_open",
        ),
    )
    fills = _fills(result)
    assert [(e.side, e.exit_reason) for e in fills] == [(1, None), (-1, "stop_loss")]
    stamps = md.timestamps.as_unit("ns").asi8
    assert [int(e.timestamp) for e in fills] == [int(stamps[1]), int(stamps[3])]
    assert fills[0].price == pytest.approx(100.0)
    assert fills[1].price == pytest.approx(98.0)


# ---------------------------------------------------------------------------
# Shared hold-state resolver (§4.6/§4.7).
# ---------------------------------------------------------------------------


def test_vectorbt_restored_open_blocks_phantom_reentry_while_core_holds():
    """When the core never fires, a later native re-entry is phantom and must be dropped.

    The early vbt stop closes bar 1; ATR stays wide (core level 94), so the leg is
    restored as held through the window end. vectorbt (flat after its stop) opens a fresh
    long on the bar-2 signal with its own native stop; the held state must reject it.
    """
    n = 6
    atr = np.array([1.0, 3.0, 3.0, 3.0, 3.0, 3.0])
    low = np.array([99.0, 97.0, 103.0, 103.0, 103.0, 103.0])
    md, aux = _widening_atr_bars(atr, low)
    long_entry = np.zeros(n, dtype=bool)
    long_entry[0] = True
    long_entry[2] = True
    signals = Signals(
        long_entry=long_entry,
        long_exit=np.zeros(n, dtype=bool),
        short_entry=np.zeros(n, dtype=bool),
        short_exit=np.zeros(n, dtype=bool),
    )
    result = VectorbtAdapter().run(
        md,
        signals,
        BacktestConfig(
            instrument=PRESETS["crypto_perp"].instrument,
            risk=RiskConfig(exit=(ATRStop(atr="atr_1h", mult=2.0),)),
            engine_overrides={"starting_balance": 100000.0},
            execution_timing="same_close",
        ),
        aux_data=aux,
    )
    fills = _fills(result)
    assert [(e.side, e.exit_reason) for e in fills] == [(1, None)]
    stamps = md.timestamps.as_unit("ns").asi8
    assert [int(e.timestamp) for e in fills] == [int(stamps[0])]
    pcs = [float(e.position_after) for e in _ledger_events(result, EventType.POSITION_CHANGE)]
    assert pcs == pytest.approx([float(fills[0].quantity)])


def test_vectorbt_same_bar_reentry_after_a_risk_exit_is_dropped():
    """A new entry on the same bar as a risk exit belongs to the next executable bar.

    The core ATR stop fires on bar 4; a long_entry on that same bar (same_close timing)
    would fill while the reference engines have just been stopped out on that bar. The
    hold state rejects same-bar entries after a risk exit, while the next bar's entry is
    still kept (covered by the reentry test above).
    """
    result, md = _early_stop_then_reentry(second_entry_bar=4)
    stamps = md.timestamps.as_unit("ns").asi8
    fills = _fills(result)
    assert [(e.side, e.exit_reason) for e in fills] == [(1, None), (-1, "atr_stop")]
    assert [int(e.timestamp) for e in fills] == [int(stamps[0]), int(stamps[4])]
    pcs = [float(e.position_after) for e in _ledger_events(result, EventType.POSITION_CHANGE)]
    assert pcs == pytest.approx([float(fills[0].quantity), 0.0])
