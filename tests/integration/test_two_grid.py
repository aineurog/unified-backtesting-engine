"""End-to-end two-timeframe execution tests (§6.1, §8) on the built-in engines.

Drives ``ube.run(..., execution_data=...)`` through the real adapters:

* a degenerate run where the execution grid *is* the signal grid is byte-identical to a
  single-grid run, for every ``execution_timing`` — the translation must not perturb the
  fills when the two grids coincide;
* a coarsened market (fine hourly bars aggregated into 4h signal bars) proves the risk
  path resolves *intrabar*: the entry matches the single-grid fill exactly, while a
  trailing stop exits on a fine bar at a fine-level price the coarse grid cannot express;
* time exits: the wall-clock ``duration`` form works on two grids, the ``bars`` form is
  rejected;
* a coarse-length aux array is projected onto the execution grid (an ATR stop fires);
* misaligned execution data and portfolio runs are rejected;
* the caller's ``config`` is what the result reports, not the internally rewritten one.
"""

from __future__ import annotations

from datetime import timedelta

import numpy as np
import pandas as pd
import pytest

import ube
from tests._engines import engine_is_installed
from ube.core.config import BacktestConfig
from ube.core.data import MarketData
from ube.core.errors import ConfigError, DataShapeError
from ube.core.risk import RiskConfig
from ube.core.risk.exits import ATRStop, TimeExit, TrailingStop
from ube.core.signals import from_target
from ube.testing.synthetic import PRESETS, synthetic_bars

_INSTRUMENT = PRESETS["crypto_perp"].instrument
_OVERRIDES = {"starting_balance": 100000.0, "funding_interval_hours": 1.0}


def _coarsen(fine: MarketData, k: int) -> MarketData:
    """Aggregate every ``k`` fine bars into one coarse bar sharing the fine boundaries."""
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


def _config(**overrides) -> BacktestConfig:
    base = dict(
        instrument=_INSTRUMENT,
        engine_overrides=dict(_OVERRIDES),
        compute_stats=False,
    )
    base.update(overrides)
    return BacktestConfig(**base)


def _run(data, signals, config, *, execution_data=None, aux_data=None, log_path):
    return ube.run(
        data,
        signals,
        config,
        aux_data=aux_data,
        execution_data=execution_data,
        log_path=str(log_path),
    )


def _trade_rows(result):
    return [
        (
            t.side,
            t.entry_timestamp,
            t.exit_timestamp,
            round(t.entry_price, 6),
            round(t.exit_price, 6),
            t.exit_reason,
        )
        for t in result.trades
    ]


# ---------------------------------------------------------------------------
# Degenerate case: execution grid == signal grid → byte-identical to one grid.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("engine", ["vectorbt", "backtrader"])
@pytest.mark.parametrize("timing", ["next_open", "next_close", "same_close"])
def test_fine_equals_coarse_is_identical_to_single_grid(engine, timing, tmp_path):
    md = synthetic_bars("crypto_perp", seed=11, n_bars=12)
    signals = from_target(np.array([1, 1, 1, 0, 0, 1, 1, 0, 0, 0, 0, 0]))
    cfg = _config(engine=engine, execution_timing=timing)

    legacy = _run(md, signals, cfg, log_path=tmp_path / "legacy.sqlite")
    two = _run(md, signals, cfg, execution_data=md, log_path=tmp_path / "two.sqlite")

    assert _trade_rows(two) == _trade_rows(legacy)
    assert np.array_equal(
        np.asarray(two.equity_curve.equity), np.asarray(legacy.equity_curve.equity)
    )
    # The caller's config is restored, not the translated adapter config.
    assert two.config == cfg
    assert two.config.execution_timing == timing


# ---------------------------------------------------------------------------
# Coarsened market: the stop resolves intrabar on the fine grid.
# ---------------------------------------------------------------------------


def _coarsened(k: int = 4, n_coarse: int = 10, seed: int = 5):
    fine = synthetic_bars("crypto_perp", seed=seed, n_bars=n_coarse * k, freq="1h")
    coarse = _coarsen(fine, k)
    signals = from_target(np.ones(n_coarse, dtype=int))
    return fine, coarse, signals


@pytest.mark.parametrize("engine", ["vectorbt", "backtrader"])
def test_trailing_stop_resolves_on_a_fine_bar_not_the_coarse_bar(engine, tmp_path):
    # Seed 6: the position's *entry* fine bar stays inside the 1% trail (so the entry-bar
    # check under next_open does not close it there), while a later fine bar within the
    # same coarse bar breaches — the intrabar path only the execution grid can resolve.
    fine, coarse, signals = _coarsened(seed=6)
    cfg = _config(
        engine=engine,
        execution_timing="next_open",
        risk=RiskConfig(exit=(TrailingStop(0.01),)),
    )

    legacy = _run(coarse, signals, cfg, log_path=tmp_path / "legacy.sqlite")
    two = _run(coarse, signals, cfg, execution_data=fine, log_path=tmp_path / "two.sqlite")

    (legacy_trade,) = legacy.trades
    (two_trade,) = two.trades

    # Entry is a decision on the signal grid → identical fill on both runs.
    assert two_trade.entry_timestamp == legacy_trade.entry_timestamp
    assert two_trade.entry_price == legacy_trade.entry_price

    # The stop, however, is simulated on the execution grid: it exits on a *fine* bar that
    # is not a coarse bar, at a different level the coarse bars cannot represent.
    fine_ns = set(fine.index.asi8.tolist())
    coarse_ns = set(coarse.index.asi8.tolist())
    assert two_trade.exit_timestamp in fine_ns
    assert two_trade.exit_timestamp not in coarse_ns
    assert two_trade.exit_reason == "trailing_stop"
    assert legacy_trade.exit_reason == "trailing_stop"
    assert (two_trade.exit_timestamp, two_trade.exit_price) != (
        legacy_trade.exit_timestamp,
        legacy_trade.exit_price,
    )


def test_wall_clock_time_exit_works_on_two_grids(tmp_path):
    fine, coarse, signals = _coarsened()
    cfg = _config(
        execution_timing="next_open",
        risk=RiskConfig(exit=(TimeExit(duration=timedelta(hours=6)),)),
    )
    two = _run(
        coarse, signals, cfg, execution_data=fine, log_path=tmp_path / "two.sqlite"
    )
    (trade,) = two.trades
    assert trade.exit_reason == "time_exit"
    assert trade.exit_timestamp in set(fine.index.asi8.tolist())


def test_bar_time_exit_is_rejected_on_two_grids(tmp_path):
    fine, coarse, signals = _coarsened()
    cfg = _config(
        execution_timing="next_open",
        risk=RiskConfig(exit=(TimeExit(bars=2),)),
    )
    with pytest.raises(ConfigError, match="TimeExit"):
        _run(coarse, signals, cfg, execution_data=fine, log_path=tmp_path / "two.sqlite")


# ---------------------------------------------------------------------------
# Aux projection: a signal-grid-length aux array lands on the execution grid.
# ---------------------------------------------------------------------------


def test_coarse_aux_array_is_projected_and_an_atr_stop_fires(tmp_path):
    fine, coarse, signals = _coarsened()
    # A coarse-length ATR array would be the wrong length for the fine grid; the kernel
    # projects it first, so the adapter sees one value per execution bar.
    aux = {"atr": np.full(coarse.n_bars, 300.0)}
    cfg = _config(
        execution_timing="next_open",
        risk=RiskConfig(exit=(ATRStop(atr="atr", mult=1.0),)),
    )
    two = _run(
        coarse, signals, cfg, execution_data=fine, aux_data=aux, log_path=tmp_path / "two.sqlite"
    )
    (trade,) = two.trades
    assert trade.exit_reason == "atr_stop"
    assert trade.exit_timestamp in set(fine.index.asi8.tolist())


# ---------------------------------------------------------------------------
# Boundary and run-mode validation.
# ---------------------------------------------------------------------------


def test_misaligned_execution_data_is_rejected(tmp_path):
    fine, coarse, signals = _coarsened()
    shifted = MarketData(
        open=fine.open,
        high=fine.high,
        low=fine.low,
        close=fine.close,
        volume=fine.volume,
        index=fine.index + pd.Timedelta(minutes=30),
    )
    cfg = _config(execution_timing="next_open")
    with pytest.raises(DataShapeError):
        _run(coarse, signals, cfg, execution_data=shifted, log_path=tmp_path / "two.sqlite")


def test_execution_data_on_a_portfolio_run_is_rejected(tmp_path):
    fine, coarse, signals = _coarsened()
    cfg = _config(execution_timing="next_open", base_currency="USD")
    with pytest.raises(ConfigError, match="execution_data"):
        ube.run(
            {_INSTRUMENT.symbol: coarse},
            {_INSTRUMENT.symbol: signals},
            cfg,
            execution_data=fine,
            log_path=str(tmp_path / "portfolio.sqlite"),
        )


# ---------------------------------------------------------------------------
# Experiment-log provenance folds both grids.
# ---------------------------------------------------------------------------


def test_provenance_folds_both_grids():
    from ube.core.experiment_log import DataReference
    from ube.run import _two_grid_reference

    fine, coarse, _ = _coarsened()
    ref = _two_grid_reference(coarse, fine, _INSTRUMENT)
    fine_ref = DataReference.from_market_data(fine, _INSTRUMENT)

    assert len(ref.content_hash) == 64
    assert ref.instrument is _INSTRUMENT
    # The execution grid is what the engine ran on, so its span/bar-count is reported.
    assert ref.row_count == fine_ref.row_count
    assert ref.date_range == fine_ref.date_range

    # Changing only the execution grid (the signal grid is unchanged) changes the digest.
    fine2 = MarketData(
        open=fine.open,
        high=fine.high + 5.0,
        low=fine.low,
        close=fine.close,
        volume=fine.volume,
        index=fine.index,
    )
    assert _two_grid_reference(coarse, fine2, _INSTRUMENT).content_hash != ref.content_hash


# ---------------------------------------------------------------------------
# Nautilus: same contract, no partial-fill dependency on the direction of the stop.
# ---------------------------------------------------------------------------


_needs_nautilus = pytest.mark.skipif(
    not engine_is_installed("nautilus"), reason="nautilus-trader not installed"
)
_FUTURES = PRESETS["futures"].instrument


def _nautilus_config(**overrides) -> BacktestConfig:
    # The nautilus adapter rejects ``funding_interval_hours`` as an unknown override, so a
    # nautilus run never carries the crypto funding tweak the other cases set.
    base = dict(
        instrument=_FUTURES,
        engine="nautilus",
        engine_overrides={"starting_balance": 100000.0},
        compute_stats=False,
    )
    base.update(overrides)
    return BacktestConfig(**base)


@_needs_nautilus
def test_nautilus_fine_equals_coarse_is_identical(tmp_path):
    md = synthetic_bars("futures", seed=7, n_bars=12)
    signals = from_target(np.array([0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0]))
    cfg = _nautilus_config()

    legacy = _run(md, signals, cfg, log_path=tmp_path / "legacy.sqlite")
    two = _run(md, signals, cfg, execution_data=md, log_path=tmp_path / "two.sqlite")

    assert _trade_rows(two) == _trade_rows(legacy)
    assert np.array_equal(
        np.asarray(two.equity_curve.equity), np.asarray(legacy.equity_curve.equity)
    )
    assert two.config == cfg


@_needs_nautilus
def test_nautilus_trailing_stop_resolves_on_a_fine_bar(tmp_path):
    # 1%-trailing on futures: the coarse grid closes on a coarse bar, while the fine grid
    # catches the intrabar drawdown and exits on a fine bar the coarse grid lacks. Seed 6
    # keeps the entry fine bar inside the trail (so the entry-bar check does not fire it).
    k = 4
    n_coarse = 12
    fine = synthetic_bars("futures", seed=6, n_bars=n_coarse * k, freq="1h")
    coarse = _coarsen(fine, k)
    signals = from_target(np.ones(n_coarse, dtype=int))
    cfg = _nautilus_config(
        execution_timing="next_open", risk=RiskConfig(exit=(TrailingStop(0.01),))
    )

    legacy = _run(coarse, signals, cfg, log_path=tmp_path / "legacy.sqlite")
    two = _run(coarse, signals, cfg, execution_data=fine, log_path=tmp_path / "two.sqlite")

    fine_ns = set(fine.index.asi8.tolist())
    coarse_ns = set(coarse.index.asi8.tolist())
    assert two.trades, "the fine grid must resolve the intrabar stop"
    for trade in two.trades:
        assert trade.exit_reason == "trailing_stop"
        assert int(trade.exit_timestamp) in fine_ns
        assert int(trade.exit_timestamp) not in coarse_ns
    # The coarse grid cannot express that exit — it holds or exits elsewhere.
    assert not any(int(t.exit_timestamp) not in coarse_ns for t in legacy.trades)
