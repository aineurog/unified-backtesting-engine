"""Shared-capital portfolio two-timeframe execution (§6.1, §8).

Drives ``ube.run(..., execution_data=...)`` with a ``{symbol: MarketData}`` mapping (the
portfolio shape), through the real adapters:

* the degenerate case where every leg's execution grid *is* its signal grid is
  byte-identical to the single-grid portfolio run (trades + combined equity), and the
  caller's ``warmup_bars`` is preserved across the union-grid translation;
* a coarsened market per leg proves the risk path resolves intrabar: each leg's stop
  exits on a fine bar the coarse grid cannot express;
* the experiment-log provenance folds both grids per leg;
* a key mismatch, or a two-grid run on the legacy (non-``PortfolioConfig``) mapping path,
  is rejected up-front.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import ube
from ube.core.config import BacktestConfig, SignalConfig
from ube.core.data import MarketData
from ube.core.errors import ConfigError, DataShapeError
from ube.core.instrument import Instrument
from ube.core.portfolio import EqualWeight, PortfolioConfig
from ube.core.risk import RiskConfig, SizeModel
from ube.core.risk.exits import TrailingStop
from ube.core.signals import from_target
from ube.testing.synthetic import synthetic_bars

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


def _instruments() -> tuple[Instrument, Instrument]:
    btc = Instrument("BTC-USDT", asset_class="crypto_perp", settlement_currency="USDT")
    eth = Instrument("ETH-USDT", asset_class="crypto_perp", settlement_currency="USDT")
    return btc, eth


def _portfolio() -> PortfolioConfig:
    return PortfolioConfig(
        instruments=_instruments(),
        base_currency="USDT",
        allocation=EqualWeight(),
    )


def _config(engine: str, **overrides) -> BacktestConfig:
    portfolio = _portfolio()
    base = dict(
        instrument=portfolio.instruments[0],
        base_currency=portfolio.base_currency,
        portfolio=portfolio,
        risk=RiskConfig(sizing=SizeModel(kind="all_in")),
        signal=SignalConfig(on_opposite_signal="reverse"),
        engine=engine,
        engine_overrides=dict(_OVERRIDES),
        compute_stats=False,
    )
    base.update(overrides)
    return BacktestConfig(**base)


def _run(data, signals, config, *, execution_data=None, log_path):
    return ube.run(
        data,
        signals,
        config,
        execution_data=execution_data,
        log_path=str(log_path),
    )


def _trade_rows(result):
    return [
        (
            t.instrument_id,
            t.side,
            t.entry_timestamp,
            t.exit_timestamp,
            round(t.entry_price, 6),
            round(t.exit_price, 6),
            t.exit_reason,
        )
        for t in result.trades
    ]


def _top_level_signals(n: int) -> dict[str, object]:
    values = np.zeros(n, dtype=np.int64)
    values[2:5] = 1
    values[9:12] = 1
    values[16:20] = 1
    return {symbol: from_target(values) for symbol in ("BTC-USDT", "ETH-USDT")}


def _coarsened(
    k: int = 4, n_coarse: int = 10, seed_btc: int = 5, seed_eth: int = 7
):
    """Two fine legs aggregated to a shared coarse signal grid, with an all-in signal."""
    fine_btc = synthetic_bars("crypto_perp", seed=seed_btc, n_bars=n_coarse * k, freq="1h")
    fine_eth = synthetic_bars("crypto_perp", seed=seed_eth, n_bars=n_coarse * k, freq="1h")
    coarse = {
        "BTC-USDT": _coarsen(fine_btc, k),
        "ETH-USDT": _coarsen(fine_eth, k),
    }
    fine = {"BTC-USDT": fine_btc, "ETH-USDT": fine_eth}
    signals = {
        symbol: from_target(np.ones(n_coarse, dtype=int)) for symbol in coarse
    }
    return fine, coarse, signals


# ---------------------------------------------------------------------------
# Degenerate case: execution grid == signal grid per leg → single-grid parity.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("engine", ["vectorbt", "backtrader"])
def test_fine_equals_coarse_portfolio_is_identical(engine, tmp_path):
    n = 20
    coarse = {
        "BTC-USDT": synthetic_bars("crypto_perp", seed=11, n_bars=n),
        "ETH-USDT": synthetic_bars("crypto_perp", seed=13, n_bars=n),
    }
    signals = _top_level_signals(n)
    cfg = _config(engine, warmup_bars=3)

    legacy = _run(coarse, signals, cfg, log_path=tmp_path / "legacy.sqlite")
    two = _run(
        coarse,
        signals,
        cfg,
        execution_data=coarse,
        log_path=tmp_path / "two.sqlite",
    )

    assert _trade_rows(two) == _trade_rows(legacy)
    assert np.array_equal(
        np.asarray(two.equity_curve.equity), np.asarray(legacy.equity_curve.equity)
    )
    # Both legs traded, so the fold is genuinely multi-instrument.
    assert {t.instrument_id for t in two.trades} == set(coarse)
    # The caller's config — including the untranslated warm-up — is what is reported.
    assert two.config == cfg
    assert two.config.warmup_bars == 3


# ---------------------------------------------------------------------------
# Coarsened market: each leg's stop resolves intrabar on the fine grid.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("engine", ["vectorbt", "backtrader"])
def test_trailing_stop_resolves_on_a_fine_bar_per_leg(engine, tmp_path):
    # Seeds 6 / 23 (see test_two_grid._coarsened): each leg's entry fine bar stays inside
    # the 1% trail, so each stop resolves on a later fine bar — not the shared coarse one.
    fine, coarse, signals = _coarsened(seed_btc=6, seed_eth=23)
    cfg = _config(
        engine,
        execution_timing="next_open",
        risk=RiskConfig(sizing=SizeModel(kind="all_in"), exit=(TrailingStop(0.01),)),
    )

    legacy = _run(coarse, signals, cfg, log_path=tmp_path / "legacy.sqlite")
    two = _run(
        coarse,
        signals,
        cfg,
        execution_data=fine,
        log_path=tmp_path / "two.sqlite",
    )

    assert two.trades, "expected the one-shot positions to trigger their trailing stop"
    fine_ns = {s: set(fine[s].index.asi8.tolist()) for s in fine}
    coarse_ns = {s: set(coarse[s].index.asi8.tolist()) for s in coarse}
    for trade in two.trades:
        # The stop is simulated on the execution grid: it exits on a *fine* bar that is
        # not a coarse bar.
        assert trade.exit_reason == "trailing_stop"
        assert trade.exit_timestamp in fine_ns[trade.instrument_id]
        assert trade.exit_timestamp not in coarse_ns[trade.instrument_id]

    # At least one leg exits at a level the coarse grid cannot represent.
    legacy_pairs = {(t.instrument_id, t.exit_timestamp, t.exit_price) for t in legacy.trades}
    two_pairs = {(t.instrument_id, t.exit_timestamp, t.exit_price) for t in two.trades}
    assert two_pairs != legacy_pairs


# ---------------------------------------------------------------------------
# Provenance folds both grids, per leg.
# ---------------------------------------------------------------------------


def test_provenance_folds_both_grids():
    from ube.core.experiment_log import PortfolioDataReference

    fine, coarse, _ = _coarsened()
    instruments = _portfolio().instrument_map
    ref = PortfolioDataReference.from_two_grid_mapping(coarse, fine, instruments)

    assert len(ref.content_hash) == 64
    assert ref.symbols == ("BTC-USDT", "ETH-USDT")
    # Span/row-count describe the execution grids the engine actually ran on.
    assert ref.row_count == sum(fine[s].n_bars for s in fine)

    # Changing only ONE leg's execution grid changes the combined digest.
    fine2 = dict(fine)
    eth = fine["ETH-USDT"]
    fine2["ETH-USDT"] = MarketData(
        open=eth.open,
        high=eth.high + 5.0,
        low=eth.low,
        close=eth.close,
        volume=eth.volume,
        index=eth.index,
    )
    assert ref.content_hash != PortfolioDataReference.from_two_grid_mapping(
        coarse, fine2, instruments
    ).content_hash


# ---------------------------------------------------------------------------
# Boundary and run-mode validation.
# ---------------------------------------------------------------------------


def test_execution_data_key_mismatch_is_rejected(tmp_path):
    fine, coarse, signals = _coarsened()
    partial = {"BTC-USDT": fine["BTC-USDT"]}
    cfg = _config("vectorbt", execution_timing="next_open")
    with pytest.raises(ConfigError, match="same instruments"):
        _run(coarse, signals, cfg, execution_data=partial, log_path=tmp_path / "x.sqlite")


def test_legacy_mapping_two_grid_is_rejected(tmp_path):
    fine, coarse, signals = _coarsened()
    # No PortfolioConfig → the legacy mapping path, which has no two-grid translation.
    cfg = _config("vectorbt", portfolio=None, execution_timing="next_open")
    assert cfg.portfolio is None
    with pytest.raises(ConfigError, match="PortfolioConfig"):
        _run(coarse, signals, cfg, execution_data=fine, log_path=tmp_path / "x.sqlite")


def test_non_mapping_portfolio_execution_data_is_rejected(tmp_path):
    _, coarse, signals = _coarsened()
    single = synthetic_bars("crypto_perp", seed=5, n_bars=40, freq="1h")
    cfg = _config("vectorbt", execution_timing="next_open")
    with pytest.raises(ConfigError, match="mapping"):
        _run(coarse, signals, cfg, execution_data=single, log_path=tmp_path / "x.sqlite")


def test_misaligned_portfolio_execution_data_is_rejected(tmp_path):
    fine, coarse, signals = _coarsened()
    shifted = {}
    for symbol, md in fine.items():
        shifted[symbol] = MarketData(
            open=md.open,
            high=md.high,
            low=md.low,
            close=md.close,
            volume=md.volume,
            index=md.index + pd.Timedelta(minutes=30),
        )
    cfg = _config("vectorbt", execution_timing="next_open")
    with pytest.raises(DataShapeError):
        _run(coarse, signals, cfg, execution_data=shifted, log_path=tmp_path / "x.sqlite")
