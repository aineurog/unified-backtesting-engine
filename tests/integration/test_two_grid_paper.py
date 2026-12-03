"""Paper-trading two-timeframe execution (§6.1, §8, §9) across all three backends.

Paper reuses the backtest two-grid kernel: :func:`ube.papertrading.step` translates the
signal-grid slice onto its execution grid with ``build_execution_plan`` and then drives the
*unchanged* backend (vectorbt, backtrader, nautilus) on that fine grid. These tests pin:

* degenerate parity — ``execution_data == data`` is byte-identical to a single-grid paper
  step (same trades, same ledger events) for every engine;
* intrabar resolution — a two-grid paper step exits on a *fine* bar the coarse grid cannot
  express, and for the window-replay backends the paper trade reproduces the backtest
  two-grid trade exactly;
* the streaming paths — ``run_auto`` over the full slice, and incremental growing-prefix
  polls, reproduce the one-shot ``step`` for every engine (including nautilus's incremental
  backend);
* boundary validation — portfolio paper, a signal-bar ``TimeExit``, and misaligned
  execution data are all rejected.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import ube
import ube.papertrading as paper
from ube.core.config import BacktestConfig, SignalConfig
from ube.core.data import MarketData
from ube.core.errors import ConfigError, DataShapeError
from ube.core.instrument import Instrument
from ube.core.ledger import trades as ledger_trades
from ube.core.portfolio import EqualWeight, PortfolioConfig
from ube.core.risk import RiskConfig, TrailingStop
from ube.core.risk.exits import TimeExit
from ube.core.signals import from_target
from ube.papertrading.config import PaperConfig
from ube.testing.synthetic import PRESETS, synthetic_bars

_INSTRUMENT = PRESETS["crypto_perp"].instrument
_ENGINES = ["vectorbt", "backtrader", "nautilus"]
_OVERRIDES = {"starting_balance": 100000.0}


def _coarsen(fine: MarketData, k: int) -> MarketData:
    n = fine.n_bars // k
    return MarketData(
        open=fine.open.reshape(n, k)[:, 0].copy(),
        high=fine.high.reshape(n, k).max(axis=1),
        low=fine.low.reshape(n, k).min(axis=1),
        close=fine.close.reshape(n, k)[:, -1].copy(),
        volume=fine.volume.reshape(n, k).sum(axis=1),
        index=fine.index[::k],
    )


def _prefix(md: MarketData, m: int) -> MarketData:
    return MarketData(
        open=md.open[:m],
        high=md.high[:m],
        low=md.low[:m],
        close=md.close[:m],
        volume=md.volume[:m],
        index=md.index[:m],
    )


def _base(engine: str, *, exit=()) -> BacktestConfig:
    return BacktestConfig(
        instrument=_INSTRUMENT,
        engine=engine,
        engine_overrides=dict(_OVERRIDES),
        signal=SignalConfig(on_opposite_signal="reverse"),
        risk=RiskConfig(exit=tuple(exit)),
        execution_timing="next_open",
        compute_stats=False,
    )


def _cfg(engine: str, *, exit=()) -> PaperConfig:
    return PaperConfig(
        base=_base(engine, exit=exit), engine=engine, starting_balance=100000.0
    )


def _paper_trades(state):
    return ledger_trades(state.ledger, instruments={_INSTRUMENT.symbol: _INSTRUMENT})


def _desc(trades):
    return [
        (
            round(t.entry_price, 6),
            round(t.exit_price, 6),
            int(t.entry_timestamp),
            int(t.exit_timestamp),
            t.exit_reason,
        )
        for t in trades
    ]


def _ledger_desc(state):
    return [(e.event_type, int(e.timestamp)) for e in state.ledger.events]


def _run_paper(engine: str, data, signals, *, execution_data=None, exit=()):
    cfg = _cfg(engine, exit=exit)
    state = paper.init(cfg)
    state, _ = paper.step(data, signals, state, cfg, execution_data=execution_data)
    return state


def _coarsened(k: int = 4, n_coarse: int = 10, seed: int = 5):
    fine = synthetic_bars("crypto_perp", seed=seed, n_bars=n_coarse * k, freq="1h")
    coarse = _coarsen(fine, k)
    signals = from_target(np.ones(n_coarse, dtype=int))
    return fine, coarse, signals


# ---------------------------------------------------------------------------
# Degenerate case: execution grid == signal grid → single-grid parity.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("engine", _ENGINES)
def test_paper_fine_equals_coarse_is_identical(engine):
    md = synthetic_bars("crypto_perp", seed=11, n_bars=20)
    signals = from_target(np.array([1, 1, 1, 0, 0, 1, 1, 0, 0, 0] * 2))

    single = _run_paper(engine, md, signals)
    two = _run_paper(engine, md, signals, execution_data=md)

    assert _desc(_paper_trades(two)) == _desc(_paper_trades(single))
    assert _ledger_desc(two) == _ledger_desc(single)


# ---------------------------------------------------------------------------
# Coarsened market: the stop resolves intrabar on the fine grid.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("engine", _ENGINES)
def test_paper_trailing_stop_resolves_on_a_fine_bar(engine):
    # Seed 6 (see test_two_grid._coarsened): the entry fine bar stays inside the 1% trail,
    # so a later fine bar — not the shared coarse boundary — is where the stop resolves.
    fine, coarse, signals = _coarsened(seed=6)
    state = _run_paper(
        engine, coarse, signals, execution_data=fine, exit=(TrailingStop(0.01),)
    )
    fine_ns = set(fine.index.asi8.tolist())
    coarse_ns = set(coarse.index.asi8.tolist())

    trades = _paper_trades(state)
    assert trades, "expected the one-shot position to trigger its trailing stop"
    for trade in trades:
        assert trade.exit_reason == "trailing_stop"
        assert int(trade.exit_timestamp) in fine_ns
        assert int(trade.exit_timestamp) not in coarse_ns


@pytest.mark.parametrize("engine", ["vectorbt", "backtrader"])
def test_paper_two_grid_matches_backtest_two_grid(engine):
    """The window-replay paper backends reuse the backtest adapter, so they must agree
    with the backtest two-grid trade exactly (same fills, same intrabar exit)."""
    fine, coarse, signals = _coarsened()
    paper_state = _run_paper(
        engine, coarse, signals, execution_data=fine, exit=(TrailingStop(0.01),)
    )
    backtest = ube.run(
        coarse,
        signals,
        _base(engine, exit=(TrailingStop(0.01),)),
        execution_data=fine,
    )
    assert _desc(_paper_trades(paper_state)) == _desc(backtest.trades)


# ---------------------------------------------------------------------------
# Streaming: run_auto (full slice + incremental) reproduces the one-shot step.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("engine", _ENGINES)
def test_paper_run_auto_two_grid_matches_step(engine):
    fine, coarse, signals = _coarsened()

    once = _run_paper(
        engine, coarse, signals, execution_data=fine, exit=(TrailingStop(0.01),)
    )

    cfg = _cfg(engine, exit=(TrailingStop(0.01),))
    auto_state = paper.init(cfg)
    paper.run_auto(
        coarse, lambda window: 1, cfg, state=auto_state, execution_data=fine
    )

    assert _desc(_paper_trades(auto_state)) == _desc(_paper_trades(once))


@pytest.mark.parametrize("engine", _ENGINES)
def test_paper_incremental_stream_matches_one_shot(engine):
    fine, coarse, signals = _coarsened()
    once = _run_paper(
        engine, coarse, signals, execution_data=fine, exit=(TrailingStop(0.01),)
    )

    cfg = _cfg(engine, exit=(TrailingStop(0.01),))
    state = paper.init(cfg)
    n_coarse = coarse.n_bars
    for m in range(2, n_coarse + 1, 2):
        paper.run_auto(
            _prefix(coarse, m),
            lambda window: 1,
            cfg,
            state=state,
            execution_data=_prefix(fine, m * (fine.n_bars // n_coarse)),
        )

    assert _desc(_paper_trades(state)) == _desc(_paper_trades(once))


# ---------------------------------------------------------------------------
# Boundary validation.
# ---------------------------------------------------------------------------


def test_bar_time_exit_is_rejected_on_paper_two_grid():
    fine, coarse, signals = _coarsened()
    cfg = _cfg("vectorbt", exit=(TimeExit(bars=2),))
    state = paper.init(cfg)
    with pytest.raises(ConfigError, match="TimeExit"):
        paper.step(coarse, signals, state, cfg, execution_data=fine)


def test_misaligned_execution_data_is_rejected_on_paper_two_grid():
    fine, coarse, signals = _coarsened()
    shifted = MarketData(
        open=fine.open,
        high=fine.high,
        low=fine.low,
        close=fine.close,
        volume=fine.volume,
        index=fine.index + pd.Timedelta(minutes=30),
    )
    cfg = _cfg("vectorbt")
    state = paper.init(cfg)
    with pytest.raises(DataShapeError):
        paper.step(coarse, signals, state, cfg, execution_data=shifted)


def test_portfolio_paper_two_grid_is_rejected():
    fine, coarse, signals = _coarsened()
    btc = _INSTRUMENT
    eth = Instrument("ETH-USDT", asset_class="crypto_perp", settlement_currency="USDT")
    portfolio = PortfolioConfig(
        instruments=(btc, eth), base_currency="USDT", allocation=EqualWeight()
    )
    base = BacktestConfig(
        instrument=btc,
        base_currency="USDT",
        portfolio=portfolio,
        engine="vectorbt",
        engine_overrides=dict(_OVERRIDES),
        signal=SignalConfig(on_opposite_signal="reverse"),
        compute_stats=False,
    )
    cfg = PaperConfig(base=base, engine="vectorbt", starting_balance=100000.0)
    data = {btc.symbol: coarse, eth.symbol: coarse}
    sig = {btc.symbol: signals, eth.symbol: signals}
    state = paper.init_portfolio(cfg)
    with pytest.raises(ConfigError, match="portfolio paper"):
        paper.step(
            data,
            sig,
            state,
            cfg,
            execution_data={btc.symbol: fine, eth.symbol: fine},
        )
