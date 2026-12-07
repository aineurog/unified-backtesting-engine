# Unified Backtesting Engine

[![PyPI version](https://img.shields.io/pypi/v/unified-backtesting-engine.svg)](https://pypi.org/project/unified-backtesting-engine/)
[![Python versions](https://img.shields.io/pypi/pyversions/unified-backtesting-engine.svg)](https://pypi.org/project/unified-backtesting-engine/)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](https://github.com/aineurog/unified-backtesting-engine/blob/main/LICENSE)
[![CI](https://github.com/aineurog/unified-backtesting-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/aineurog/unified-backtesting-engine/actions/workflows/ci.yml)
[![Docs](https://readthedocs.org/projects/unified-backtesting-engine/badge/?version=latest)](https://unified-backtesting-engine.readthedocs.io/)

**One contract. One ledger. Every engine.**

UBE puts a single, engine-agnostic interface around **VectorBT**, **Backtrader**, and
**NautilusTrader**. You describe bars, signals, sizing, exits, and costs once; UBE runs
the strategy on any supported engine and returns the same canonical result — an
append-only event ledger, trades, positions, equity, a benchmark, and a full statistics
profile.

It is not a unified strategy language. Each engine keeps its native execution model.
UBE standardizes what goes in, what comes out, and the risk layer in between.

> **Status:** pre-release. The public API may change between minor versions until 1.0.
> Python 3.11–3.13 are supported.

## Why UBE

Backtesting engines disagree about everything: how signals are shaped, when a decision
fills, how stops are simulated, what a "result" contains. Comparing strategies across
engines becomes an integration project.

UBE fixes the boundary, not the engines:

- **One input contract** — validated OHLCV bars, four-column entry/exit signals, one
  immutable `BacktestConfig`.
- **One risk layer** — five sizing models and eight exit types implemented once in core,
  then translated into each engine.
- **One output** — a canonical event ledger from which trades, positions, equity curves,
  trade tables, benchmarks, and statistics are derived.
- **One statistics pipeline** — [StratStat](https://pypi.org/project/stratstat/) computes
  the four-tier profile (returns, trades, exposure, benchmark) on every run.
- **Paper trading everywhere** — the same configuration and ledger semantics for all three
  backends, with resumable SQLite state and idempotent bar cursors.
- **Honest reproducibility** — every run is recorded to a local experiment log with data
  and result fingerprints.

## Features

| Area | What you get |
|---|---|
| **Data** | `MarketData` standardizes DataFrames, dicts, records, and `(n, 5)` arrays to tz-aware UTC bars; calendar-aware session validation; time, volume, dollar, tick, or irregular bars. |
| **Signals** | Canonical `long_entry` / `long_exit` / `short_entry` / `short_exit` actions, `-1/0/1` target conversion, callable strategies, explicit flip encoding, long-only asset rules. |
| **Execution timing** | `next_open` (default), `next_close`, or `same_close`, measured consistently across engines. |
| **Risk** | `fixed_fraction`, `fixed_units`, `volatility_target`, `all_in`, `equal_weight` sizing with buying-power checks; stops, take-profits, ATR stops, trailing and chandelier exits, time exits, scale-out, and deterministic same-bar precedence. |
| **Costs** | Commission, slippage, funding, and borrow with asset-class defaults and per-instrument schedules. |
| **Portfolios** | Several instruments trading from one shared capital pool, static equal/fixed weights, FX-converted combined equity, per-instrument breakdown, and a portfolio benchmark. |
| **Two-timeframe execution** | Decisions and indicators stay on coarse signal bars; fills and the entire risk path resolve on a finer execution grid. |
| **Paper trading** | `init` / `step` / `run_auto` over supplied bars for VectorBT, Backtrader, and NautilusTrader; persistent state, deferred decisions, duplicate-bar protection. |
| **Results** | Frozen `BacktestResult` with ledger, trades, positions, equity curves, trade table, benchmark, and eager `stats`. |
| **Extensibility** | Register adapters in-process with `ube.register_engine(...)` or ship them as `ube.engines` / `ube.paper_engines` entry points. |

## Install

UBE requires Python 3.11 or newer. Install the core package plus the engine you plan to
use:

```bash
# Core package (no engine installed)
pip install unified-backtesting-engine

# One engine
pip install "unified-backtesting-engine[vectorbt]"
pip install "unified-backtesting-engine[backtrader]"
pip install "unified-backtesting-engine[nautilus]"

# All engines, or contributor tooling
pip install "unified-backtesting-engine[all]"
pip install "unified-backtesting-engine[dev]"
```

The core package never force-installs an engine. Adapters are registered lazily when
their optional dependency is importable; `engine="auto"` selects VectorBT → Backtrader →
NautilusTrader, in that order.

## Quickstart

```python
import numpy as np
import pandas as pd

import ube

# 1. Any tabular OHLCV input works; timestamps must be tz-aware. A DataFrame
#    with a timestamp column is standardized explicitly.
rng = np.random.default_rng(7)
close = 100 * np.cumprod(1 + rng.normal(0, 0.004, 240))
bars = pd.DataFrame(
    {
        "timestamp": pd.date_range("2025-01-01", periods=240, freq="h", tz="UTC"),
        "open": close,
        "high": close * 1.003,
        "low": close * 0.997,
        "close": close,
        "volume": rng.integers(500, 5_000, 240),
    }
)
market_data = ube.MarketData.from_dataframe(bars, timestamp_col="timestamp")

# 2. Signals are actions; from_target accepts position states (-1 / 0 / 1).
target = np.where(pd.Series(close).pct_change(12).fillna(0) > 0, 1, 0)
signals = ube.from_target(target)

# 3. One config, one engine name.
config = ube.BacktestConfig(
    instrument=ube.Instrument(
        symbol="BTCUSDT",
        asset_class="crypto_perp",
        settlement_currency="USDT",
    ),
    engine="vectorbt",
    risk=ube.RiskConfig(
        sizing=ube.SizeModel(kind="fixed_fraction", value=0.25, leverage=2.0),
        exit=(
            ube.StopLoss(percent=0.02),
            ube.TakeProfit(percent=0.05),
            ube.TimeExit(bars=48),
        ),
    ),
    engine_overrides={"starting_balance": 100_000.0},
)

# 4. Run and inspect the canonical result.
result = ube.run(market_data, signals, config)

print(result.trade_table.head())
print("Final equity:", result.equity_curve.equity[-1])
print("Sharpe:", result.stats.values["sharpe_ratio"])
```

Switch `engine` to `"backtrader"` or `"nautilus"` to run the same strategy elsewhere.
Native fills can still differ — compare `fill` events before comparing derived tables.

## Supported engines

| Capability | VectorBT | Backtrader | NautilusTrader |
|---|:---:|:---:|:---:|
| Single-instrument backtest | ✅ | ✅ | ✅ |
| Canonical ledger and result | ✅ | ✅ | ✅ |
| Shared risk and sizing layer | ✅ | ✅ | ✅ |
| Two-timeframe execution | ✅ | ✅ | ✅ |
| Paper-trading backend | ✅ | ✅ | ✅ |
| Multi-asset portfolio | ✅ | ✅ | ✅ |
| Plugin discovery | ✅ | ✅ | ✅ |

Execution models remain native: vectorized portfolio, event-driven broker, and actor-based
event engine respectively. See the [engine guide](https://unified-backtesting-engine.readthedocs.io/en/latest/engines/overview/)
for the behavioral differences that UBE deliberately preserves.

## Paper trading

```python
paper = ube.paper.PaperConfig(
    base=config,
    engine="nautilus",
    starting_balance=100_000.0,
    state_path="paper.db",
)

state = ube.paper.init(paper, run_id="btc-demo", db_path="paper.db")
state, events = ube.paper.step(market_data, signals, state, paper)
```

Paper sessions consume caller-supplied bars. They do not fetch market data, poll an
exchange, or route orders to a live broker.

## Reproducibility

Every `ube.run()` writes a row to a local SQLite experiment log — unconditionally — with
the resolved configuration, engine, a content hash of the data, the package version, and
an optional result hash. Override the location with `log_path=...`, `BACKTEST_LOG_PATH`, or
the default `~/.backtest/experiments.db`. The log exists so trial-count-dependent
overfitting statistics stay honest.

## Documentation

Full documentation lives at **<https://unified-backtesting-engine.readthedocs.io/>**:

- [Getting started](https://unified-backtesting-engine.readthedocs.io/en/latest/getting-started/)
- [Core concepts](https://unified-backtesting-engine.readthedocs.io/en/latest/core-concepts/)
- [Data and signals](https://unified-backtesting-engine.readthedocs.io/en/latest/data-and-signals/)
- [Risk and costs](https://unified-backtesting-engine.readthedocs.io/en/latest/risk-and-costs/)
- [Portfolios](https://unified-backtesting-engine.readthedocs.io/en/latest/portfolio/)
- [Paper trading](https://unified-backtesting-engine.readthedocs.io/en/latest/paper-trading/)
- [Statistics](https://unified-backtesting-engine.readthedocs.io/en/latest/stats/)
- [Python API reference](https://unified-backtesting-engine.readthedocs.io/en/latest/api-reference/)

Runnable examples live in [`examples/`](https://github.com/aineurog/unified-backtesting-engine/tree/main/examples):

```bash
python examples/01_quickstart.py
python examples/03_engine_comparison.py
python examples/07_portfolio_backtest.py
```

## Project status

UBE is pre-release software. The canonical contract is stabilizing, but minor releases may
still change public APIs. Changes are recorded in the
[changelog](https://github.com/aineurog/unified-backtesting-engine/blob/main/CHANGELOG.md).

## Contributing

Contributions are welcome. Read
[CONTRIBUTING.md](https://github.com/aineurog/unified-backtesting-engine/blob/main/CONTRIBUTING.md)
and the [contribution guide](https://unified-backtesting-engine.readthedocs.io/en/latest/contributing/)
before opening a pull request. Run the local gate:

```bash
pip install -e ".[all,dev,docs]"
ruff check . && mypy src && pytest && mkdocs build --strict
```

## License

Apache-2.0. See [LICENSE](https://github.com/aineurog/unified-backtesting-engine/blob/main/LICENSE).

## Citation

If you use UBE in research, cite it using the metadata in
[`CITATION.cff`](https://github.com/aineurog/unified-backtesting-engine/blob/main/CITATION.cff).
