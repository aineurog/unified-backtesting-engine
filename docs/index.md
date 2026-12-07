# Unified Backtesting Engine

**One contract. One ledger. Every engine.**

UBE is a Python library that puts a single, engine-agnostic interface around
[VectorBT](https://vectorbt.dev/), [Backtrader](https://www.backtrader.com/), and
[NautilusTrader](https://nautilustrader.io/). Describe bars, signals, sizing, exits,
and costs once. UBE translates that contract into the selected engine and returns one
canonical result: an append-only event ledger, trades, positions, equity, a benchmark,
and a four-tier statistics profile.

[Get started](getting-started.md){ .md-button .md-button--primary }
[API reference](api-reference.md){ .md-button }
[View on GitHub](https://github.com/aineurog/unified-backtesting-engine){ .md-button }

!!! warning "Pre-release software"
    UBE is under active development. The public API may change between minor versions
    until 1.0. Pin a version for reproducible research and read the
    [changelog](changelog.md) before upgrading.

## Why UBE

Every backtesting engine has its own data model, signal shape, fill timing, risk
implementation, and result format. Comparing a strategy across engines therefore means
writing and maintaining several integrations — and often comparing results that are not
defined the same way.

UBE standardizes the boundary, not the engines:

- **One input contract** — validated OHLCV bars, four-column entry/exit signals, and a
  single immutable `BacktestConfig`.
- **One risk layer** — five sizing models and eight exit types implemented once in core
  and translated into each engine.
- **One output** — a canonical event ledger from which trades, positions, equity curves,
  trade tables, benchmarks, and statistics are derived.
- **One paper-trading model** — resumable sessions over supplied bars for all three
  backends, with idempotent cursors and duplicate-bar protection.
- **One reproducibility record** — every run is written to a local SQLite experiment log
  with data and result fingerprints.

What UBE does **not** do: it does not fetch market data, generate strategies, connect to a
broker, or erase the native execution differences between engines. Those differences are
documented rather than hidden.

## Architecture

```mermaid
flowchart TB
    A["MarketData + Signals + BacktestConfig"] --> B["ube.run()"]
    B --> C["VectorBT adapter"]
    B --> D["Backtrader adapter"]
    B --> E["NautilusTrader adapter"]
    C --> F["Canonical event ledger"]
    D --> F
    E --> F
    F --> G["Trades · Positions · Equity · Benchmark · Statistics"]
```

The core is engine-independent. Adapters translate the canonical contract into one
engine's native execution model and fold the resulting fills and account events into the
same ledger schema. Statistics are computed by
[StratStat](https://pypi.org/project/stratstat/) from the canonical views, so the
same profile is produced for every engine and for paper sessions.

## At a glance

| Capability | Details |
|---|---|
| Data | DataFrames, dicts, records, `(n, 5)` arrays; tz-aware UTC bars; time, volume, dollar, tick, or irregular bars; calendar-aware session validation. |
| Signals | Boolean long/short entry and exit actions, `-1/0/1` target conversion, callable strategies, explicit flips, long-only asset rules. |
| Execution | `next_open`, `next_close`, or `same_close`, consistently applied across engines. |
| Risk | Five sizing models with buying-power checks; stops, take-profits, ATR stops, trailing and chandelier exits, time exits, scale-out, and deterministic same-bar precedence. |
| Costs | Commission, slippage, funding, and borrow with asset-class defaults and per-instrument schedules. |
| Portfolios | One shared capital pool, static equal/fixed weights, FX-converted combined equity, per-instrument breakdown. |
| Two-timeframe execution | Decisions stay on coarse signal bars; fills and the risk path resolve on a finer execution grid. |
| Paper trading | `init` / `step` / `run_auto` for VectorBT, Backtrader, and NautilusTrader. |
| Results | Frozen `BacktestResult` with ledger, trades, positions, equity curves, trade table, benchmark, and eager `stats`. |
| Extensibility | In-process adapters and `ube.engines` / `ube.paper_engines` entry points. |

## Install

```bash
pip install "unified-backtesting-engine[vectorbt]"
```

Use `[backtrader]`, `[nautilus]`, or `[all]` instead as needed. The core package never
force-installs an engine; adapters register lazily when their dependency is available.

## Explore the documentation

<div class="grid cards" markdown>

-   :material-rocket-launch: **Start here**

    ---

    Install UBE, run your first backtest, and inspect the canonical result.

    [:octicons-arrow-right-24: Getting started](getting-started.md)

-   :material-chart-candlestick: **Understand the model**

    ---

    Bars, signals, execution timing, configuration, and the event ledger.

    [:octicons-arrow-right-24: Core concepts](core-concepts.md)

-   :material-shield-sword: **Configure risk**

    ---

    Sizing models, stops, targets, trailing exits, scale-out, and costs.

    [:octicons-arrow-right-24: Risk and costs](risk-and-costs.md)

-   :material-briefcase: **Trade a portfolio**

    ---

    Shared capital, allocation policies, FX conversion, and combined equity.

    [:octicons-arrow-right-24: Portfolios](portfolio.md)

-   :material-play-circle: **Run paper sessions**

    ---

    Process supplied bars through a resumable, engine-backed paper session.

    [:octicons-arrow-right-24: Paper trading](paper-trading.md)

-   :material-code-braces: **Look up the API**

    ---

    Curated signatures, behavior notes, and the complete generated reference.

    [:octicons-arrow-right-24: API reference](api-reference.md)

</div>

## Engine selection

| Engine | Native model | Choose it when |
|---|---|---|
| **VectorBT** | Vectorized signal portfolio | Your strategy maps naturally to bar-aligned arrays and you want its portfolio engine. |
| **Backtrader** | Event-driven strategy and broker | You want an event loop and its broker model. |
| **NautilusTrader** | Actor-based event engine | You need its instrument, account, order, and sandbox abstractions. |

`engine="auto"` selects the first installed adapter in VectorBT → Backtrader →
NautilusTrader order. Name the engine explicitly for reproducible runs. See the
[engine overview](engines/overview.md) for behavioral differences and parity notes.
