# Generated API

This page is rendered directly from the source docstrings by
[mkdocstrings](https://mkdocstrings.github.io/). It is the complete Python surface,
including parameters, return types, and field documentation. For behavior, ordering
rules, and worked examples, use the curated [API reference](api-reference.md) and the
guides.

!!! note "Engine packages are optional"
    Importing `ube` does not require VectorBT, Backtrader, or NautilusTrader. Adapter
    classes are registered lazily when their optional dependency is installed.

## Run

::: ube.run

::: ube.ensure_builtin_engines_registered

## Signals

::: ube.Signals

::: ube.from_target

::: ube.from_callable

## Data and instruments

::: ube.MarketData

::: ube.Instrument

## Configuration

::: ube.BacktestConfig

::: ube.SignalConfig

::: ube.CostModel

::: ube.BenchmarkConfig

## Risk and sizing

::: ube.RiskConfig

::: ube.SizeModel

::: ube.StopLoss

::: ube.TakeProfit

::: ube.ATRStop

::: ube.ATRTakeProfit

::: ube.RiskRewardTP

::: ube.TrailingStop

::: ube.ChandelierExit

::: ube.TimeExit

## Portfolios

::: ube.PortfolioConfig

::: ube.EqualWeight

::: ube.FixedWeight

::: ube.size_portfolio_entry

## Engines

::: ube.EngineAdapter

::: ube.register_engine

::: ube.get_engine

::: ube.registered_engines

::: ube.resolve_engine_name

## Results and statistics

::: ube.core.result.BacktestResult

::: ube.stats.compute

::: ube.stats.from_arrays

::: ube.stats.from_result

::: ube.stats.save_stats

::: ube.stats.load_stats

## Paper trading

::: ube.paper.PaperConfig

::: ube.paper.init

::: ube.paper.step

::: ube.paper.run

::: ube.paper.run_auto

::: ube.paper.PaperState

::: ube.paper.PortfolioPaperState

::: ube.paper.OpenPosition

## Errors

::: ube.core.errors.ConfigError

::: ube.core.errors.DataShapeError

::: ube.core.errors.InvalidSignalError

::: ube.core.errors.InvalidInstrumentError

::: ube.core.errors.CalendarMismatchError

::: ube.core.errors.EngineError
