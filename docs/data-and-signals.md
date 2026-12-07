# Data and Signals

## Market Data

`ube.MarketData` is the canonical single-instrument bar container. It has aligned
`open`, `high`, `low`, `close`, `volume`, and timestamp/index values. Timestamps
must be timezone-aware and strictly increasing; price arrays must satisfy the
data validation rules. The library standardizes in-memory input; it does not
fetch, resample, or align external provider data for you.

DataFrames can be standardized at the public run boundary with `ube.run()` or
constructed explicitly with `MarketData.from_dataframe()`:

```python
market_data = ube.MarketData.from_dataframe(
    frame,
    timestamp_col="timestamp",
)
```

The DataFrame must contain canonical OHLC columns and a timestamp column or
compatible index. See `MarketData.standardize()` and its constructors in
`src/ube/core/data.py` for accepted array, mapping, and record forms.

Other constructors mirror the input shapes: `from_dataframe`, `from_dict`,
`from_records`, `from_array` (a `(n, 5)` OHLCV array plus `timestamps`), and the
auto-detecting `standardize`. `to_dataframe()` and `head(n)` round out the
container. With `timestamp_col=None`, `from_dataframe` uses the DataFrame index —
so a frame with a `timestamp` column *and* a default `RangeIndex` must set
`timestamp_col="timestamp"` before it is passed to `ube.run()`; `run` standardizes
with the frame index and raises `DataShapeError` on a non-datetime index. All
timestamps must be timezone-aware.

## Signal Formats

The canonical `Signals` fields are boolean arrays with one element per bar:

| Field | Action |
|---|---|
| `long_entry` | Open long |
| `long_exit` | Close long |
| `short_entry` | Open short |
| `short_exit` | Close short |

`Signals.from_dataframe()` accepts those four exact column names. Contradictory
long and short entries, or contradictory long and short exits, are rejected.
A flip is encoded as `long_exit + short_entry` or `short_exit + long_entry` on
the same bar.

`ube.from_target()` converts a one-dimensional `-1/0/1` target array to actions.
In this representation `0` means flat, so a transition from `1` to `0` emits a
long exit. `ube.from_callable()` evaluates a callable over growing data prefixes
and converts its `-1/0/1` results in the same way.

`Signals.from_array()` accepts a `(n, 4)` boolean array in canonical column order,
and `ube.signals` is an alias of the submodule so both `ube.from_target(...)` and
`ube.signals.from_target(...)` work.

### Long-only asset classes

`crypto_spot` cannot short. `ube.signals.neutralize_shorts(signals)` clears the
short leg (preserving the long-side action of a flip) so a long-only run is
caller-independent; the built-in adapters and the paper front-end apply it
automatically. `allows_short` is also available on an `Instrument`.

## Alignment

Signals and bars are positional and must have equal lengths. UBE does not infer
timestamp alignment from a separate signal DataFrame: align rows to bars before
constructing `Signals`. For derived data, use the named `aux_data` mapping
accepted by `ube.run()`; adapter-specific requirements are described on the
[engine pages](engines/overview.md).

## Execution timing

A signal flag on bar `t` is a **decision made at the close of bar `t`** (bar
timestamps are the left edge, so the bar closes at `C[t+1]`). `BacktestConfig.execution_timing`
controls where that decision fills:

| `execution_timing` | Fill |
|---|---|
| `"next_open"` (default) | Open of bar `t + 1` |
| `"next_close"` | Close of bar `t + 1` |
| `"same_close"` | Close of bar `t` |

The timing is always measured on the **signal timeframe**. A decision on the
final bar under `next_open`/`next_close` never fills — there is no following bar.

## Two-timeframe execution

By default everything — signals, indicators, fills, and every risk exit
(take-profit, stop, ATR, trailing, chandelier, time) — is evaluated on the same
bars. Pass optional finer `execution_data=` to `ube.run()` to split the two
roles:

```python
result = ube.run(
    four_hour_bars,      # signal grid: decisions + indicators
    signals,
    config,
    execution_data=minute_bars,   # execution grid: fills + risk path
)
```

The signal grid keeps decisions and indicators; the execution grid is where
fills happen and where the risk path is simulated bar by bar. This lets a stop
or trailing exit resolve *intrabar* at a price the coarse signal bars cannot
represent. `execution_data=None` (the default) keeps the single-grid behaviour
exactly.

Requirements and rules:

- The execution bars must share the signal bar boundaries: each signal bar's
  formation timestamp must be an execution bar's timestamp, and every signal
  bar must contain at least one execution bar. `DataShapeError` otherwise.
- `execution_timing` stays measured on the signal timeframe; the fill lands on
  the correct execution bar internally.
- `warmup_bars` is counted in signal bars and translated to the equivalent
  execution-bar count, so the same wall-clock start is excluded from the equity
  curve and benchmark.
- A named `aux_data` series (e.g. an ATR `MarketData`) is projected **causally**
  onto the execution grid: a coarse signal-length array is shifted one signal
  bar and forward-filled, so no execution bar sees an unfinished aux bar.
- `TimeExit(duration=...)` is wall-clock and works unchanged. `TimeExit(bars=N)`
  counts bars of the *strategy clock* (the signal grid) and cannot be mapped
  onto execution bars once fills land inside a signal bar, so a two-grid run
  rejects it with a `ConfigError`; use the duration form.
- `crypto_spot` and other long-only rules, sizing, costs, and funding apply on
  the execution grid exactly as on a single grid.

### Portfolio runs

A portfolio backtest accepts `execution_data` as a `{instrument_id: MarketData}`
mapping, one fine grid per leg:

```python
result = ube.run(
    {btc: btc_4h, eth: eth_4h},
    {btc: btc_sig, eth: eth_sig},
    portfolio_config,
    execution_data={btc: btc_1m, eth: eth_1m},
)
```

Each leg resolves its fills and risk path on its own finer grid; the portfolio
ledger, merged equity curve, and experiment-log `DataReference` are built on the
union execution grid. The mapping must carry exactly the portfolio's instruments,
every grid must be aligned to its signal grid, and the usual two-grid rules above
apply per leg.

### Paper trading

Paper trading supports two grids for all three backends (vectorbt, backtrader,
nautilus) via the same `execution_data` kwarg on `ube.paper.step`,
`ube.paper.run`, and `ube.paper.run_auto`:

```python
state, _ = ube.paper.step(
    four_hour_bars, signals, state, paper_config, execution_data=minute_bars
)
```

The signal-grid slice is translated onto its execution grid once at the paper
front-end (the same kernel the backtest uses), and the unchanged backend drives
the fine grid — so the window-replay engines (vectorbt, backtrader) reproduce the
backtest two-grid trade exactly. Portfolio paper (`init_portfolio` /
`step_portfolio`) does not support `execution_data`; run each instrument as its
own single-instrument session.