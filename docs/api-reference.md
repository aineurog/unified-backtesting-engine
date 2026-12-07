# API Reference

Complete public API surface for UBE. All signatures are current as of the latest
source. Import from the top-level `ube` package unless noted otherwise.

---

## Top-Level Functions

### `ube.run(data, signals, config, *, aux_data=None, execution_data=None, log_path=None) -> BacktestResult`

Run a backtest. `data` is a `MarketData`, DataFrame, or dict (auto-standardized).
`signals` is a `Signals` or target array. `config` is a `BacktestConfig`.

Pass optional finer `execution_data` (any standardizable bars sharing the signal
bar boundaries) to keep decisions and indicators on `data` while simulating
fills and the risk path bar by bar on the finer grid — see
[Two-timeframe execution](data-and-signals.md#two-timeframe-execution). For a
portfolio (mapping) run, `execution_data` is a `{instrument_id: MarketData}`
mapping carrying one fine grid per leg. The default `None` keeps the single-grid
behaviour exactly.

```python
result = ube.run(bars_df, ube.from_target(target), config)
result = ube.run(coarse_bars, signals, config, execution_data=fine_bars)
result = ube.run(
    {btc: btc_4h, eth: eth_4h},
    {btc: btc_sig, eth: eth_sig},
    portfolio_config,
    execution_data={btc: btc_1m, eth: eth_1m},
)
```

### `ube.from_target(target) -> Signals`

Convert a `-1/0/1` position array to four boolean signal columns. `0` means flat.

```python
signals = ube.from_target(np.array([0, 1, 1, -1, 0]))
```

### `ube.from_callable(fn, bars) -> Signals`

Evaluate `fn(prefix_market_data) -> int` over growing prefixes of `bars` and
convert the `-1/0/1` results to signals.

```python
def my_strategy(md: ube.MarketData) -> int:
    if md.close[-1] > md.close[-2]:
        return 1
    return 0

signals = ube.from_callable(my_strategy, market_data)
```

### `ube.register_engine(name, adapter_class) -> None`

Register a custom `EngineAdapter` subclass under `name`.

### `ube.get_engine(name='auto') -> type[EngineAdapter]`

Resolve an adapter class. `'auto'` picks the first installed engine in
VectorBT → Backtrader → NautilusTrader order.

### `ube.registered_engines() -> tuple[str, ...]`

Tuple of registered engine names.

### `ube.resolve_engine_name(name='auto') -> str`

Resolve `'auto'` to a concrete engine name.

### `ube.ensure_builtin_engines_registered() -> None`

Force-import and register all built-in adapters.

---

## Data

### `ube.MarketData(open, high, low, close, volume, index)`

Canonical single-instrument bar container. All arrays must be equal length.
`index` is a timezone-aware `pd.Index`.

**Constructors:**

| Method | Signature | Description |
|---|---|---|
| `from_dataframe` | `(df, *, column_map=None, timestamp_col=None)` | Build from a DataFrame |
| `from_dict` | `(data, *, column_map=None, timestamp_col=None)` | Build from a mapping |
| `from_records` | `(records, *, column_map=None, timestamp_col=None)` | Build from a sequence of mappings |
| `from_array` | `(arr, *, timestamps=None)` | Build from a 2-D array `(n, 5)` |
| `standardize` | `(data, *, column_map=None, timestamp_col=None, timestamps=None)` | Auto-detect input format |

**Instance methods:**

| Method | Signature | Description |
|---|---|---|
| `to_dataframe` | `() -> pd.DataFrame` | Export to DataFrame |
| `head` | `(n=5) -> MarketData` | First `n` bars |

---

## Signals

### `ube.Signals(long_entry, long_exit, short_entry, short_exit)`

Four boolean arrays, one element per bar. `False` = no action.

**Constructors:**

| Method | Signature | Description |
|---|---|---|
| `from_dataframe` | `(df) -> Signals` | Read four canonical columns |
| `from_array` | `(arr) -> Signals` | Build from a 2-D boolean array `(n, 4)` |

**Instance methods:**

| Method | Signature | Description |
|---|---|---|
| `to_dataframe` | `() -> pd.DataFrame` | Export to DataFrame |

---

## Configuration

### `ube.BacktestConfig(instrument, cost_model=None, risk=..., signal=..., benchmark=..., execution_timing='next_open', engine='auto', engine_overrides=None, date_range=None, base_currency=None, warmup_bars=0, portfolio=None, compute_stats=True)`

The immutable run contract.

| Parameter | Type | Description |
|---|---|---|
| `instrument` | `Instrument` | Required. Symbol, asset class, tick size, etc. |
| `cost_model` | `CostModel \| None` | Fees/slippage/funding. `None` = asset-class default. |
| `risk` | `RiskConfig` | Sizing model + ordered exits. |
| `signal` | `SignalConfig` | Opposite-signal policy. |
| `benchmark` | `BenchmarkConfig` | Benchmark for comparison. |
| `execution_timing` | `str` | `'next_open'` (default), `'next_close'`, or `'same_close'`. |
| `engine` | `str` | `'auto'` or a registered name. |
| `engine_overrides` | `Mapping \| None` | Adapter-specific settings. |
| `date_range` | `tuple \| None` | Inclusive `(start, end)` bounds. |
| `base_currency` | `str \| None` | Required for portfolio runs; must match `portfolio.base_currency`. |
| `warmup_bars` | `int` | Leading bars excluded from result views. |
| `portfolio` | `PortfolioConfig \| None` | Enables the shared-capital multi-asset path for mapping inputs. |
| `compute_stats` | `bool` | Eager `result.stats` pass; `False` leaves `stats=None` per run. |

**Methods:**

| Method | Signature | Description |
|---|---|---|
| `validate` | `(*, portfolio=False, paper_trading=False) -> None` | Validate the config |

### `ube.Instrument(symbol, asset_class, tick_size=None, contract_multiplier=None, calendar=None, settlement_currency=None, funding_model=None, borrow_model=None, funding_interval_hours=None)`

| Parameter | Description |
|---|---|
| `symbol` | Instrument symbol (e.g. `"BTCUSDT"`). |
| `asset_class` | One of `stocks`, `forex`, `commodities`, `crypto_spot`, `crypto_perp`. |
| `tick_size` | Minimum price increment. |
| `contract_multiplier` | Contract size (futures). |
| `calendar` | Trading calendar name. |
| `settlement_currency` | Account settlement currency. |
| `funding_model` | Funding model name. |
| `borrow_model` | Borrow model name. |
| `funding_interval_hours` | Hours between funding payments. |

### `ube.RiskConfig(sizing=SizeModel(...), exit=())`

| Parameter | Description |
|---|---|
| `sizing` | A `SizeModel` instance. |
| `exit` | Ordered tuple of exit configs. |

### `ube.SizeModel(kind='all_in', value=None, leverage=1.0, vol=None)`

| Kind | Description |
|---|---|
| `fixed_fraction` | Allocate `value` fraction of capital to notional. |
| `fixed_units` | Use exactly `value` units. |
| `volatility_target` | Size to a target fraction of *unleveraged equity* using `vol`; capped by buying power. |
| `all_in` | Allocate the full buying power (`equity * leverage`). |
| `equal_weight` | Divide buying power across `n` positions. |

| Parameter | Description |
|---|---|
| `kind` | Sizing kind string. |
| `value` | Fraction or unit count. |
| `leverage` | Buying-power multiplier (`equity * leverage` is the max one entry may commit). |
| `vol` | Name of volatility series in `aux_data`. |

`size_with_capacity(SizeModel, *, equity, leverage, price, n=None, vol=None,
cost_model=None)` applies this rule directly; `size_position` holds every kind to
its `capacity` (default `capital`) and raises `ConfigError` when a sized request
cannot be funded. A request beyond buying power surfaces as `EngineError` from
every engine — never a silent clip.

### `ube.CostModel(commission=0.0, slippage=0.0, funding=0.0, borrow=0.0)`

All rates are fractions (`0.001` = 0.1%).

### `ube.SignalConfig(on_opposite_signal=None)`

| Value | Description |
|---|---|
| `'reverse'` | Flip position on opposite signal. |
| `'exit_only'` | Close on opposite signal, do not re-enter. |
| `'ignore'` | Ignore opposite signals. |

Required for paper trading.

### `ube.BenchmarkConfig(kind='buy_and_hold', weights=None)`

| Kind | `weights` | Description |
|---|---|---|
| `buy_and_hold` | forbidden | Single-instrument normalized close curve (default). |
| `equal_weight` | forbidden | Portfolio average of each instrument's normalized curve. |
| `custom` | required | Portfolio weighted sum; weights normalized to sum to one. |

`build_benchmark(config, data)` builds the `BenchmarkCurve` (`returns` / `equity`
arrays) over the bar index; `ube.run()` attaches it for supported
single-instrument runs on `result.benchmark`.

---

## Exits

All exits are configured via `RiskConfig(exit=(...))`; a single exit object is
accepted as one-element shorthand. `RiskConfig.exit` is stored as an ordered
tuple and each exit is evaluated in that order.

| Class | Signature | Description |
|---|---|---|
| `StopLoss` | `(percent, trigger='touched')` | Static stop a fixed fraction from entry; never ratchets. |
| `TakeProfit` | `(percent, scale_out=1.0, trigger='touched')` | Fixed target; `scale_out` exits that fraction (in `(0, 1]`) when hit. |
| `ATRTakeProfit` | `(mult, trigger='touched', scale_out=1.0, period=14, atr=None)` | Target `mult × ATR` beyond entry (moves with ATR); `scale_out` behaves as for `TakeProfit`. `atr` **must** name an `aux_data` series. |
| `RiskRewardTP` | `(ratio, stop, trigger='touched', scale_out=1.0)` | Target anchored at entry at `ratio ×` the linked stop's initial risk. `stop` is a `StopLoss`, `ATRStop`, `TrailingStop`, or `ChandelierExit`; a nested ATR stop needs its named `atr` series. |
| `TrailingStop` | `(percent, trigger='touched', activation=None)` | Trailing percentage stop off the running peak/trough since entry. With `activation`, a static entry-anchored stop applies until price moves that fraction favourably. |
| `TimeExit` | `(bars=None, duration=None)` | Close after N bars, or at the first bar at/after entry + `duration` (a `timedelta`). Exactly one is required. |
| `ATRStop` | `(mult, trigger='touched', trailing=False, period=14, atr=None)` | ATR stop (entry-anchored, or ratcheting when `trailing=True`). `atr` **must** name an `aux_data` series. |
| `ChandelierExit` | `(mult, trigger='touched', period=14, atr=None)` | Running high/low offset by `mult × ATR`. `atr` **must** name an `aux_data` series. |

**Trigger** (`Trigger = Literal["touched", "close"]`) is the intrabar rule:
`"touched"` compares the bar's high/low to the level; `"close"` compares only the
close. `TimeExit` has no trigger (it fills at the close of the triggering bar). See
[risk and costs](risk-and-costs.md#exits) for full semantics, scale-out
constraints, and the named-`atr` `aux_data` requirement.

### Low-level exit helpers

The pure, vectorized exit primitives live in `ube.core.risk` (not exported at the
top level). They are useful when building a custom adapter or inspecting levels
without running an engine:

| Function | Purpose |
|---|---|
| `atr(market_data, period=14)` | Wilder's ATR series. |
| `exit_level(cfg, *, market_data, side, entry_price, entry_bar=0, atr_series=None)` | Per-bar level for a price-level exit. |
| `exit_triggered(cfg, *, market_data, side, entry_price, entry_bar=0, atr_series=None)` | Per-bar bool mask (level + trigger rule) for any exit. |
| `time_exit_mask(cfg, market_data, *, entry_bar=0)` | Per-bar mask for a `TimeExit` (bar-count or duration form). |
| `time_exit_mask_for_entries(entries, cfg, *, timestamps)` | Entry-column form: re-arms on each entry and fires at that entry's deadline. |
| `is_triggered(trigger, level, *, high, low, close, direction)` | Apply the trigger rule to a raw level array. |
| `first_reached_exit(levels, *, open_price, triggered=None)` | Which of several touched levels fired first (by distance from the open). |
| `scale_out_fraction(cfg)` | The fraction an exit takes (only `TakeProfit` / `ATRTakeProfit` / `RiskRewardTP` can be `!= 1.0`). |
| `risk_reward_initial_risk_distance(cfg, *, market_data, side, entry_price, entry_bar=0, atr_series=None)` | Distance from entry to a `RiskRewardTP`'s linked stop level. |
| `risk_reward_take_profit_level(cfg, market_data, *, side, entry_price, entry_bar=0, atr_series=None)` | Per-bar target level for a `RiskRewardTP`. |
| `exit_atr_config(cfg)` | The ATR-consuming config an exit references (resolves through a `RiskRewardTP`'s nested stop), or `None`. |
| `scale_out_plan(exits, *, market_data, side, entry_price, entry_bar=0, atr_series=None)` | Ordered `ExitPlan` of fractions + per-exit triggered masks. |
| `size_position(model, *, capital, price, n=None, vol=None, cost_model=None)` | Dispatch a `SizeModel` to its sizer (returns units). |
| `floor_to_step(units, step)` | Floor sized units onto the instrument's lot grid. |

Sizing primitives (`fixed_fraction_size`, `fixed_units_size`,
`volatility_target_size`, `all_in_size`, `equal_weight_size`) are also public on
`ube.core.risk`.

---

## Results

### `BacktestResult(run_id, ledger, config, trades, trade_table, positions, equity_curve, equity_curve_by_instrument, metrics=None, benchmark=None, stats=None)`

| Attribute | Type | Description |
|---|---|---|
| `run_id` | `str` | Run identifier. |
| `ledger` | `EventLedger` | Canonical append-only event ledger. |
| `config` | `BacktestConfig` | The config used. |
| `trades` | `tuple[Trade, ...]` | Reconstructed round-trip trades. |
| `trade_table` | `pd.DataFrame` | One row per trade with derived fields. |
| `positions` | `Positions \| None` | Position series (single-instrument). |
| `equity_curve` | `EquityCurve` | Marked-to-market equity. |
| `equity_curve_by_instrument` | `dict[str, EquityCurve]` | Per-instrument equity. |
| `metrics` | `Any \| None` | Currently `None`. |
| `benchmark` | `BenchmarkCurve \| None` | Benchmark curve if configured. |
| `stats` | `StatsResult \| None` | Four-tier statistics, computed eagerly (`None` when disabled). |

**Methods:**

| Method | Signature | Description |
|---|---|---|
| `save` | `(path) -> None` | Pickle the full result. |
| `load` | `(path) -> BacktestResult` | Load a pickled result (trusted sources only). |
| `from_ledger` | `(ledger, config, *, market_data, instruments, fx_rates=None, benchmark=None, run_id=None) -> BacktestResult` | Rebuild from a ledger. |

---

## Statistics

See [Statistics](stats.md) for the tiers, conventions, and sqlite schema.

### `ube.stats.compute(returns, trades=None, benchmark=None, exposure=None, *, periods_per_year=None, rf=0.0, return_policy='truncate', ...) -> StatsResult`

Assemble the tiers from already-built inputs. `returns` is a `pd.Series` (its
index drives inference); `trades` is a sequence of `Trade` or a stratstat trade
log; `benchmark` is a `BenchmarkCurve`, array, or series; `exposure` is a
position-weight DataFrame.

### `ube.stats.from_arrays(index, equity, *, trades, ledger=None, market_data=None, instruments=None, benchmark=None, ...) -> StatsResult`

Build from an equity grid. `ledger` + `market_data` + `instruments` enable the
exposure tier; `extra_meta` adds provenance to `StatsResult.meta`.

### `ube.stats.from_result(result, **kwargs) -> StatsResult`

Recompute from a result's cached views (no ledger re-derivation).

### `ube.stats.save_stats(db_path, run_id, stats, *, trade_count=0) -> None`

Replace the current statistics row for the run. The table stores one row per
`run_id`, with metadata columns and one column per metric.

### `ube.stats.load_stats(db_path, run_id='default') -> pd.DataFrame`

Read the current row for the run (zero or one row). The DataFrame has metadata
columns (`as_of_ns`, `trade_count`, `n_equity_points`, `periods_per_year`,
`tiers`, `errors_json`, `categories_json`, `refs_json`, `json_metrics`) and
one column per metric.

### `ube.stats.set_enabled(enabled) -> None` / `is_enabled() -> bool`

Global switch; when disabled, `ube.run()` leaves `result.stats is None`.

### `StatsResult`

Fields: `values`, `objects`, `categories`, `periods_per_year`, `tiers`, `meta`,
`errors`, `computed_at_ns`. Methods: `get`, `category`, `table`, `to_dict`,
`to_records`, `with_benchmark`.

---

## Ledger

### `LedgerEvent`

Single event in the append-only ledger. Fields: `event_type`, `timestamp`,
`instrument_id`, `action`, `side`, `quantity`, `price`, `amount`, `currency`,
`exit_reason`, `position_after`, `order_id`, `trade_id`.

### `EventType` (enum)

`SIGNAL_EVALUATED`, `ORDER_SUBMITTED`, `FILL`, `FUNDING_PAYMENT`,
`FUTURES_ROLLOVER`, `COMMISSION`, `CASH_MOVEMENT`, `POSITION_CHANGE`

### `trades(ledger, instruments=None) -> tuple[Trade, ...]`

Reconstruct round-trip trades from fill/position events.

### `trade_table(ledger, market_data, instruments, *, base_currency, fx_rates=None, initial_capital=None, leverage=1.0, position_size=None) -> pd.DataFrame`

Build the reporting trade table.

### `equity_curve(ledger, market_data, instruments, *, base_currency, fx_rates=None) -> EquityCurve`

Build the equity curve.

## Errors

All library errors derive from `ube.core.errors.ConfigError` (or `Exception`).
Import them from `ube.core.errors`:

| Error | Raised when |
|---|---|
| `ConfigError` | A config field is invalid or an adapter override is unsupported. |
| `UndeclaredConfigError` | A required explicit-over-default field is unset for the run mode (`base_currency` for portfolio, `signal.on_opposite_signal` for paper). |
| `DataShapeError` | Data/signals/aux shapes are misaligned, timestamps are not tz-aware, or a named aux series has the wrong length. |
| `InvalidSignalError` | Signals are non-boolean, misaligned, or contradictory. |
| `InvalidInstrumentError` | An unsupported `asset_class` or non-positive metadata field. |
| `CalendarMismatchError` | A bar falls outside the instrument's declared trading calendar. |
| `EngineError` | The underlying engine failed (the original error is preserved). |

`ube.papertrading` additionally exposes `PaperTradingError`, `DuplicateBarError`,
`StateCorruptionError`, and re-exports `EngineError`.

## Experiment Log

`ube.run()` **unconditionally** records every run to a local SQLite experiment
log (the true trial count that later overfitting statistics depend on). It is not
opt-in. Resolution order for the database path:

1. `log_path=` passed to `ube.run()`.
2. The `BACKTEST_LOG_PATH` environment variable.
3. The default `~/.backtest/experiments.db`.

```python
result = ube.run(md, signals, config, log_path="runs/experiments.db")
```

Each row stores the resolved params, engine, a content hash of the data
(instrument, date range, row count), the code version, and an optional result
hash. A repeated `run_id` is ignored (first write wins) so `count` stays honest.
This is separate from diagnostic logging (`logging.getLogger("ube")`).

---

## Paper Trading

### `ube.paper.init(config, *, run_id='default', db_path=None) -> PaperState`

Initialize paper state. `config` is a `PaperConfig`. `db_path` enables SQLite
persistence.

### `ube.paper.step(data, signals, state, config, aux_data=None, start_from_ns=None, execution_data=None) -> tuple[PaperState, list[LedgerEvent]]`

Process a window of bars. Returns updated state and new events. Pass optional
finer `execution_data` to run the window two-timeframe (all backends): decisions
stay on `data`, fills and the risk path resolve on the finer grid. The
signal-grid slice is translated onto its execution grid once at the front-end
and the backend drives the fine grid unchanged — see
[Two-timeframe execution](data-and-signals.md#two-timeframe-execution).

### `ube.paper.run(strategy_name, data, signals, config, *, db_path=None, run_id=None, aux_data=None, start_from_ns=None, execution_data=None) -> tuple[PaperState, list[LedgerEvent]]`

Load-or-initialize wrapper around `step()`. Requires `db_path` or
`config.state_path`.

### `ube.paper.run_auto(data, signal_fn, config, state=None, *, run_id='default', execution_data=None) -> list[LedgerEvent]`

Evaluate `signal_fn` over growing prefixes and process only the suffix after
the cursor. `execution_data` is the fine grid aligned to `data` for two-timeframe
streaming.

### `PaperConfig(base, state_path=None, starting_balance=None, engine='nautilus', calendar_validate=True, calendar_strict=False, portfolio=None)`

| Parameter | Description |
|---|---|
| `base` | A `BacktestConfig`. |
| `state_path` | Path for SQLite state persistence. |
| `starting_balance` | Convenience override. |
| `engine` | Paper backend: `'vectorbt'`, `'backtrader'`, or `'nautilus'`. |
| `calendar_validate` | Warn on out-of-session bars. |
| `calendar_strict` | Raise on out-of-session bars. |
| `portfolio` | Optional `PortfolioConfig` for portfolio paper sessions. |

### `PaperState`

| Attribute | Description |
|---|---|
| `instrument_id` | Canonical instrument id. |
| `ledger` | Append-only event ledger. |
| `last_processed_ns` | Bar cursor (ns). |
| `last_price` | Last mark price. |
| `open_position` | Current `OpenPosition` or `None`. |
| `pending_levels` | Pending exit levels. |
| `signal_fn_state` | Stateful signal function state. |
| `config_ref` | Persisted config reference. |
| `aux_data` | Auxiliary series. |
| `exit_seed` | Exit seed state. |
| `last_funding_ns` | Last funding timestamp. |
| `pending_decision` | Deferred decision from the previous step, if any. |
| `stats_trade_count` | Trades already included in the persisted stats snapshot. |
| `run_id` | Run identifier. |
| `db_path` | SQLite path. |

**Methods:**

| Method | Signature | Description |
|---|---|---|
| `save` | `(path, run_id='default') -> None` | Persist state to SQLite. |
| `load` | classmethod `(path, run_id='default') -> PaperState` | Load persisted state. |
| `trade_table` | `(db_path) -> pd.DataFrame` | Build trade table from persisted state. |
| `window_start_ns` | `(*, warmup_ns=0) -> int` | Replay window start. |
| `get_config_dict` | `() -> dict \| None` | Export the persisted config reference. |
| `stats` | `(data, config, *, through_ns=None, periods_per_year=None, resample_to=None, return_policy='truncate', rf=0.0) -> StatsResult` | Four-tier statistics; `config` may be a `PaperConfig` or its inner `BacktestConfig`. |

### `OpenPosition`

| Attribute | Description |
|---|---|
| `side` | `1` (long) or `-1` (short). |
| `quantity` | Position size. |
| `entry_price` | Fill price. |
| `entry_ns` | Entry bar timestamp (ns). |
| `trade_id` | Trade identifier. |

### Paper backend registry

| Function | Description |
|---|---|
| `ube.paper.get_paper_engine(name) -> type[PaperEngine]` | Resolve a registered paper backend. |
| `ube.paper.register_paper_engine(name, backend_class) -> None` | Register a custom paper backend. |
| `ube.paper.get_state_class(name) -> type[PaperState]` | Resolve the state class for a backend. |
| `ube.paper.register_state_class(name, state_class) -> None` | Register a custom state class. |

`PaperConfig` also exposes `overrides` (engine overrides as a plain dict) and
`instrument_calendar` properties. The built-in `"recording"` backend is
dependency-free and used by the unit tests.

---

## Engine Adapter Extension

Implement a concrete subclass of `EngineAdapter` with
`run(data, signals, config, *, aux_data=...) -> BacktestResult`, then register
it with `ube.register_engine("name", AdapterClass)`. Keep engine-specific types
inside the adapter and add integration and parity tests. See
[contributing](contributing.md) and the existing adapter packages under
`src/ube/adapters/`.