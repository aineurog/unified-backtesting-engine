# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.7.10] - 2026-12-30

### Fixed

- `vectorbt` (backtest and paper): native stops are anchored on the execution fill
  price under `next_open` (`stop_entry_price=FillPrice`), not the entry bar's close.
  A close-anchored stop could fire a bar before the core's fill-anchored level, or
  miss it entirely.
- `vectorbt`: sizing and the ledger fold now share one explicit hold-state resolver.
  Phantom vectorbt re-entries are dropped while the core holds a restored leg or is
  inside a hold span, a same-bar entry after a risk exit belongs to the next executable
  bar, and exit bars no longer receive a `size` value that could fill a phantom order.
  This prevents window-replay paper sessions from folding a doubled position.
- Paper: `step` validates every backend batch's `POSITION_CHANGE` against the fill
  fold before persisting it, raising `StateCorruptionError` on a contradiction and
  leaving the session state untouched.

## [0.7.9] - 2026-12-08

### Fixed

- `vectorbt` (backtest and paper): a same-side re-entry is no longer dropped when the
  previous position was stopped or taken profit on its **own entry bar** under
  `next_open`. vectorbt's native stops ignore the entry bar, so it stayed "long" (and
  swallowed the next same-side signal) while the core — which checks the entry bar —
  had already closed the leg; the adapter now synthesises those swallowed entries
  (chaining each leg's own exit and feeding its realised PnL into running-equity
  sizing), so the round trips match `backtrader`/`nautilus`.

## [0.7.8] - 2026-12-08

### Fixed

- Gap-through exits on a reversal bar are labelled by the resting level
  (`take_profit`/`stop_loss`), not `signal`, at the gapped open. `backtrader` previously
  kept the signal label when the open had already crossed a live stop/target; it now
  books the level while still re-entering the flipped leg.
- `nautilus` backtest: same-timestamp fills are ordered by causal `trade_id`, so a
  take-profit that closes a freshly opened position on the same bar folds as one trade
  instead of a phantom opposite position labelled `signal`.
- `nautilus` paper: a reversal signalled before the entry fill lands is booked causally —
  entry, then the level-labelled close at the gap open, then the flip on the same bar —
  instead of closing the not-yet-filled entry as `signal` (which produced a phantom exit
  and an oversized flip). Sandbox volume is scaled so an order fills whole in one tick
  rather than ~¼ and silently dropping the remainder.

## [0.7.7] - 2026-12-07

### Fixed

- CI: `test_risk_timing_parity.py` and `test_sizing_leverage_parity.py` are now in the
  `ENGINE_TESTS` collection guard, so engine-free and single-engine jobs skip them
  instead of failing collection with `unknown engine '…' — registered engines: none`.

## [0.7.6] - 2026-12-07

### Changed

- Packaging and documentation: the README is now a PyPI-ready landing page, and the
  documentation site is built with MkDocs Material + mkdocstrings and deployed on
  Read the Docs. `[project.urls]` is populated (homepage, documentation, repository,
  issues, changelog) and the `docs` extra installs the site toolchain. No library
  runtime behaviour changed.

### Fixed

- Documentation and examples now match the shipped API: corrected
  `BacktestResult.from_ledger`, `PaperState.save` / `load` / `trade_table`, the
  `start_from_ns` paper arguments, `BacktestConfig.portfolio`, and the multi-asset
  portfolio tutorial. README and tutorial quickstarts build `MarketData` explicitly
  before `ube.run`, since `run` standardizes a DataFrame with its index.

## [0.7.5] - 2026-12-03

### Changed

- Risk exits now share one physical rule across vectorbt, backtrader, nautilus and
  paper: a position is checkable from `first_risk_check_bar` (the entry bar under
  `next_open`, otherwise the next bar), a level gapped at the open fills at the open
  (`touched_fill_price`), and a `trigger="close"` exit is a decision filled at its
  execution bar's price. Paper nautilus prices a stranded risk exit at the execution
  bar rather than a later entry-fill close.
- **Breaking:** sizing treats leverage as account buying power. Allocation sizers
  spend `equity * leverage`, `volatility_target` budgets off unleveraged equity and is
  capped by buying power, and any unfundable request raises instead of silently
  clipping (vectorbt funds the sized path and verifies fills). Leveraged
  `volatility_target` no longer compounds.

## [0.7.3] - 2026-12-03

### Fixed

- vectorbt: under `execution_timing="next_open"`, a same-bar reversal on a bar that
  also touched the open position's stop now resolves through the shared
  `open_precedence_exit` rule. The signal (or a gap through a level) fills at the open,
  the close is repriced, and the dropped opposite leg is synthesised at the same open,
  so the engine no longer sits flat for the rest of the run. `next_close` and
  `same_close` keep the native stop-first model.

## [0.7.2] - 2026-12-03

### Fixed

- nautilus backtest and paper: under `next_open`, a closing/reversal signal fills at
  the execution bar's open, which precedes any intrabar price. A shared core rule
  (`open_precedence_exit` / `TouchedLevel`) makes the open-signal pre-empt a touched
  exit, except when the open gaps through a level, which then fires at the open price
  with its risk reason. vectorbt keeps its conservative stop-first model (documented
  divergence); backtrader already exits at the open and only differs on the gap label.

## [0.7.1] - 2026-12-02

### Fixed

- nautilus paper: a touched stop/target fills intrabar in the backtest, so a same-bar
  reversal still opens there. The paper backend queued the exit and returned before
  signal handling, dropping the reversal; it now carries the opposite side on the exit
  decision and opens it after the level close. Scoped to touched exits; close and
  `TimeExit` exits keep dropping the signal, matching the backtest actor.

## [0.7.0] - 2026-12-01

### Added

- `ube.run(..., execution_data=...)`: optional two-timeframe execution. When finer
  execution bars are supplied, signals and indicators stay on the signal-grid `data`,
  while fills and the entire risk path (TP / SL / ATR / trailing / chandelier / time)
  are simulated bar by bar on the finer grid, so stops can resolve intrabar at prices
  the signal bars cannot express. The execution bars must share the signal bar
  boundaries. `execution_timing` stays measured on the signal timeframe; `warmup_bars`
  is translated to the equivalent execution-bar count; a named `aux_data` series is
  projected causally onto the execution grid. `execution_data=None` (the default) keeps
  the single-grid behaviour byte-for-byte.
  - `TimeExit(duration=...)` works unchanged on two grids. `TimeExit(bars=N)` counts
    signal-grid (strategy-clock) bars and is rejected with a `ConfigError` on a
    two-grid run; use the wall-clock duration form.
- Portfolio (mapping) backtests accept `execution_data` as a
  `{instrument_id: MarketData}` mapping aligned to the portfolio's signal grids. Each
  leg resolves its fills and risk path on its own fine grid; the portfolio ledger,
  equity curve, and `DataReference` are built on the union execution grid. The mapping
  must carry exactly the portfolio's instruments and every grid must be aligned.
- Paper trading accepts `execution_data` on `ube.paper.step`, `run`, and `run_auto`,
  for all three backends (vectorbt, backtrader, nautilus). The two-grid translation
  happens once at the paper front-end — the signal-grid slice is re-based onto its
  execution grid with the same kernel the backtest uses — so each backend drives the
  fine grid unchanged and paper reproduces the backtest two-grid trade exactly on the
  window-replay engines. Portfolio paper (`init_portfolio` / `step_portfolio`) still
  rejects `execution_data`; run each instrument as its own single-instrument session.

### Fixed

- Paper trading (vectorbt and backtrader backends): an entry that stays true across a
  **risk** exit re-arms, matching the backtest. A condition-style signal (an entry pulse on
  every bar the strategy wants to be long) used to collapse to a single trade in paper: the
  §9.3 policy encoder kept a static `sim_side` tally that never saw the engine's stop /
  take-profit / trailing / time exits, so every later pulse read as "already long" and was
  dropped. The encoder now passes same-direction entries through and lets the engine open
  when flat (including right after a risk exit) and ignore the redundant event while a
  position is still open — the same behaviour the event-driven nautilus paper actor already
  had. Opposite bare signals still resolve through `on_opposite_signal`, so `reverse` /
  `exit_only` / `ignore` are unchanged. The policy encoder is now one shared function
  (`encode_policy_signals`) instead of two copies.
- backtrader adapter: a back-to-back re-entry (open a new position on the bar after a
  close) no longer trips the broker's `Order.Margin`. backtrader pre-checks a submitted
  market order by pseudo-executing it at the *submit bar's close* while it fills at the
  *next bar's open*; the capacity cap priced only the next open, so on a down-gap bar
  (next open below the close) it sized past the close-priced pre-check and the whole order
  was rejected. The cap is now priced at the higher of the two.
- vectorbt adapter: the bar-frequency helper is pandas 3 clean. `pd.infer_freq` in
  pandas ≥3 emits a `Pandas4Warning` and will return a `BaseOffset` rather than a
  string in a future release; the helper now normalizes either return shape and
  suppresses the deprecation locally, so an engine run on pandas ≥3 no longer leaks the
  warning into callers that treat warnings as errors.

## [0.6.0] - 2026-11-27

### Added

- `BacktestConfig.compute_stats` (default `True`): a per-run switch that skips the
  eager `result.stats` pass. When `False`, `BacktestResult.stats` is `None` while the
  benchmark, equity, trades, positions, and trades table are still built and attached.
  It is per-run and concurrency-safe, unlike the process-global
  `ube.stats.set_enabled()`.

### Changed

- Requires `stratstat>=0.2.0`. New stratstat metrics flow through `StatsResult`
  automatically (scalars in `values`, everything else in `objects`); no per-metric UBE
  change is needed. `result.metrics` remains `None`.
- Percentage metrics adopted from stratstat now report on a 0–100 scale, matching
  their `_pct` names: `long_exposure_pct`, `short_exposure_pct`, `long_short_trade_pct`,
  and the percentage element of `underperforming_periods`. Consumers that assumed 0–1
  fractions must rescale. Paper-trading stats rows written before stratstat 0.2.0 store
  the old 0–1 values, so old and new rows in one session are not directly comparable.

## [0.5.1] - 2026-11-25

### Fixed

- vectorbt fold: a phantom re-entry opened while the core engine was still holding a leg
  is now dropped. vectorbt's entry-anchored fraction stop can close a trade *earlier*
  than the core rule; the fold re-times that close later (`core_stop_exit_window`), but
  vectorbt had already freed the slot and opened any later entry signal as a fresh record.
  The re-entry guard only suppressed a record entering on the re-timed exit bar itself, so
  an entry one or more bars after vectorbt's native stop leaked into the ledger as a second
  concurrent position. The guard now drops every record entering at or before the core exit
  bar. Symptoms were a summed `position_after` (double-counted size, e.g. `position_size_pct`
  ~271%), equity collapsing to zero or below, and NaN bar returns.
- vectorbt fold: `position_after` is now derived from the fills in `(timestamp, emission)`
  order rather than from the record-iteration running total. When re-timing moved an exit
  past another record's entry, the record-order total stamped a chronologically
  inconsistent position stream (and a correspondingly wrong funding step series).

## [0.5.0] - 2026-11-25

### Added

- `TimeExit(duration=timedelta(...))`: a wall-clock holding-period exit alongside the
  existing `TimeExit(bars=n)` bar-count form. Exactly one form is required. The
  duration form exits at the first bar whose timestamp is at or after
  `entry_bar.timestamp + duration`, which makes it meaningful on irregular
  (event-driven/custom) bars where a bar count does not correspond to a fixed holding
  period. The duration is exact elapsed UTC time, with no calendar/session/DST
  adjustment. Supported by vectorbt, backtrader, Nautilus, and all paper engines;
  durations are stored as ISO-8601 strings in paper configs and the experiment log.
  The bar-count form is unchanged.

## [0.4.0] - 2026-11-19

### Added

- Generic engine discovery through Python entry points. An installed package can
  advertise a backtest adapter in the `ube.engines` group and a paper-trading
  backend in the `ube.paper_engines` group; `ube` resolves the entry point lazily
  when a config names that engine. Registration failures are isolated per plugin,
  and plugin engines are never selected by `engine="auto"`. In-process
  `ube.register_engine(...)` is unchanged. Documented in
  `docs/engines/overview.md`.

## [0.3.0] - 2026-11-06

### Added

- `ATRTakeProfit(mult, trigger="touched", scale_out=1.0, period=14, atr=None)`:
  an ATR-scaled take-profit target (`entry ± mult * ATR`) that mirrors the fixed
  `ATRStop` level and can scale out like `TakeProfit`. It requires a named `atr`
  `aux_data` series and is honoured by vectorbt, backtrader, Nautilus, and all
  paper engines.
- `RiskRewardTP(ratio, stop, trigger="touched", scale_out=1.0)`: a take-profit
  anchored at a multiple of the linked stop's initial risk, set once at entry.
  `stop` is a `StopLoss`, `ATRStop`, `TrailingStop`, or `ChandelierExit`; a nested
  ATR stop resolves the same named `atr` `aux_data` series as a top-level one.
  Honoured by vectorbt (via the core re-timing fold), backtrader, Nautilus, and all
  paper engines; vectorbt rejects partial `scale_out`, as it does for the other
  take-profits. `risk_reward_initial_risk_distance` /
  `risk_reward_take_profit_level` expose the risk and target computations, and
  `exit_atr_config` resolves a nested ATR config.
- `TrailingStop(..., activation=...)`: the stop now holds a static entry-anchored
  level (`entry * (1 - percent)` long / `entry * (1 + percent)` short) until price
  moves `activation` in the favourable direction, then trails the running
  peak/trough. The default `activation=None` preserves the previous behaviour. The
  level is computed in core, so vectorbt, backtrader, Nautilus, and all three paper
  engines share it.
- Statistics: integrate StratStat (`stratstat>=0.1.0`). `BacktestResult.stats`
  is computed eagerly by `ube.run()` across the returns, trades, exposure, and
  benchmark tiers; paper sessions replace the current wide-format stats row in
  sqlite on every trade close and expose `PaperState.stats()` with
  `load_stats()` / `save_stats()`. `result.metrics` is unchanged (`None`).

## [0.2.0] - 2026-11-05

### Changed

- **Breaking:** signals are decision-time. A flag on bar `t` means "decided at the
  close of bar `t`", and a new `BacktestConfig.execution_timing` chooses the fill
  bar: `"next_open"` (default — bar `t+1`'s open), `"next_close"` (bar `t+1`'s
  close), or `"same_close"` (bar `t`'s close). Previously vectorbt and nautilus
  filled on the signal bar's close while backtrader filled on the next bar's open,
  so the same signals produced different results per engine. All engines now honour
  the same setting. Set `execution_timing="same_close"` to restore the old
  vectorbt/nautilus behaviour.
- Paper trading on Nautilus, vectorbt, and backtrader carries a decision taken on a
  step's final bar in `PaperState.pending_decision` and executes it on the first
  subsequent bar using the configured timing. This preserves final-bar signals across
  one-bar polls; vectorbt/backtrader still require the replay history needed to rebuild
  an open position. The paper-state sqlite schema migrates automatically.
- `run_auto()` passes vectorbt/backtrader the full supplied series instead of the
  post-cursor suffix, so a carried position can resume across one-bar polls instead of
  failing when the fetch window excludes the entry bar.
