# Risk and Costs

Risk configuration has two independent halves: **how much** to trade
(`SizeModel`) and **when to leave** (`RiskConfig.exit`). Signals still open and
close positions; the configured exits are *additional* protective/target rules
that fire between signal bars.

```python
config = ube.BacktestConfig(
    instrument=ube.Instrument(
        symbol="XAUUSD", asset_class="commodities", settlement_currency="USD",
    ),
    engine="vectorbt",
    risk=ube.RiskConfig(
        sizing=ube.SizeModel(kind="fixed_fraction", value=0.10, leverage=10.0),
        exit=(
            ube.StopLoss(percent=0.02),               # hard stop, 2% from entry
            ube.TakeProfit(percent=0.06, scale_out=1.0),
            ube.TrailingStop(percent=0.015),          # trails the running peak
            ube.TimeExit(bars=48),                    # bail out after 48 bars
        ),
    ),
    engine_overrides={"starting_balance": 10_000.0},
)
```

## Position Sizing

`RiskConfig` contains a `SizeModel` and an ordered tuple of exits. Available
sizing kinds are:

| Kind | `value` | Meaning |
|---|---|---|
| `fixed_fraction` | required | Allocate `value` fraction of capital to position notional. This is *allocation*, not risk-per-stop sizing. |
| `fixed_units` | required | Use exactly `value` units before adapter lot constraints. |
| `volatility_target` | required | Size to a target portfolio-volatility fraction using a supplied volatility series. |
| `all_in` | forbidden | Allocate available capital, reserving entry fees when applicable. |
| `equal_weight` | forbidden | Divide capital across `n` positions; adapters currently run the single-instrument sizing path. |

`SizeModel.leverage` is the account's **buying power** multiplier for
margin-capable account configurations: a position may commit at most
`equity * leverage` of notional (plus entry fee). Cash account overrides force
effective leverage to one. Adapters quantize orders to asset-class lot increments
(flooring, never rounding up), so the final quantity may be lower than the raw
sizing formula.

The buying-power rule is applied identically by every engine (vectorbt,
backtrader, nautilus) and by paper trading:

- `all_in` / `fixed_fraction` / `equal_weight` spend the buying power — their
  fraction is applied to `equity * leverage` (so `all_in` with `leverage=3`
  commits 3x equity).
- `volatility_target` sizes off **unleveraged equity** (`units = value * equity /
  (price * vol)`); leverage is a *ceiling*, not a multiplier. It composes with the
  account's buying power rather than compounding with it (`value/vol` turns of
  equity, admitted only when `value/vol <= leverage`).
- A request beyond the buying power — including a `volatility_target` whose
  `value/vol` exceeds `leverage`, or a near-zero `vol` — raises a loud
  `EngineError` on every engine. It is never silently clipped to available cash.

> **Breaking change (0.7.5):** a leveraged `volatility_target`
> (`leverage > 1`) used to compound the multiplier: exposure was
> `(value / vol) * leverage`. It is now `value / vol`, capped by `leverage`.
> Runs with `leverage == 1` and `value / vol <= 1` are unchanged; a `leverage == 1`
> target that implies more than one turn of exposure now raises instead of sizing
> beyond cash.

`volatility_target` requires a named `aux_data` series via `SizeModel.vol`:

```python
ube.SizeModel(kind="volatility_target", value=0.15, vol="realized_vol")
# ... ube.run(..., aux_data={"realized_vol": vol_series})
```

The library never estimates volatility from the signal bars; if the named series
is missing the adapter raises `ConfigError` before the engine runs.

## Exits

`RiskConfig.exit` accepts a single exit or an ordered sequence of exits. The
core exposes eight exit configs:

| Class | Signature | Description |
|---|---|---|
| `StopLoss` | `(percent, trigger="touched")` | Static stop a fixed fraction from entry; never ratchets. |
| `TakeProfit` | `(percent, scale_out=1.0, trigger="touched")` | Fixed target a fraction beyond entry; can partially scale out. |
| `ATRTakeProfit` | `(mult, trigger="touched", scale_out=1.0, period=14, atr=None)` | Target `mult × ATR` beyond entry; moves with ATR and can partially scale out. Requires a named `atr` aux series. |
| `RiskRewardTP` | `(ratio, stop, trigger="touched", scale_out=1.0)` | Target at `ratio ×` the linked stop's initial risk, anchored at entry; can partially scale out. |
| `TrailingStop` | `(percent, trigger="touched", activation=None)` | Percentage stop that trails the running peak (long) / trough (short) since entry. With `activation`, a static entry-anchored stop applies until price moves that fraction favourably. |
| `ATRStop` | `(mult, trigger="touched", trailing=False, period=14, atr=None)` | Stop `mult × ATR` from entry; `trailing=True` ratchets it. Requires a named `atr` aux series. |
| `ChandelierExit` | `(mult, trigger="touched", period=14, atr=None)` | Running high/low offset by `mult × ATR`. Requires a named `atr` aux series. |
| `TimeExit` | `(bars=None, duration=None)` | Close after `bars` bars, or at the first bar at/after entry + `duration` (a `timedelta`). Exactly one form is required. |

### The trigger rule

Every price-level exit has a `trigger`:

- `"touched"` (default) — the bar fires if its **high/low** reached the level,
  even if the close did not.
- `"close"` — only the bar's **close** is compared to the level.

`TimeExit` has no `trigger`; it fills at the bar close under the engine's
execution-timing rules.

A `"close"`-triggered exit is a *decision* at the bar close: it fills on the
execution bar for that decision (the next bar's open under `next_open`, otherwise a
bar close), identically on every engine. In particular, a close that crosses the
level on the entry bar under `next_open` exits at the **next** bar's open — it is
never booked back onto the entry bar's own close.

### Holding-period exits: bars or wall-clock duration

`TimeExit` has two mutually exclusive forms:

- `TimeExit(bars=n)` counts **bars**: the exit fires at `entry_bar + n`, regardless of
  how much time those bars span.
- `TimeExit(duration=d)` measures **elapsed wall-clock time** (`d` is a
  `datetime.timedelta`): the exit fires at the first bar whose timestamp is at or after
  `entry_bar.timestamp + d`. This is the form to use on irregular bars (event-driven,
  custom, or session bars), where a bar count does not correspond to a fixed holding
  period.

The duration is exact elapsed time in UTC, measured against the timestamp at which each
bar formed. UBE deliberately performs no exchange-calendar or session-aware adjustment,
so a duration spanning a session break, holiday, or DST change is still that exact
elapsed time; "one trading day" must be expressed as a bar count or by the caller.
Because the trigger is a timestamp comparison against the sorted bar index, a duration
that falls between bars fires on the next bar (e.g. a 12h exit on bars at +11h and +13h
fires at +13h), and a duration beyond the last bar never fires.

```python
ube.TimeExit(bars=48)                          # 48 bars after entry
ube.TimeExit(duration=timedelta(hours=12))     # first bar at/after entry + 12h
```

```python
ube.StopLoss(percent=0.02)                     # intrabar touch
ube.StopLoss(percent=0.02, trigger="close")    # close-only confirmation
```

### Stop types, one by one

```python
# Static stop: long stop = entry * (1 - percent), short stop = entry * (1 + percent)
ube.StopLoss(percent=0.02)

# Fixed target: long target = entry * (1 + percent), short target = entry * (1 - percent)
ube.TakeProfit(percent=0.04)

# ATR-scaled target: long target = entry + mult * ATR, short target = entry - mult * ATR
ube.ATRTakeProfit(mult=2.0, period=14, atr="atr_1h")

# Trailing percentage stop: long stop = running_high * (1 - percent)
ube.TrailingStop(percent=0.02)

# ATR stop, entry-anchored: stop = entry -/+ mult * ATR
ube.ATRStop(mult=2.0, period=14, atr="atr_1h")

# ATR stop, trailing variant: ratchets with the favourable extreme, never loosens
# below the entry-anchored stop
ube.ATRStop(mult=2.0, period=14, atr="atr_1h", trailing=True)

# Chandelier: running_high - mult * ATR (long), running_low + mult * ATR (short)
ube.ChandelierExit(mult=3.0, period=14, atr="atr_1h")

# Holding-period exit: bar count (regular bars) or wall-clock duration (any bars)
ube.TimeExit(bars=24)
ube.TimeExit(duration=timedelta(hours=24))
```

Stops (`StopLoss`, `TrailingStop`, `ATRStop`, `ChandelierExit`, `TimeExit`)
always exit **100%** of the remaining position. Only the take-profits
(`TakeProfit`, `ATRTakeProfit`, `RiskRewardTP`) can exit a fragment; see scale-out
below.

### Risk/reward take-profit

`RiskRewardTP` anchors a target at a multiple of the linked stop's *initial* risk:

```python
stop = ube.StopLoss(percent=0.02)
exit=(
    stop,
    ube.RiskRewardTP(ratio=2.0, stop=stop),   # entry ± 2 × (entry × 0.02)
)
```

The risk reference depends on the linked stop:

| Linked stop | Initial risk |
|---|---|
| `StopLoss`, `TrailingStop` | `entry × percent` |
| `ATRStop` | `mult × ATR` at the entry bar |
| `ChandelierExit` | distance from entry to the entry bar's chandelier level: `high[entry_bar] - mult × ATR` long, `low[entry_bar] + mult × ATR` short |

The target is set once at entry and does not follow a trailing stop. An
ATR-consuming linked stop (or `ChandelierExit`) requires the same named `atr`
aux series as configuring that stop directly; the library never computes ATR from
the signal bars. The linked stop is a *risk reference*: list it in the same
`exit` tuple (as above) when you also want it to trade.

### ATR and Chandelier need auxiliary data

`ATRStop`, `ATRTakeProfit`, and `ChandelierExit` never compute ATR from the
signal bars. They must name an `aux_data` entry via the `atr` key, and you must
supply it. A missing name raises `ConfigError` before the engine starts:

```text
ConfigError: ATRStop requires an 'atr' key referencing an aux_data series (§5.2);
ATR is never computed from the signal data bars
```

The named series can be either form:

```python
# (a) A precomputed ATR array on the main bar grid: 1-D, length == number of bars.
ube.ATRStop(mult=2.0, atr="atr_1h")
ube.run(md, signals, config, aux_data={"atr_1h": atr_series})

# (b) A signal-timeframe OHLCV MarketData: the adapter computes Wilder's ATR
#     with the exit's `period` on those bars, forward-fills it onto the bar grid,
#     and shifts it one bar so a bar never sees the ATR it is inside (no look-ahead).
ube.ChandelierExit(mult=3.0, period=14, atr="atr_4h")
ube.run(md, signals, config, aux_data={"atr_4h": market_data_4h})
```

When a `MarketData` is supplied, it must span the signal/price period (start at
or before the first bar and reach within one aux bar of the last), or the adapter
raises `DataShapeError`.

**Causality.** A `MarketData` aux series is shifted one aux bar before it is
forward-filled, so a main bar never sees the ATR of the aux bar it is inside. A
precomputed array is used **verbatim**: if you derive it from the same bars you are
backtesting, lag it yourself (for example, shift it one bar and fill the first value)
so the number an entry-anchored exit reads at `entry_bar` was known before that bar
closed. This matters most for levels fixed at entry — a non-trailing `ATRStop`, and a
`RiskRewardTP` whose linked stop is an `ATRStop` or `ChandelierExit` — which read the
ATR at `entry_bar` once. The adapter does not auto-lag precomputed arrays; that
remains the caller's responsibility. See
[Tutorial 3](tutorials.md#tutorial-3-atr-based-exits-with-auxiliary-data) and
[Tutorial 11](tutorials.md#tutorial-11-engine-computed-atr-from-aux-bars) for
worked examples.

### Scale-out (partial take-profits)

`TakeProfit.scale_out` is the fraction of the position to exit when that target
fires, in `(0, 1]`. Layer several targets to scale out of a winner:

```python
risk=ube.RiskConfig(
    sizing=ube.SizeModel(kind="fixed_fraction", value=0.10, leverage=10.0),
    exit=(
        ube.TakeProfit(percent=0.02, scale_out=0.50),  # bank half at +2%
        ube.TakeProfit(percent=0.04, scale_out=0.50),  # bank the rest at +4%
        ube.StopLoss(percent=0.02),                    # protects whatever remains
    ),
)
```

Constraints:

- The `TakeProfit.scale_out` fractions must sum to at most `1.0`; a larger sum
  raises `ConfigError` at `RiskConfig` construction.
- Each `TakeProfit` fires at most once; the fractions are evaluated on the
  position remaining when it fires.
- Stops always take the whole remaining position regardless of scale-out.

### Ordering and same-bar collisions

Exits are evaluated in the order given. OHLC bars do not reveal the true
intrabar path, so when a single bar touches more than one level, UBE resolves
the winner deterministically by proximity to the bar's **open** (the level price
reaches first). Exact ties fall back to the configured order. This makes "which
exit fired" a function of the bar's geometry, not the config order, but two
engines can still report different prices/timing because their native fill models
differ. Compare `fill` events before comparing derived tables (see
[Troubleshooting](troubleshooting.md)).

#### Signals vs. touched exits on the same bar (`next_open`)

Under the default `execution_timing="next_open"` a signal executes at the **open**
of the execution bar. A touched stop/target, by contrast, can only be reached
*after* the open — price has to travel there. So a closing/reversal signal that
lands on the same bar as an intra-bar stop/target touch **wins**, and the position
leaves at the open, not at the level:

* **No gap** — the open is on the normal side of every level. The signal fills at
  the open; an intra-bar touch that a real broker would never have reached is
  discarded. Every engine books this (the shared rule lives in
  `ube.core.risk.open_precedence_exit`).
* **Gap** — the open is already at/beyond a level (a long opens at or below its
  stop, or at or above its target). That level triggers at the open and fills at
  the **open price** (worse than the level), labelled with its risk reason
  (`stop_loss`/`take_profit`); the signal then reverses at the open. This is the
  one case where a level beats the signal, because the gap happened *at* the open.

This removes the physically impossible "exit at the stop level **and** reverse at
the open in the same bar" sequence some engines previously printed.

**vectorbt.** The native VectorBT fold uses a conservative stop-first model: a
same-bar stop fills at its level and drops any same-bar reversal. Rather than
expose that as an engine-specific divergence, the adapter re-implements the rule
above when `execution_timing="next_open"`: at the leg's resolved exit bar it calls
`open_precedence_exit`, reprices the close to the open (labelling a gap through a
level with its risk reason), and — when the signal reverses — synthesises the
dropped opposite leg at the same open. The synthesised leg's realised PnL is folded
into the running equity that sizes later entries, so the ledger stays correct from
that bar on. `next_close`/`same_close` are unchanged: there the signal fill *is* the
close, so intra-bar touches legitimately precede it.

**Same-side re-entries after an entry-bar exit.** vectorbt's native stops ignore the
bar a position opened on, so under `next_open` a position stopped or taken profit on
its **own entry bar** stays *open* in vectorbt while the core has already closed it.
A later same-side entry signal is then swallowed — vectorbt thinks it is still
positioned. The adapter synthesises those swallowed entries (chaining each through
its own exit and folding its realised PnL into the running equity that sizes later
entries), so no re-entry is dropped and the round trips match
`backtrader`/`nautilus` in both backtest and paper
(`tests/integration/test_same_bar_reentry_parity.py`).

**Labels and paper parity.** Every engine now labels a gapped-through exit by its
risk reason (`stop_loss`/`take_profit`), not `signal`, at the open price. In paper
trading the entry fill lags its submission by one bar, so a reversal signalled before
that fill lands is booked **causally** — entry, then the level-labelled close at the
gap open, then the flipped leg on the same bar — rather than closing a position that
is not yet on the books. The parity suites
(`tests/parity/test_same_bar_precedence.py`,
`tests/integration/test_risk_timing_parity.py`) assert this across backtest and paper
engines.

## Cost Model

`CostModel` rates are fractions, not percentages: `0.001` is 0.1%. Each field
defaults to `0.0` (a bare `CostModel()` is zero-cost):

| Field | Charged | Notes |
|---|---|---|
| `commission` | per fill, fraction of notional | |
| `slippage` | per fill, fraction of fill price | A BUY pays `price * (1 + slippage)`, a SELL receives `price * (1 - slippage)`. |
| `funding` | per funding period, fraction of notional | Applies to both sides (perps, forex swap). A negative rate models funding *received*. |
| `borrow` | per funding period, fraction of notional | Short side only (stocks, futures). |

The funding/borrow period is the instrument's `funding_interval_hours` schedule
(default `8.0` hours; see the [Instrument reference](api-reference.md)). When no
model is supplied,
`resolve_cost_model()` provides the library default for the instrument's asset
class: `crypto_perp` resolves to `commission=0.0005`, `funding=0.0001`; every
other asset class resolves to zero-cost until the per-asset-class defaults land.
Review those defaults and `resolve_cost_model()` in `src/ube/core/cost.py`.

```python
cost_model=ube.CostModel(commission=0.0004, slippage=0.0002, funding=0.0001)
```

For engine-specific account, lot-size, FX, and funding overrides, see the
[adapter references](engines/overview.md).
