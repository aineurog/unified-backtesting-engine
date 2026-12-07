# Tutorials

Step-by-step guides for backtesting and paper trading with UBE.

---

## Tutorial 1: Your First Backtest

### 1. Install

```bash
pip install "unified-backtesting-engine[backtrader]"
```

From a source checkout, use `pip install -e ".[backtrader,dev,docs]"` instead.

### 2. Prepare Data

UBE accepts DataFrames, dicts, or arrays. The simplest is a DataFrame with
canonical OHLCV columns:

```python
import pandas as pd

bars = pd.DataFrame({
    "timestamp": pd.date_range("2025-01-01", periods=100, freq="h", tz="UTC"),
    "open":   [100 + i * 0.1 for i in range(100)],
    "high":   [101 + i * 0.1 for i in range(100)],
    "low":    [99 + i * 0.1 for i in range(100)],
    "close":  [100.5 + i * 0.1 for i in range(100)],
    "volume": [1000] * 100,
})

market_data = ube.MarketData.from_dataframe(bars, timestamp_col="timestamp")
```

### 3. Define Signals

Use `from_target` for a position-based strategy:

```python
import numpy as np
import ube

# Go long for bars 10-30, short for 50-70, flat otherwise
target = np.zeros(100, dtype=int)
target[10:30] = 1
target[50:70] = -1
signals = ube.from_target(target)
```

Or use `from_callable` for a dynamic strategy:

```python
def momentum(md: ube.MarketData) -> int:
    if md.close[-1] > md.close[-5]:
        return 1
    if md.close[-1] < md.close[-5]:
        return -1
    return 0

signals = ube.from_callable(momentum, market_data)
```

### 4. Configure the Run

```python
config = ube.BacktestConfig(
    instrument=ube.Instrument(
        symbol="DEMO",
        asset_class="stocks",
        settlement_currency="USD",
    ),
    engine="backtrader",
    risk=ube.RiskConfig(
        sizing=ube.SizeModel(kind="fixed_fraction", value=0.10, leverage=1.0),
        exit=(
            ube.StopLoss(percent=0.02),
            ube.TakeProfit(percent=0.04),
        ),
    ),
    engine_overrides={"starting_balance": 10_000.0},
)
```

### 5. Run and Inspect

```python
result = ube.run(market_data, signals, config)

print(result.trade_table[["entry_datetime", "exit_datetime", "side",
                           "quantity", "realized_pnl", "balance"]])
print(f"Final equity: {result.equity_curve.equity[-1]:.2f}")
```

---

## Tutorial 2: Comparing Engines

Run the same strategy on all three engines and compare:

```python
import ube

engines = ["vectorbt", "backtrader", "nautilus"]
results = {}

for eng in engines:
    cfg = ube.BacktestConfig(
        instrument=ube.Instrument(symbol="BTCUSDT", asset_class="crypto_perp",
                                 settlement_currency="USDT"),
        engine=eng,
        risk=ube.RiskConfig(
            sizing=ube.SizeModel(kind="fixed_fraction", value=0.10),
        ),
        engine_overrides={"starting_balance": 10_000.0},
    )
    results[eng] = ube.run(market_data, signals, cfg)

for eng, res in results.items():
    fills = [e for e in res.ledger.events
             if e.event_type.name == "FILL"]
    print(f"{eng:12s}: {len(fills)} fills, "
          f"equity={res.equity_curve.equity[-1]:.2f}")
```

Compare fill events first when results differ — see
[troubleshooting](troubleshooting.md).

---

## Tutorial 3: ATR-Based Exits with Auxiliary Data

ATR exits need a named `aux_data` series:

```python
import numpy as np
import ube

# Compute ATR(14) from bars
def atr(md: ube.MarketData, period: int = 14) -> np.ndarray:
    tr = np.maximum(
        md.high - md.low,
        np.maximum(
            np.abs(md.high - np.roll(md.close, 1)),
            np.abs(md.low - np.roll(md.close, 1)),
        ),
    )
    tr[0] = md.high[0] - md.low[0]
    return np.convolve(tr, np.ones(period) / period, mode="same")

market_data = ube.MarketData.from_dataframe(bars, timestamp_col="timestamp")
atr_series = atr(market_data)

config = ube.BacktestConfig(
    instrument=ube.Instrument(symbol="XAUUSD", asset_class="commodities",
                             settlement_currency="USD"),
    engine="vectorbt",
    risk=ube.RiskConfig(
        sizing=ube.SizeModel(kind="fixed_fraction", value=0.10, leverage=10.0),
        exit=(
            ube.ATRStop(mult=2.0, period=14, atr="atr_1h"),
            ube.TimeExit(bars=20),
        ),
    ),
    engine_overrides={"starting_balance": 10_000.0},
)

result = ube.run(
    market_data,
    signals,
    config,
    aux_data={"atr_1h": atr_series},
)
```

Layer an ATR-scaled target into the same `exit` tuple when you want the
take-profit distance to scale with volatility instead of a fixed percent:

```python
exit=(
    ube.ATRStop(mult=2.0, period=14, atr="atr_1h"),
    ube.ATRTakeProfit(mult=3.0, period=14, atr="atr_1h"),  # entry ± 3 × ATR
)
```

---

## Tutorial 4: Paper Trading (Single Window)

Process a batch of bars through the paper engine:

```python
import ube

paper_cfg = ube.paper.PaperConfig(
    base=ube.BacktestConfig(
        instrument=ube.Instrument(symbol="GBPUSD", asset_class="forex",
                                 settlement_currency="USD"),
        risk=ube.RiskConfig(
            sizing=ube.SizeModel(kind="fixed_fraction", value=0.10, leverage=10.0),
            exit=(ube.ATRStop(mult=1.5, period=14, atr="atr_1m"),),
        ),
        signal=ube.SignalConfig(on_opposite_signal="reverse"),
        engine_overrides={"starting_balance": 10_000.0},
    ),
    engine="vectorbt",
    starting_balance=10_000.0,
)

state = ube.paper.init(paper_cfg, run_id="gbpusd-demo", db_path="paper.db")
state, events = ube.paper.step(
    market_data,
    signals,
    state,
    paper_cfg,
    aux_data={"atr_1m": atr_series},
)
print(f"Open position: {state.open_position}")
print(f"New events: {len(events)}")
```

---

## Tutorial 5: Paper Trading (Incremental / Live-style)

For live-style processing where bars arrive incrementally:

```python
import ube

state = ube.paper.init(paper_cfg, run_id="gbpusd-live", db_path="paper.db")

# Each poll: fetch new bars, step, save
for new_bars in bar_feed:
    md = ube.MarketData.from_dataframe(new_bars, timestamp_col="timestamp")
    sig = ube.from_callable(my_strategy, md)
    state, events = ube.paper.step(
        md,
        sig,
        state,
        paper_cfg,
        aux_data={"atr_1m": atr_series},
    )
    state.save("paper.db", "gbpusd-live")
    print(f"cursor={state.last_processed_ns} events={len(events)} "
          f"open={state.open_position}")
```

Key rules:
- Always pass bars **after** the cursor for incremental engines.
- Replay backends (VectorBT, Backtrader) need context bars including the
  carried entry bar when a position is open.
- Use the same `run_id` and `db_path` for the same logical session.

---

## Tutorial 6: Paper Trading with `run_auto`

`run_auto` evaluates a signal callable over growing prefixes automatically:

```python
import ube

def signal_fn(md: ube.MarketData) -> int:
    if len(md.close) < 2:
        return 0
    return 1 if md.close[-1] > md.close[-2] else -1

state = ube.paper.init(paper_cfg, run_id="auto-demo", db_path="paper.db")
events = ube.paper.run_auto(
    market_data,
    signal_fn,
    paper_cfg,
    state=state,
)
state.save("paper.db", "auto-demo")
print(f"Processed {len(events)} events")
```

---

## Tutorial 7: Inspecting the Ledger

The ledger is the source of truth:

```python
import ube

result = ube.run(market_data, signals, config)

for e in result.ledger.events:
    kind = e.event_type.name
    if kind == "FILL":
        print(f"FILL  ts={e.timestamp} side={e.side} qty={e.quantity} "
              f"px={e.price} reason={e.exit_reason}")
    elif kind == "COMMISSION":
        print(f"COMMISSION amount={e.amount}")
    elif kind == "FUNDING_PAYMENT":
        print(f"FUNDING amount={e.amount}")
```

Rebuild the derived views from a ledger. Mark-to-market needs the bars and the
instrument metadata, and `run_id` is keyword-only:

```python
from ube.core.result import BacktestResult

result2 = BacktestResult.from_ledger(
    result.ledger,
    config,
    market_data={config.instrument.symbol: market_data},
    instruments={config.instrument.symbol: config.instrument},
    run_id="rebuild",
)
```

---

## Tutorial 8: Custom Sizing

```python
import ube

config = ube.BacktestConfig(
    instrument=ube.Instrument(symbol="ETHUSDT", asset_class="crypto_perp",
                             settlement_currency="USDT"),
    engine="backtrader",
    risk=ube.RiskConfig(
        sizing=ube.SizeModel(
            kind="volatility_target",
            value=0.15,        # 15% annualized vol target
            leverage=1.0,
            vol="realized_vol",  # name in aux_data
        ),
    ),
    engine_overrides={"starting_balance": 50_000.0},
)

result = ube.run(market_data, signals, config,
                 aux_data={"realized_vol": vol_series})
```

---

## Tutorial 9: Multi-Instrument Portfolio

A portfolio run shares one pool of capital across several instruments. Declare the
instruments and the split in a `PortfolioConfig`, set it on `BacktestConfig.portfolio`,
and pass `{symbol: MarketData}` plus `{symbol: Signals}` mappings to `ube.run`. Each leg
is still executed by the configured engine; UBE seeds every leg with its share of the
shared account and merges the per-leg ledgers into one combined equity curve.

```python
import ube

aapl = ube.Instrument(symbol="AAPL", asset_class="stocks", settlement_currency="USD")
msft = ube.Instrument(symbol="MSFT", asset_class="stocks", settlement_currency="USD")
goog = ube.Instrument(symbol="GOOG", asset_class="stocks", settlement_currency="USD")

portfolio = ube.PortfolioConfig(
    instruments=(aapl, msft, goog),
    base_currency="USD",
    allocation=ube.EqualWeight(),          # 1/3 of the shared pool per leg
)

config = ube.BacktestConfig(
    instrument=aapl,                       # must be one of the portfolio instruments
    base_currency="USD",                   # must match portfolio.base_currency
    portfolio=portfolio,
    engine="nautilus",
    risk=ube.RiskConfig(sizing=ube.SizeModel(kind="all_in")),
    engine_overrides={"starting_balance": 100_000.0},
)

data = {"AAPL": md_aapl, "MSFT": md_msft, "GOOG": md_goog}
signals = {"AAPL": sig_aapl, "MSFT": sig_msft, "GOOG": sig_goog}
result = ube.run(data, signals, config)

print(f"Combined equity: {result.equity_curve.equity[-1]:.2f}")
for symbol in result.equity_curve_by_instrument:
    trades = sum(1 for trade in result.trades if trade.instrument_id == symbol)
    print(f"{symbol}: {trades} trades")
```

Use `FixedWeight` for a non-uniform split:

```python
portfolio = ube.PortfolioConfig(
    instruments=(aapl, msft, goog),
    base_currency="USD",
    allocation=ube.FixedWeight(weights={"AAPL": 0.5, "MSFT": 0.3, "GOOG": 0.2}),
)
```

Rules:

- `PortfolioConfig` symbols must be unique, and the data/signal mapping keys must match
  them exactly (`ConfigError` otherwise).
- Both `base_currency` and `portfolio.base_currency` must be declared and agree.
- `config.instrument` must be one of the portfolio instruments.
- `FixedWeight` fractions must be finite, non-negative, sum to at most `1.0`, and cover
  every instrument; any unallocated fraction stays in cash.
- `fixed_units` sizing is rejected for a shared-capital portfolio — use a
  capital-proportional model such as `all_in` or `fixed_fraction`.

---

## Tutorial 10: Saving and Loading Results

```python
import ube

result = ube.run(bars, signals, config)
result.save("my_result.pkl")

# Later
from ube.core.result import BacktestResult
loaded = BacktestResult.load("my_result.pkl")
print(loaded.trade_table)
```

Only load pickles from trusted sources.

---

## Tutorial 11: Engine-Computed ATR from Aux Bars

Instead of precomputing an ATR array, hand UBE a signal-timeframe OHLCV
`MarketData` as the named aux series. The adapter computes Wilder's ATR on those
bars (using the exit's `period`), forward-fills it onto the main grid, and shifts
it one bar so there is no look-ahead.

```python
import ube

# bars_4h is a MarketData of the higher timeframe you want ATR measured on.
config = ube.BacktestConfig(
    instrument=ube.Instrument(symbol="XAUUSD", asset_class="commodities",
                             settlement_currency="USD"),
    engine="vectorbt",
    risk=ube.RiskConfig(
        sizing=ube.SizeModel(kind="fixed_fraction", value=0.10, leverage=10.0),
        exit=(ube.ATRStop(mult=2.0, period=14, atr="atr_4h"),),
    ),
    engine_overrides={"starting_balance": 10_000.0},
)

result = ube.run(md, signals, config, aux_data={"atr_4h": bars_4h})
```

Compare with [Tutorial 3](#tutorial-3-atr-based-exits-with-auxiliary-data), which
passes a precomputed `atr_series` array (length must equal the number of main
bars) instead. Both forms require the `atr=` name; the library never derives ATR
from the signal bars, and a missing name or series raises `ConfigError`.

---

## Tutorial 12: Trailing Stops

A `TrailingStop` follows the favourable extreme since entry and never loosens,
locking in gains while leaving room to run.

```python
import ube

config = ube.BacktestConfig(
    instrument=ube.Instrument(symbol="BTCUSDT", asset_class="crypto_perp",
                             settlement_currency="USDT"),
    engine="backtrader",
    risk=ube.RiskConfig(
        sizing=ube.SizeModel(kind="fixed_fraction", value=0.10, leverage=5.0),
        exit=(
            ube.StopLoss(percent=0.03),           # initial hard stop
            ube.TrailingStop(percent=0.02),       # then trail 2% off the peak
            ube.TimeExit(bars=96),                # optional backstop
        ),
    ),
    engine_overrides={"starting_balance": 10_000.0},
)

result = ube.run(md, signals, config)
```

By default the trail is armed on the entry bar. Set `activation` to wait for a
favourable move first; before that the stop is the static entry-anchored level:

```python
ube.TrailingStop(percent=0.02, activation=0.015)
# long: entry * 0.98 until price reaches entry * 1.015, then trail 2% off the peak
```

Use an ATR-trailing stop when you want the trail distance to scale with
volatility rather than a fixed percentage:

```python
exit=(ube.ATRStop(mult=2.5, period=14, atr="atr_1h", trailing=True),)
```

`ATRStop(..., trailing=True)` ratchets with the favourable extreme but never
loosens below the entry-anchored stop. `ChandelierExit` is the other
volatility-trailing family (running high/low minus `mult × ATR`). All of these
require the named `atr` aux series described above.

To make an exit evaluate only on closes (ignoring intrabar touches), set
`trigger="close"`:

```python
exit=(ube.TrailingStop(percent=0.02, trigger="close"),)
```

---

## Tutorial 13: Layered Exits and Scale-Out

Layer stops, targets, and a time exit in one ordered tuple. Multiple
`TakeProfit` entries with `scale_out` break a winner into pieces; stops always
exit whatever remains.

```python
import ube

config = ube.BacktestConfig(
    instrument=ube.Instrument(symbol="EURUSD", asset_class="forex",
                             settlement_currency="USD"),
    engine="nautilus",
    risk=ube.RiskConfig(
        sizing=ube.SizeModel(kind="fixed_fraction", value=0.10, leverage=10.0),
        exit=(
            ube.StopLoss(percent=0.01),                    # 1% hard stop
            ube.TakeProfit(percent=0.02, scale_out=0.50),  # bank half at +2%
            ube.TakeProfit(percent=0.04, scale_out=0.50),  # bank the rest at +4%
            ube.TrailingStop(percent=0.015),               # trail the remainder
            ube.TimeExit(bars=72),                         # time backstop
        ),
    ),
    engine_overrides={"starting_balance": 10_000.0},
)

result = ube.run(md, signals, config)

for t in result.trades:
    print(t.exit_reason, t.net_pnl)
```

Size the target from the stop instead of a fixed percent with `RiskRewardTP`; the
target is set at entry from the linked stop's initial risk and does not follow a
trailing stop:

```python
stop = ube.StopLoss(percent=0.01)
exit=(stop, ube.RiskRewardTP(ratio=2.0, stop=stop))  # target = entry ± 2 × 1%
```

Rules to remember:

- `TakeProfit.scale_out` fractions must sum to at most `1.0`.
- Exits are evaluated in order; when one bar touches several levels, the winner
  is chosen by proximity to the bar's open (see
  [risk and costs](risk-and-costs.md#ordering-and-same-bar-collisions)).
- Check `exit_reason` on each `Trade` to confirm which rule fired.