# VectorBT Adapter

Use `engine="vectorbt"` with the optional `vectorbt` package installed. The
adapter translates canonical bars and signals into a VectorBT portfolio, then
folds the resulting execution records into UBE's event ledger.

## Mapping and Behavior

- The adapter supports the canonical single-instrument backtest input.
- Common UBE sizing, exits, costs, instrument metadata, and optional auxiliary
  series are translated by the adapter; lot increments and account constraints
  can change the final size.
- UBE derives a running size series so later entries use equity after realized
  costs. Native VectorBT output is not itself the canonical ledger.
- Paper trading uses replay windows so the backend can reconstruct position and
  indicator context from supplied history. Callers must provide enough historical
  bars for the open position and configured warmup needs.
- A decision on the final bar of a poll is persisted and applied to the first later
  execution bar. Open positions still require replay history from their entry bar;
  passing only the newest bar is not sufficient to resume a vectorbt paper window.
- For close-only feeds, a `next_open` fill is simulated at the next candle's recorded
  open when that candle arrives; this is not live order routing at that open.
- Under `next_open`, a closing/reversal signal that executes on a bar whose range also
  touches the open position's stop/target is resolved with the shared
  `open_precedence_exit` rule: the signal (or a gap through the level) fills at the
  **open**, and the reversal leg that native VectorBT would drop is synthesised at the
  same open. Its realised PnL is folded into the running equity that sizes later
  entries. `next_close`/`same_close` keep VectorBT's native model.

## Limits

Vectorized execution is not tick-by-tick execution. OHLC bars do not reveal the
true intrabar path when multiple exits are touched in one bar. UBE normalizes
records to its ledger semantics, but this does not make the intrabar path known
or equivalent to a live venue. The open-precedence handling above is a
first-reachable-level approximation (open, then the level), not a fill sequence a
venue would print tick by tick.

For available engine overrides, see validation in
`src/ube/adapters/vectorbt_adapter/overrides.py`. The adapter is covered by
`tests/integration/test_vectorbt_adapter.py`,
`tests/integration/test_papertrading_vbt.py`, and
`tests/parity/test_vectorbt_parity.py`.