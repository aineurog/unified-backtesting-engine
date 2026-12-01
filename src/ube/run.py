"""Top-level ``ube.run`` orchestrator (§4.8, §7.1, §5.2).

:func:`run` is the single user-facing entry point that ties the Phase-1 core together
behind one call: it standardizes the inputs, resolves the engine, runs the adapter,
attaches the benchmark, and records the run to the experiment log — in that order. It is
deliberately a thin orchestrator: every piece of real work is a Phase-1 core function or
adapter, so the orchestration itself carries no engine-specific logic (§4.2).

The inputs mirror the canonical contract:

* ``data`` — any of the four shapes :meth:`~ube.core.data.MarketData.standardize`
  accepts (DataFrame / array / dict / records) or an already-standardized
  :class:`~ube.core.data.MarketData`; a ``{instrument_id: MarketData}`` mapping for a
  portfolio run (forwarded as-is — the adapter decides support).
* ``signals`` — a :class:`~ube.core.signals.Signals` or a 4-column signal
  :class:`pandas.DataFrame`; richer encodings (a ``-1/0/1`` target array or a per-bar
  callable) are converted *first* via :func:`~ube.core.signals.from_target` /
  :func:`~ube.core.signals.from_callable`, not guessed here.
* ``config`` — the full :class:`~ube.core.config.BacktestConfig`. Its
  ``execution_timing`` decides when a decision-time signal fills: ``"next_open"``
  (default — the following bar's open), ``"next_close"`` (following bar's close), or
  ``"same_close"`` (the signal bar's own close). A signal flag on bar ``t`` always
  means "decided at the close of ``t``"; only the execution bar changes.
* ``aux_data`` — a flat ``name -> value`` mapping referenced by name from exit configs
  (e.g. ``ATRStop(atr="atr_12h")``). A value may be a precomputed 1-D array (length
  must match ``data``'s bar count), or a :class:`~ube.core.data.MarketData` of the
  *signal-timeframe OHLCV* — in which case the adapter computes the ATR internally (with
  no look-ahead bias) and aligns it to ``data``'s bar grid. When a referenced name is
  absent the library computes the series from ``data``.

Engines are registered lazily (:func:`ensure_builtin_engines_registered`) so that
``import ube`` never hard-requires an optional engine dependency (§6 pyproject).
"""

from __future__ import annotations

import hashlib
import importlib.util
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ube.adapters import get_engine, register_engine, resolve_engine_name
from ube.core.benchmark import BenchmarkConfig, BenchmarkCurve, build_benchmark
from ube.core.calendar import resolve_calendar, validate_in_session, validate_timestamps
from ube.core.config import BacktestConfig
from ube.core.data import MarketData
from ube.core.errors import ConfigError, DataShapeError, InvalidInstrumentError, InvalidSignalError
from ube.core.execution_grid import build_execution_plan
from ube.core.experiment_log import DataReference, ExperimentLog, PortfolioDataReference
from ube.core.fx import (
    declared_fx_rates,
    resolve_fx_rate,
    stablecoin_peg_rate,
    warn_stablecoin_peg,
)
from ube.core.instrument import resolve_settlement_currency
from ube.core.ledger import EventLedger, EventType, FXSeries, LedgerEvent
from ube.core.portfolio import (
    DEFAULT_PORTFOLIO_BALANCE,
    PortfolioConfig,
    allocation_weights,
)
from ube.core.result import BacktestResult, result_hash
from ube.core.signals import Signals


def _as_utc_timestamp(value: Any) -> pd.Timestamp:
    """Coerce a ``date_range`` bound to a tz-aware UTC ``Timestamp`` (§7.2)."""
    ts = pd.Timestamp(value)
    return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")


def _window_mask(index: pd.DatetimeIndex, start: Any, end: Any) -> np.ndarray:
    """Boolean mask of bars inside the inclusive ``[start, end]`` window."""
    mask = np.ones(len(index), dtype=bool)
    if start is not None:
        mask &= index >= _as_utc_timestamp(start)
    if end is not None:
        mask &= index <= _as_utc_timestamp(end)
    return mask


def _slice_market_data(md: MarketData, start: Any, end: Any) -> tuple[MarketData, np.ndarray]:
    """Restrict ``md`` to the inclusive ``[start, end]`` window (§7.2).

    Returns the sliced ``MarketData`` and the boolean mask (over the original bars) so
    aligned ``aux_data`` can be sliced by the same positions. Raises ``DataShapeError``
    when the window excludes every bar — never a silent empty run.
    """
    # MarketData guarantees a tz-aware DatetimeIndex (raised at construction otherwise),
    # but a date_range window is a time-bar concept: reject an event-bar index explicitly
    # rather than relying on an assertion (which ``python -O`` removes).
    index = md.index
    if not isinstance(index, pd.DatetimeIndex):
        raise DataShapeError(
            "date_range slicing requires time bars (a DatetimeIndex); got "
            f"{type(index).__name__} — event bars have no wall-clock window (§7.2)"
        )
    mask = _window_mask(index, start, end)
    if not mask.any():
        raise DataShapeError(
            f"date_range {start!r}..{end!r} excludes every bar "
            f"(data spans {md.index[0]}..{md.index[-1]})"
        )
    sliced = MarketData(
        open=md.open[mask],
        high=md.high[mask],
        low=md.low[mask],
        close=md.close[mask],
        volume=md.volume[mask],
        index=md.index[mask],
    )
    return sliced, mask


def _slice_aux_data(
    aux_data: Mapping[str, Any],
    mask: np.ndarray,
    start: object,
    end: object,
) -> Mapping[str, Any]:
    """Slice ``aux_data`` to match a date_range-sliced single-instrument run.

    Precomputed arrays are sliced by ``mask`` (length-aligned to the data bars); an
    ``aux_data`` ``MarketData`` is sliced to the same timestamp window.
    """
    out: dict[str, Any] = {}
    for name, val in aux_data.items():
        if isinstance(val, MarketData):
            out[name] = _slice_market_data(val, start, end)[0]
        else:
            out[name] = np.asarray(val)[mask]
    return out


def _slice_signals(sig: Signals, mask: np.ndarray) -> Signals:
    """Slice the four boolean signal columns by the same bar ``mask`` (§6.1, §7.2)."""
    return Signals(
        long_entry=sig.long_entry[mask],
        long_exit=sig.long_exit[mask],
        short_entry=sig.short_entry[mask],
        short_exit=sig.short_exit[mask],
    )


def _warmup_slice_market_data(md: MarketData, n: int) -> MarketData:
    """Drop the first ``n`` bars of ``md`` positionally, to mirror the engine's warm-up
    exclusion (§7.2) so a benchmark built from the result lines up bar-for-bar with the
    strategy curve.
    """
    if n <= 0:
        return md
    return MarketData(
        open=md.open[n:],
        high=md.high[n:],
        low=md.low[n:],
        close=md.close[n:],
        volume=md.volume[n:],
        index=md.index[n:],
    )


def _two_grid_reference(
    coarse: MarketData, fine: MarketData, instrument: Any
) -> DataReference:
    """Fingerprint a two-grid run by folding the signal- and execution-grid hashes (§4.8).

    The execution log records one ``content_hash`` per run; a two-grid run is made of both
    the signal bars (decisions, indicators) and the execution bars (fills, risk path), and
    two runs that share one grid but differ in the other produce different results. Folding
    both content hashes — and reporting the execution grid's date range and bar count, the
    bars the engine actually ran on — keeps a change in either grid detectable.
    """
    coarse_ref = DataReference.from_market_data(coarse, instrument)
    fine_ref = DataReference.from_market_data(fine, instrument)
    digest = hashlib.sha256(
        (coarse_ref.content_hash + fine_ref.content_hash).encode("utf-8")
    ).hexdigest()
    return DataReference(
        instrument=instrument,
        date_range=fine_ref.date_range,
        row_count=fine_ref.row_count,
        content_hash=digest,
    )


def _union_warmup_bars(
    coarse_map: Mapping[str, MarketData],
    fine_map: Mapping[str, MarketData],
    warmup_bars: int,
) -> int:
    """Translate a portfolio ``warmup_bars`` to points of the union execution grid.

    Single-grid portfolio warm-up drops the first ``warmup_bars`` points of the combined
    union grid. On a two-grid run that union is the union of the execution grids, so the
    same wall-clock start is kept by locating the ``warmup_bars``-th union signal timestamp
    and counting execution-union points before it.
    """
    if warmup_bars <= 0:
        return 0
    coarse = np.unique(
        np.concatenate(
            [
                md.timestamps.as_unit("ns").asi8
                for md in coarse_map.values()
                if md.n_bars > 0
            ]
        )
    )
    fine = np.unique(
        np.concatenate(
            [md.timestamps.as_unit("ns").asi8 for md in fine_map.values() if md.n_bars > 0]
        )
    )
    if warmup_bars >= coarse.shape[0]:
        return int(fine.shape[0])
    return int(np.searchsorted(fine, int(coarse[warmup_bars]), side="left"))


__all__ = ["run", "ensure_builtin_engines_registered"]

#: Instrument id for the synthetic cash event booking an allocation's unspent share.
#: It carries no fills, so it never appears in trades or positions — only in the
#: combined-equity cash term.
_PORTFOLIO_CASH_ID = "__portfolio_cash__"


def _portfolio_key(key: object) -> str:
    """Normalize a portfolio data/signal key to its instrument symbol."""
    symbol = getattr(key, "symbol", None)
    if isinstance(symbol, str) and symbol.strip():
        return symbol
    return str(key)


def _normalize_portfolio_mapping(mapping: Mapping[object, Any]) -> dict[str, Any]:
    """Key a portfolio mapping by instrument symbol, rejecting collisions."""
    out: dict[str, Any] = {}
    for key, value in mapping.items():
        symbol = _portfolio_key(key)
        if symbol in out:
            raise ConfigError(
                f"duplicate portfolio key {symbol!r} (instrument labels must be unique)"
            )
        out[symbol] = value
    return out


def _resolve_portfolio_config(config: BacktestConfig) -> BacktestConfig:
    """Resolve settlement currencies and the base currency for a portfolio config."""
    portfolio = config.portfolio
    if portfolio is None:
        return config
    instruments = tuple(
        instrument
        if instrument.settlement_currency is not None
        else replace(
            instrument,
            settlement_currency=resolve_settlement_currency(instrument),
        )
        for instrument in portfolio.instruments
    )
    resolved = replace(portfolio, instruments=instruments)
    base_currency = config.base_currency or resolved.base_currency
    instrument = resolved.instrument_map[config.instrument.symbol]
    return replace(
        config,
        instrument=instrument,
        base_currency=base_currency,
        portfolio=resolved,
    )


def _standardize_portfolio_signals(
    signals: object, portfolio: PortfolioConfig
) -> dict[str, Signals]:
    """Standardize the per-instrument signal inputs for a portfolio run."""
    if isinstance(signals, Mapping):
        keyed = _normalize_portfolio_mapping(signals)
        portfolio.validate_data(list(keyed))
        return {symbol: _standardize_signals(value) for symbol, value in keyed.items()}
    if len(portfolio.instrument_ids) == 1:
        only = portfolio.instrument_ids[0]
        return {only: _standardize_signals(signals)}
    raise InvalidSignalError(
        "a multi-asset portfolio run expects signals as a "
        "{instrument_id: Signals} mapping; got "
        f"{type(signals).__name__}"
    )


def _portfolio_aux_for(
    aux_data: Mapping[str, Any] | None, symbol: str
) -> Mapping[str, Any] | None:
    """Select one leg's aux map, accepting either a flat map or ``symbol -> map``."""
    if aux_data is None:
        return None
    nested = aux_data.get(symbol)
    if isinstance(nested, Mapping):
        return dict(nested)
    return aux_data


def _portfolio_rates(
    portfolio: PortfolioConfig,
    base_currency: str,
    declared: Mapping[str, float],
) -> dict[str, float]:
    """``symbol -> rate`` converting each leg's settlement currency into the base.

    The rate comes from the caller's declared FX overrides, else the documented
    stablecoin peg (warned once per pair). An undeclared, unpegged pair raises
    :class:`~ube.core.errors.FXRateUnavailableError` — it is never assumed (§4.7).
    """
    rates: dict[str, float] = {}
    warned: set[str] = set()
    for instrument in portfolio.instruments:
        settlement = instrument.settlement_currency
        if settlement is None:  # pragma: no cover — resolved before the legs run
            raise ConfigError(
                f"portfolio instrument {instrument.symbol!r} has no settlement currency"
            )
        rate = resolve_fx_rate(settlement, base_currency, declared)
        pair_keys = {
            settlement + base_currency,
            settlement.upper() + base_currency.upper(),
        }
        if (
            stablecoin_peg_rate(settlement, base_currency) is not None
            and settlement.upper() != base_currency.upper()
            and not pair_keys & set(declared)
            and settlement.upper() not in warned
        ):
            warn_stablecoin_peg(settlement, base_currency, engine="portfolio")
            warned.add(settlement.upper())
        rates[instrument.symbol] = rate
    return rates


def _portfolio_fx_rates(
    config: BacktestConfig,
    market_data: Mapping[str, MarketData],
    instruments: Mapping[str, Any],
) -> dict[str, FXSeries] | None:
    """Build the constant FX series needed to combine several settlement currencies."""
    if not market_data:
        return None
    declared = declared_fx_rates(config.engine_overrides)
    base_currency = str(config.base_currency or "")
    grid = np.unique(
        np.concatenate(
            [
                md.timestamps.as_unit("ns").to_numpy(dtype=np.int64)
                for md in market_data.values()
            ]
        )
    )
    fx: dict[str, FXSeries] = {
        pair: FXSeries(index=grid, rate=np.full(len(grid), rate))
        for pair, rate in declared.items()
    }
    for instrument in instruments.values():
        settlement = getattr(instrument, "settlement_currency", None)
        if settlement is None:
            continue
        for pair in (
            str(settlement) + base_currency,
            str(settlement).upper() + base_currency.upper(),
        ):
            if pair in fx:
                continue
            rate = resolve_fx_rate(settlement, base_currency, declared)
            fx[pair] = FXSeries(index=grid, rate=np.full(len(grid), rate))
    return fx or None


def _merge_portfolio_ledgers(
    legs: list[tuple[str, EventLedger]],
) -> EventLedger:
    """Merge per-instrument ledgers into one chronologically ordered ledger."""
    rows: list[tuple[int, int, int, Any]] = []
    for leg_index, (_symbol, ledger) in enumerate(legs):
        for seq, event in enumerate(ledger.events):
            rows.append((int(event.timestamp), leg_index, seq, event))
    rows.sort(key=lambda row: (row[0], row[1], row[2]))
    return EventLedger(event for _ts, _leg, _seq, event in rows)


def _aligned_close(md: MarketData, grid: np.ndarray) -> np.ndarray:
    """Each union-grid point's latest close on/before it (first close before the start).

    This mirrors the ledger's mark-to-market forward fill (§4.6 step 2), but backfills
    the leading gap with the instrument's first close so a benchmark curve that starts
    before that instrument's history does not read a spurious zero price.
    """
    ts = md.timestamps.as_unit("ns").to_numpy(dtype=np.int64)
    idx = np.searchsorted(ts, grid, side="right") - 1
    valid = idx >= 0
    close = np.where(valid, md.close[np.clip(idx, 0, None)], md.close[0])
    return close.astype(np.float64, copy=True)


def _portfolio_benchmark(
    config: BacktestConfig,
    portfolio: PortfolioConfig,
    market_data: Mapping[str, MarketData],
) -> BenchmarkCurve:
    """Build the §10 benchmark for a portfolio over its combined bar grid.

    ``buy_and_hold`` is the single-instrument default; for a multi-instrument portfolio
    it is interpreted as the portfolio default, equal weight across instruments.
    ``equal_weight`` and ``custom`` apply as declared, with custom ``weights`` ordered
    like :attr:`PortfolioConfig.instrument_ids`. Each instrument's close is aligned to
    the union grid (forward-filled, leading-backfilled), then the first
    ``warmup_bars`` points are dropped so the curve lines up with the strategy.
    """
    ids = tuple(portfolio.instrument_ids)
    available = [iid for iid in ids if iid in market_data and market_data[iid].n_bars > 0]
    if not available:
        raise ConfigError("portfolio benchmark requires at least one instrument with bars")
    grid = np.unique(
        np.concatenate(
            [
                market_data[iid].timestamps.as_unit("ns").to_numpy(dtype=np.int64)
                for iid in available
            ]
        )
    )
    index = pd.DatetimeIndex(pd.to_datetime(grid, unit="ns", utc=True)).as_unit("ns")
    aligned: list[MarketData] = []
    for iid in available:
        close = _aligned_close(market_data[iid], grid)
        aligned.append(
            MarketData(
                open=close,
                high=close,
                low=close,
                close=close,
                volume=np.ones(grid.shape[0], dtype=np.float64),
                index=index,
            )
        )
    if config.warmup_bars > 0:
        aligned = [_warmup_slice_market_data(md, config.warmup_bars) for md in aligned]

    requested = config.benchmark
    if requested.kind == "buy_and_hold" and len(aligned) > 1:
        # §10 portfolio default: equal-weight across instruments.
        requested = BenchmarkConfig(kind="equal_weight")
    if requested.kind == "buy_and_hold":
        return build_benchmark(requested, aligned[0])
    return build_benchmark(requested, aligned)


def _run_portfolio_backtest(
    data: Mapping[object, Any],
    signals: object,
    config: BacktestConfig,
    *,
    aux_data: Mapping[str, Any] | None,
    execution_data: Mapping[object, Any] | None = None,
    adapter_cls: type[Any],
) -> tuple[BacktestResult, dict[str, MarketData], dict[str, MarketData] | None]:
    """Run one shared-capital portfolio backtest across every configured instrument.

    Each leg is delegated to the engine adapter exactly as a single-instrument run, but
    receives its precomputed share of the *one* shared account as its starting balance
    (``shared_balance * weight``, converted into the leg's settlement currency). The legs
    are then folded into one combined ledger and one
    :class:`~ube.core.result.BacktestResult`, so the reported equity curve is the
    portfolio's, and every fill stays traceable to its instrument. A FixedWeight split
    that does not allocate the whole pool leaves the remainder as base-currency cash, so
    the combined equity starts at the full shared balance rather than only the invested
    part.

    When ``execution_data`` is supplied, each leg is translated to its execution grid with
    :func:`~ube.core.execution_grid.build_execution_plan` before the adapter runs, exactly
    like a single-instrument two-grid run; the combined equity/benchmark are then built on
    the execution grids and the caller's ``warmup_bars`` is translated to the union
    execution grid.

    Returns the result, the standardized ``date_range``-sliced **signal** bars used, and
    (for a two-grid run) the **execution** bars the legs actually ran on; ``None`` for the
    execution mapping on a single-grid run. The caller records provenance from both.
    """
    portfolio = config.portfolio
    if portfolio is None:  # pragma: no cover — caller guarantees this
        raise ConfigError("_run_portfolio_backtest requires config.portfolio")

    keyed_data = _normalize_portfolio_mapping(data)
    portfolio.validate_data(list(keyed_data))
    market_data = {
        symbol: _standardize_data(value) for symbol, value in keyed_data.items()
    }
    signal_map = _standardize_portfolio_signals(signals, portfolio)
    instruments = portfolio.instrument_map

    fine_map: dict[str, MarketData] | None = None
    if execution_data is not None:
        fine_keyed = _normalize_portfolio_mapping(execution_data)
        if set(fine_keyed) != set(keyed_data):
            raise ConfigError(
                "execution_data must cover exactly the same instruments as data: "
                f"data={sorted(keyed_data)} execution_data={sorted(fine_keyed)}"
            )
        fine_map = {symbol: _standardize_data(v) for symbol, v in fine_keyed.items()}
    # The un-sliced signal index per leg, so a two-grid date_range run can bound the final
    # included signal bar's execution span (same rule as the single-instrument path).
    coarse_full: dict[str, pd.DatetimeIndex | None] = {}

    # §7.2: restrict every leg to the date_range window before the adapter sees it, and
    # slice its signals/aux by the same bar mask — slicing only the data silently
    # misaligns the signal columns (an InvalidSignalError at best, wrong bars at worst).
    start = end = None
    if config.date_range is not None:
        start, end = config.date_range
    sliced_data: dict[str, MarketData] = {}
    sliced_signals: dict[str, Signals] = {}
    sliced_aux: dict[str, Mapping[str, Any] | None] = {}
    for symbol in portfolio.instrument_ids:
        md = market_data[symbol]
        sig = signal_map[symbol]
        aux = _portfolio_aux_for(aux_data, symbol)
        coarse_full[symbol] = (
            md.timestamps
            if (fine_map is not None and config.date_range is not None)
            else None
        )
        if config.date_range is not None:
            md, mask = _slice_market_data(md, start, end)
            sig = _slice_signals(sig, mask)
            if aux:
                aux = _slice_aux_data(aux, mask, start, end)
        # §4.4: each leg is checked against *its own* declared calendar after slicing.
        validate_timestamps(md.timestamps, resolve_calendar(instruments[symbol]))
        sliced_data[symbol] = md
        sliced_signals[symbol] = sig
        sliced_aux[symbol] = aux

    weights = allocation_weights(portfolio.allocation, portfolio.instrument_ids)
    overrides = dict(config.engine_overrides or {})
    shared_balance = float(overrides.get("starting_balance", DEFAULT_PORTFOLIO_BALANCE))
    if not np.isfinite(shared_balance) or shared_balance <= 0.0:
        raise ConfigError(
            f"portfolio starting_balance must be finite and > 0; got {shared_balance!r}"
        )

    sizing = portfolio.sizing or config.risk.sizing
    if sizing.kind == "fixed_units":
        raise ConfigError(
            "portfolio runs cannot use fixed_units sizing: units are not scaled by the "
            "shared-capital allocation. Use all_in / equal_weight / fixed_fraction / "
            "volatility_target, or set PortfolioConfig.sizing explicitly."
        )

    base_currency = str(config.base_currency or portfolio.base_currency)
    rates = _portfolio_rates(portfolio, base_currency, declared_fx_rates(overrides))
    legs: list[tuple[str, EventLedger]] = []
    exec_used: dict[str, MarketData] | None = {} if fine_map is not None else None
    for symbol in portfolio.instrument_ids:
        weight = float(weights[symbol])
        if weight <= 0.0:
            continue
        leg_overrides = dict(overrides)
        # The engine books ``starting_balance`` in the leg's settlement currency, so
        # divide by the rate to hand it exactly ``shared_balance * weight`` in base.
        leg_overrides["starting_balance"] = shared_balance * weight / rates[symbol]
        leg_config = replace(
            config,
            instrument=instruments[symbol],
            risk=replace(config.risk, sizing=sizing),
            engine_overrides=leg_overrides,
            portfolio=None,
        )
        if fine_map is None:
            result = adapter_cls().run(
                sliced_data[symbol],
                sliced_signals[symbol],
                leg_config,
                aux_data=sliced_aux[symbol],
            )
        else:
            # Same translation as a single-instrument two-grid run: this leg's decisions
            # stay on its signal bars; fills and the risk path move to its execution bars.
            plan = build_execution_plan(
                sliced_data[symbol],
                fine_map[symbol],
                sliced_signals[symbol],
                sliced_aux[symbol],
                execution_timing=config.execution_timing,
                warmup_bars=config.warmup_bars,
                exits=config.risk.exit,
                coarse_full_index=coarse_full.get(symbol),
            )
            validate_in_session(plan.data, resolve_calendar(instruments[symbol]))
            leg_config = replace(
                leg_config,
                execution_timing=plan.execution_timing,
                warmup_bars=plan.warmup_bars,
            )
            result = adapter_cls().run(
                plan.data, plan.signals, leg_config, aux_data=plan.aux_data
            )
            assert exec_used is not None
            exec_used[symbol] = plan.data
        legs.append((symbol, result.ledger))

    if not legs:
        raise ConfigError(
            "every portfolio instrument has a zero allocation; nothing to run"
        )

    merged = _merge_portfolio_ledgers(legs)

    # The combined equity/benchmark must live on the grid the fills live on. For a
    # two-grid run that is the execution grid; warm-up is translated from signal-bar
    # counts to union execution-grid points so the same wall-clock start is excluded.
    if exec_used is None:
        curve_data = sliced_data
        curve_config = config
    else:
        curve_data = exec_used
        run_coarse = {s: sliced_data[s] for s in exec_used}
        curve_config = replace(
            config,
            warmup_bars=_union_warmup_bars(
                run_coarse, exec_used, config.warmup_bars
            ),
        )

    unallocated = shared_balance * max(0.0, 1.0 - float(sum(weights.values())))
    if unallocated > 0.0:
        # A FixedWeight split need not allocate the whole pool; the remainder is held as
        # base-currency cash so the combined equity starts at the full shared balance.
        first_timestamps = [
            int(md.timestamps.as_unit("ns").to_numpy(dtype=np.int64)[0])
            for md in curve_data.values()
            if md.n_bars > 0
        ]
        if first_timestamps:
            merged.append(
                LedgerEvent(
                    EventType.CASH_MOVEMENT,
                    min(first_timestamps),
                    _PORTFOLIO_CASH_ID,
                    amount=unallocated,
                    currency=base_currency,
                )
            )

    benchmark = _portfolio_benchmark(curve_config, portfolio, curve_data)
    result = BacktestResult.from_ledger(
        merged,
        curve_config,
        market_data=curve_data,
        instruments=instruments,
        fx_rates=_portfolio_fx_rates(config, curve_data, instruments),
        benchmark=benchmark,
    )
    if exec_used is not None:
        # The legs ran with the translated timing/warm-up for the adapter; the result must
        # report the caller's config, not those internal translations.
        result = replace(result, config=config)
    return result, sliced_data, exec_used


def _optional_dependency_installed(module: str) -> bool:
    """Whether the optional engine package ``module`` is installed.

    The vectorbt/backtrader adapter modules import their engine lazily (guarding the
    import so ``ube`` stays importable without extras), so a successful adapter import
    does **not** prove the engine is present. Registration must check the dependency
    itself — otherwise ``"auto"`` would resolve to an engine whose package is missing and
    fail at run time instead of falling through to an installed engine.
    """
    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):
        return False


def ensure_builtin_engines_registered() -> None:
    """Register the built-in engine adapters whose dependency is importable (§4.1).

    Nautilus, vectorbt and backtrader are implemented and depend on their respective
    *optional* packages (``nautilus-trader``, ``vectorbt`` and ``backtrader``).
    Registration is guarded so ``import ube`` never hard-requires any of them; an adapter
    whose optional dependency is missing is simply not registered (its ``run`` would raise
    ``EngineError`` if somehow invoked). Idempotent — re-registering the same class is a
    no-op — so calling this repeatedly is safe.
    """
    for name, module_name, dependency, class_name in (
        (
            "nautilus",
            "ube.adapters.nautilus_adapter.adapter",
            "nautilus_trader",
            "NautilusAdapter",
        ),
        (
            "vectorbt",
            "ube.adapters.vectorbt_adapter.adapter",
            "vectorbt",
            "VectorbtAdapter",
        ),
        (
            "backtrader",
            "ube.adapters.backtrader_adapter.adapter",
            "backtrader",
            "BacktraderAdapter",
        ),
    ):
        if not _optional_dependency_installed(dependency):
            continue
        try:
            module = importlib.import_module(module_name)
        except ImportError:
            continue
        register_engine(name, getattr(module, class_name))


def _standardize_data(data: object) -> MarketData:
    """Coerce ``data`` to a canonical :class:`MarketData` (§5.1)."""
    if isinstance(data, MarketData):
        return data
    return MarketData.standardize(data)


def _standardize_signals(signals: object) -> Signals:
    """Coerce ``signals`` to canonical :class:`Signals` (§6.1), or fail with guidance."""
    if isinstance(signals, Signals):
        return signals
    if isinstance(signals, pd.DataFrame):
        return Signals.from_dataframe(signals)
    raise InvalidSignalError(
        "run expects canonical Signals or a 4-column signal DataFrame; got "
        f"{type(signals).__name__} — build one with ube.signals.from_target(...), "
        "ube.signals.from_callable(...), or ube.signals.Signals.from_dataframe(...)"
    )


def _default_settlement_currency(config: BacktestConfig) -> BacktestConfig:
    """Return a config whose instrument has a settlement currency when omitted.

    The minimal ``ube.Instrument(symbol, asset_class=...)`` usage declares no settlement
    currency; the downstream ledger normalization (core) requires one. The fallback is
    the asset-class default from :func:`~ube.core.instrument.resolve_settlement_currency`
    (§4.7) — the single definition shared by the result builder and the adapters.
    """
    instrument = config.instrument
    if instrument.settlement_currency is not None:
        return config
    settled = resolve_settlement_currency(instrument)
    return replace(
        config,
        instrument=replace(instrument, settlement_currency=settled),
    )


def run(
    data: object,
    signals: object,
    config: BacktestConfig,
    *,
    aux_data: Mapping[str, Any] | None = None,
    execution_data: object | None = None,
    log_path: str | Path | None = None,
) -> BacktestResult:
    """Run one backtest end-to-end and return the canonical result (§4.8, §7.1).

    Orchestrates the Phase-1 pipeline in order:

    1. Validate ``config`` and default any omitted settlement currency.
    2. Apply ``config.date_range`` (§7.2): restrict the bars (and aligned signals and
       ``aux_data``) to the declared ``(start, end)`` window before the engine sees them
       — a window that excludes every bar raises ``DataShapeError``. The full dataset is
       never silently run when a ``date_range`` is set.
    3. For a single-instrument run, standardize ``data``/``signals`` to the canonical
       containers; a portfolio (dict-keyed) run is delegated per instrument to the
       adapter from one shared capital pool.
    4. Lazily register the installed built-in engine, then resolve ``config.engine``
       (``"auto"`` → first installed) to the adapter class.
    5. Run the adapter(s), producing a :class:`~ube.core.result.BacktestResult`.
    6. Compute and attach the :class:`~ube.core.benchmark.BenchmarkCurve` (§10) — the
       instrument's buy-and-hold for a single run, the equal-weight (or declared)
       portfolio curve for a portfolio — and record the run to the experiment log
       (§4.8) — unconditional — with the :func:`~ube.core.result.result_hash`
       fingerprint.

    Args:
        data: The single-instrument OHLCV bars (any :meth:`MarketData.standardize`
            shape, or an already-standardized :class:`~ube.core.data.MarketData`); a
            ``{instrument_id: MarketData}`` mapping for a portfolio run.
        signals: A :class:`~ube.core.signals.Signals` or 4-column signal
            :class:`pandas.DataFrame`; build richer encodings with
            :func:`~ube.core.signals.from_target` /
            :func:`~ube.core.signals.from_callable` first.
        config: The full :class:`~ube.core.config.BacktestConfig`.
        aux_data: Named derived series (§5.2) passed to the engine adapter; a value may
            be a precomputed array or a signal-timeframe :class:`MarketData` the adapter
            turns into ATR internally.
        execution_data: Optional finer bars (any :meth:`MarketData.standardize` shape) on
            which fills and the risk path are simulated, while decisions and indicators
            stay on the signal-grid ``data``. Its bars must share the signal bar
            boundaries. ``None`` (default) keeps the single-grid behaviour exactly. A
            signal-bar ``TimeExit(bars=...)`` is rejected on a two-grid run; use the
            wall-clock ``TimeExit(duration=...)`` form instead.
        log_path: Optional experiment-log path override (§4.8); ``None`` uses the normal
            precedence (explicit → ``BACKTEST_LOG_PATH`` → default).

    Returns:
        The frozen :class:`~ube.core.result.BacktestResult` with the benchmark attached
        (single-instrument and portfolio runs alike).

    Raises:
        ConfigError: ``config`` is not a :class:`~ube.core.config.BacktestConfig`, or
            ``config.engine`` names no installed adapter.
        DataShapeError: ``data`` cannot be standardized to a :class:`MarketData`.
        InvalidSignalError: ``signals`` cannot be standardized to :class:`Signals`.
        EngineError: The underlying engine failed (wrapped, original preserved).
    """
    if not isinstance(config, BacktestConfig):
        raise ConfigError(f"run expects a BacktestConfig; got {type(config).__name__}")

    # Run-mode cross-field validation (§4.7): reject portfolios without a declared
    # base_currency (and paper-trading without an on_opposite_signal policy) up-front,
    # before any computation — these have no safe default and guessing wrong yields
    # confidently-wrong results.
    config.validate(portfolio=isinstance(data, Mapping))

    if execution_data is not None and isinstance(data, Mapping):
        # A portfolio two-grid run keys the execution data like the signal data and needs
        # the shared-capital path (config.portfolio); the legacy mapping-forward path hands
        # data straight to the adapter, which has no two-grid translation.
        if not isinstance(execution_data, Mapping):
            raise ConfigError(
                "for a portfolio run, execution_data must be a "
                "{instrument_id: MarketData} mapping keyed like data"
            )
        if config.portfolio is None:
            raise ConfigError(
                "portfolio execution_data requires a PortfolioConfig (config.portfolio); "
                "the legacy mapping path does not support two-grid execution"
            )

    config = _default_settlement_currency(config)
    if isinstance(data, Mapping) and config.portfolio is not None:
        config = _resolve_portfolio_config(config)
    if config.portfolio is not None and not isinstance(data, Mapping):
        raise ConfigError(
            "config.portfolio requires data as {instrument_id: MarketData}; got "
            f"{type(data).__name__} — declare one key per portfolio instrument"
        )

    # The experiment log is unconditional (§4.8) and must record BOTH branches.
    data_reference: DataReference | PortfolioDataReference
    if isinstance(data, Mapping):
        ensure_builtin_engines_registered()
        engine_name = resolve_engine_name(config.engine)
        adapter_cls = get_engine(engine_name)
        if config.portfolio is not None:
            # Shared-capital portfolio path: every leg is delegated to the adapter, but
            # sized from one pre-split pool, and the ledgers fold into one combined result.
            # The helper applies date_range + calendar validation per leg and returns the
            # signal-grid bars and (for a two-grid run) the execution-grid bars it ran on.
            # The up-front guard already rejected a non-mapping execution_data here, so
            # this narrowing is exactly the validated set.
            portfolio_execution = (
                execution_data if isinstance(execution_data, Mapping) else None
            )
            result, reference_data, exec_reference = _run_portfolio_backtest(
                data,
                signals,
                config,
                aux_data=aux_data,
                execution_data=portfolio_execution,
                adapter_cls=adapter_cls,
            )
            if exec_reference is None:
                data_reference = PortfolioDataReference.from_market_data_mapping(
                    reference_data, config.portfolio.instrument_map
                )
            else:
                data_reference = PortfolioDataReference.from_two_grid_mapping(
                    reference_data,
                    exec_reference,
                    config.portfolio.instrument_map,
                )
        else:
            # Legacy mapping path: forwarded as-is to a portfolio-capable adapter. The
            # single-instrument adapter contract types ``data``/``signals`` as
            # MarketData/Signals, so the adapter validates the mapping at runtime (§7.1).
            # §7.2: restrict each instrument's bars to the date_range window first; a
            # window that excludes every bar raises DataShapeError.
            if config.date_range is not None:
                start, end = config.date_range
                data = {k: _slice_market_data(v, start, end)[0] for k, v in data.items()}
            # Calendar validation (§4.4): each leg is checked against its *own* declared
            # calendar — keys that are Instruments (or bare calendar names) resolve to
            # their calendar; any other label carries no calendar and is skipped.
            for key, md in data.items():
                try:
                    calendar = resolve_calendar(key)
                except InvalidInstrumentError:
                    continue
                if calendar.is_always_open:
                    continue
                validate_timestamps(md.timestamps, calendar)
            result = adapter_cls().run(data, signals, config, aux_data=aux_data)  # type: ignore[arg-type]
            # §4.8: a multi-instrument run is still a run — log it so the true attempt
            # count (PBO/DSR honesty, §11) is complete. Build the portfolio fingerprint.
            data_reference = PortfolioDataReference.from_market_data_mapping(data)
    else:
        md = _standardize_data(data)
        sig = _standardize_signals(signals)
        # The unsliced signal index, so a two-grid run can bound the final included signal
        # bar's execution span when date_range drops later bars.
        coarse_full_index = (
            md.timestamps
            if (execution_data is not None and config.date_range is not None)
            else None
        )

        # §7.2: restrict the bars to the declared date_range window before the adapter sees
        # them, so the backtest only covers the requested bounds. Aligned aux_data (e.g. a
        # named ATR series) is sliced by the same positions to keep lengths consistent.
        if config.date_range is not None:
            start, end = config.date_range
            md, mask = _slice_market_data(md, start, end)
            sig = _slice_signals(sig, mask)
            if aux_data:
                aux_data = _slice_aux_data(aux_data, mask, start, end)

        # Calendar validation (§4.4): a bar whose timestamp falls where the declared trading
        # calendar says the market is closed is a §15 data error, never silently accepted.
        # Crypto's "24/7" calendar is a no-op. This is the single integration point so the
        # check runs for every single-instrument run, regardless of adapter.
        validate_in_session(md, resolve_calendar(config.instrument))

        ensure_builtin_engines_registered()
        engine_name = resolve_engine_name(config.engine)
        adapter_cls = get_engine(engine_name)

        if execution_data is None:
            result = adapter_cls().run(md, sig, config, aux_data=aux_data)
            benchmark_md = _warmup_slice_market_data(md, config.warmup_bars)
            data_reference = DataReference.from_market_data(md, config.instrument)
        else:
            # Two-grid run: decisions stay on ``md``; fills and the risk path move to the
            # execution bars. The plan expands the signals onto that grid and rewrites the
            # timing/warm-up the adapter needs; the adapter itself is grid-agnostic.
            plan = build_execution_plan(
                md,
                _standardize_data(execution_data),
                sig,
                aux_data,
                execution_timing=config.execution_timing,
                warmup_bars=config.warmup_bars,
                exits=config.risk.exit,
                coarse_full_index=coarse_full_index,
            )
            # §4.4: the execution bars must also fall where the calendar says the market is
            # open — they are the bars the fills actually happen on.
            validate_in_session(plan.data, resolve_calendar(config.instrument))
            adapter_config = replace(
                config,
                execution_timing=plan.execution_timing,
                warmup_bars=plan.warmup_bars,
            )
            result = adapter_cls().run(
                plan.data, plan.signals, adapter_config, aux_data=plan.aux_data
            )
            # The adapter ran with the internally rewritten timing/warm-up; the result must
            # report the caller's config, not those translations.
            result = replace(result, config=config)
            benchmark_md = _warmup_slice_market_data(plan.data, plan.warmup_bars)
            data_reference = _two_grid_reference(md, plan.data, config.instrument)

        # §10: the benchmark comparison (excess return, information ratio) assumes the
        # benchmark and strategy curves line up positionally, bar for bar. The adapter
        # already warm-up-slices the strategy outputs, so build the benchmark from the same
        # warmup-excluded bars — not the raw (or merely date_range-sliced) input.
        benchmark = build_benchmark(config.benchmark, benchmark_md)
        # Attach the benchmark to the result. Benchmark and strategy curves are
        # positionally aligned (both warm-up / date-range sliced), so the strategy
        # statistics can compare them (§10); ``ube`` computes no metrics of its own.
        # The adapter-built result already carries the return/trade/exposure tiers, so the
        # benchmark tier is computed now and merged — no ledger work is repeated.
        stats_view = result.stats
        if stats_view is not None:
            stats_view = stats_view.with_benchmark(
                benchmark,
                returns=result.equity_curve.returns,
                index=result.equity_curve.index,
            )
        result = replace(result, benchmark=benchmark, stats=stats_view)

    # §4.8: unconditional, every run — single-instrument or portfolio. This is reached on
    # both branches above (the early `return` was removed) so no run category is silently
    # exempt from logging.
    with ExperimentLog(path=log_path) as log:
        log.record(
            run_id=result.run_id,
            config=config,
            engine=engine_name,
            data_reference=data_reference,
            result_hash=result_hash(result),
        )
    return result
