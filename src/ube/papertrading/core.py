"""Engine-agnostic paper-trading front-end (§9.1, §9.3, §9.6, §9.7).

This module owns everything that is *not* engine-specific:

* :func:`init` / :func:`step` / :func:`run_auto` — the two modes from §9.1
  ("I'll call you" and "call me").
* Idempotency (§9.6) — the ``last_processed_ns`` cursor; a stale or duplicate bar is a
  :class:`~ube.core.errors.DuplicateBarError`.
* The position-change policy (§9.3) — ``on_opposite_signal`` (``reverse`` / ``exit_only``
  / ``ignore``) is carried on :class:`~ube.papertrading.config.PaperConfig` and passed to
  the backend, which is the only place that emits orders.
* The backend registry — mirrors :mod:`ube.adapters.base`; ``"nautilus"`` is registered
  lazily (only when ``nautilus-trader`` is importable) so ``core`` never hard-depends on
  it.

The ledger (the single source of truth, §4.6) and the open-position cursor live on
:class:`~ube.papertrading.state.PaperState`. :func:`step` appends the backend's returned
``LedgerEvent``s to the state, advances the cursor, and recomputes the open position from
the ledger (deriving, never duplicating, the accounting).
"""

from __future__ import annotations

import dataclasses
import importlib
import logging
import time
import warnings
from collections.abc import Callable, Mapping
from datetime import timedelta
from typing import Any

import numpy as np
import pandas as pd
import yaml  # type: ignore[import-untyped]

from ube.core.calendar import TradingCalendar, validate_timestamps
from ube.core.data import MarketData
from ube.core.errors import (
    CalendarMismatchError,
    ConfigError,
    DataShapeError,
    DuplicateBarError,
    EngineError,
    InvalidSignalError,
    StateCorruptionError,
)
from ube.core.execution_grid import build_execution_plan
from ube.core.fx import (
    declared_fx_rates,
    resolve_fx_rate,
    stablecoin_peg_rate,
    warn_stablecoin_peg,
)
from ube.core.instrument import Instrument, allows_short, resolve_settlement_currency
from ube.core.ledger import EventLedger, EventType, LedgerEvent, Trade, trades
from ube.core.portfolio import (
    DEFAULT_PORTFOLIO_BALANCE,
    PortfolioConfig,
    allocation_weights,
)
from ube.core.signals import Signals, from_target, validate_long_only

from .config import PaperConfig
from .state import (
    OpenPosition,
    PaperState,
    PortfolioPaperState,
    save_equity,
    save_trades,
    step_position_after_fill,
)

#: A fresh session whose engine window ends within this wall-clock skew is a *live* launch
#: (the last bar is the just-closed bar, seconds old), so bars before it are indicator
#: warmup — suppress their entries automatically. Historical windows (backtests, reusable
#: replays, the cross-engine parity harness) end days/week(s) earlier and stay untouched.
_LIVE_ANCHOR_TOLERANCE_NS = 10 * 60 * 1_000_000_000


def _auto_live_anchor_ns(data: MarketData) -> int | None:
    """Auto-derive the fresh-session live anchor from wall-clock ``now`` (§9.6).

    A live launch feeds the engine a warmup backfill whose final bar is the freshly closed
    bar (seconds old). If that final bar sits within ``_LIVE_ANCHOR_TOLERANCE_NS`` of the
    system clock, the session is unambiguously live: every earlier bar was fetched only to
    converge indicators (ATR), so their entry signals are suppressed until the anchor — the
    engine starts trading *after* it, with nothing threaded through the worker call sites.
    A historical window ends far from ``now`` and keeps the exact full-window replay the
    recomputability contract (and the parity harness) depends on. ``None`` when the window
    is empty or not near ``now``.
    """
    if data.n_bars == 0:
        return None
    ts = data.timestamps.as_unit("ns").asi8  # type: ignore[attr-defined, unused-ignore]
    last_ns = int(ts[data.n_bars - 1])
    if time.time_ns() - last_ns <= _LIVE_ANCHOR_TOLERANCE_NS:
        return last_ns
    return None

__all__ = [
    "PaperEngine",
    "RecordingBackend",
    "events_after_cursor",
    "get_paper_engine",
    "get_state_class",
    "init",
    "register_paper_engine",
    "register_state_class",
    "run",
    "run_auto",
    "step",
]


def events_after_cursor(
    events: list[LedgerEvent], ledger: EventLedger, cursor: int | None
) -> list[LedgerEvent]:
    """Keep a window replay's new events, preserving a seam decision stamp.

    Window-replay backends re-read committed bars to reconstruct history and keep only
    events strictly after the persisted cursor. A decision evaluated on the previous
    window's final bar executes on the next window's first bar, so its
    ``signal_evaluated`` stamp is dated exactly at the cursor (the decision bar) and a
    strict filter would drop it from the ledger forever. Keep such a stamp when the
    persisted ledger does not already hold the same action on that bar; every other event
    at the cursor is already committed and must not be re-booked.
    """
    if cursor is None:
        return list(events)
    limit = int(cursor)
    committed = {
        (int(event.timestamp), event.action)
        for event in ledger.events
        if event.event_type is EventType.SIGNAL_EVALUATED
    }
    kept: list[LedgerEvent] = []
    for event in events:
        ts = int(event.timestamp)
        if ts > limit or (
            ts == limit
            and event.event_type is EventType.SIGNAL_EVALUATED
            and (ts, event.action) not in committed
        ):
            kept.append(event)
    return kept


def _translate_two_grid(
    data: MarketData,
    signals: Signals,
    config: PaperConfig,
    aux_data: Mapping[str, Any] | None,
    execution_data: object,
) -> tuple[MarketData, Signals, PaperConfig, Mapping[str, Any] | None]:
    """Translate one two-grid paper slice onto its execution grid (§6.1, §9).

    Paper trading reuses :func:`~ube.core.execution_grid.build_execution_plan` exactly as a
    backtest does: the decisions stay on the signal bars (``data`` / ``signals``), while
    fills and the whole risk path move to the finer ``execution_data`` bars. The translated
    fine-grid bars/signals are then driven through the *unchanged* paper backends, so every
    engine (vectorbt, backtrader, nautilus) fills and resolves exits on the fine grid with
    no backend-specific two-grid code — the same single translation the backtest path uses.

    The translated ``execution_timing``/``warmup_bars`` and the fine-projected ``aux_data``
    are carried on the returned config/aux so the backend sees a self-consistent fine-grid
    problem (``execution_data`` is what the driver actually ran on).
    """
    if config.is_portfolio:
        raise ConfigError(
            "execution_data is not supported on a portfolio paper session; run each "
            "instrument as its own single-instrument two-grid session"
        )
    fine = (
        execution_data
        if isinstance(execution_data, MarketData)
        else MarketData.standardize(execution_data)
    )
    plan = build_execution_plan(
        data,
        fine,
        signals,
        aux_data,
        execution_timing=config.base.execution_timing,
        warmup_bars=config.base.warmup_bars,
        exits=config.base.risk.exit,
    )
    translated_base = dataclasses.replace(
        config.base,
        execution_timing=plan.execution_timing,
        warmup_bars=plan.warmup_bars,
    )
    translated_config = dataclasses.replace(config, base=translated_base)
    return plan.data, plan.signals, translated_config, plan.aux_data


# Scale-relative tolerance for "the position is flat" (mirrors ``ube.core.ledger``'s
# per-fill fold tolerance, which is relative for the same reason). Engine adapters can
# settle a position with a quantity one float-ulp off the position they opened — e.g. a
# 75382.2076-unit forex short covered at 75382.2076 leaves a 1.46e-11 residue, ~1e4x an
# absolute 1e-12 floor. Folding that residue as a live position makes the next warm window
# treat a *closed* trade as carried: the vectorbt backend force-reopens it at the old entry
# bar, that entry's fill is then cut by the ``ts <= cursor`` filter, and the trade's
# already-committed exit survives as an orphan fill. The orphan credits phantom cash,
# inflating the next checkpoint and every subsequent size, so one ulp of float noise
# cascades into an oversized position that can never settle flat. Quantities are in
# instrument units (~1e5 for FX), so flatness must be judged relative to the size being
# settled.
_FLAT_REL_TOL = 1e-9


def _flat_tol(*scales: float) -> float:
    """Scale-relative "is flat" tolerance: ``~1e-9`` of the largest quantity involved."""
    return max(max(abs(float(s)) for s in scales), 1.0) * _FLAT_REL_TOL


# ---------------------------------------------------------------------------
# Calendar gate (skip vs strict — §4.4).
# ---------------------------------------------------------------------------


def in_session_pair(
    market_data: MarketData,
    signals: Signals,
    calendar: TradingCalendar,
) -> tuple[MarketData, Signals] | None:
    """Return the in-session subset of ``(data, signals)``, or ``None`` if none remain.

    The paper engines call this on the incoming ``step`` slice so that off-session bars
    (weekends for ``24/5``/exchange calendars) never produce orders. An always-open
    calendar (``"24/7"``) returns the pair unchanged. When the slice is entirely
    off-session, ``None`` is returned so the caller can short-circuit (no bars → no
    events). Bars are dropped, never re-timed: the ledger timestamps that survive are
    the original session timestamps, so paper results stay comparable to the backtest
    (§9.4). Callers gate this on ``config.calendar_validate`` and translate strict mode
    (raise :class:`~ube.core.errors.CalendarMismatchError` instead) via
    :func:`~ube.core.calendar.validate_timestamps`.
    """
    if calendar.is_always_open:
        return market_data, signals
    mask = calendar.session_mask(market_data.timestamps)
    if bool(mask.all()):
        return market_data, signals
    keep = np.flatnonzero(mask)
    if keep.size == 0:
        return None
    index = market_data.timestamps[keep]
    return (
        MarketData(
            open=market_data.open[keep],
            high=market_data.high[keep],
            low=market_data.low[keep],
            close=market_data.close[keep],
            volume=market_data.volume[keep],
            index=index,
        ),
        Signals(
            long_entry=signals.long_entry[keep],
            long_exit=signals.long_exit[keep],
            short_entry=signals.short_entry[keep],
            short_exit=signals.short_exit[keep],
        ),
    )


def apply_calendar_policy(
    market_data: MarketData,
    signals: Signals,
    config: PaperConfig,
    *,
    engine_label: str,
) -> tuple[MarketData, Signals] | None:
    """Apply the paper session's calendar policy to a ``step`` slice (§4.4).

    ``calendar_validate=False`` and always-open calendars are no-ops. Otherwise, with
    ``calendar_strict=True`` an off-session bar raises
    :class:`~ube.core.errors.CalendarMismatchError` (backtest parity); by default the
    off-session bars are dropped (and warned) so one bad timestamp never kills a
    long-running session, and ``None`` signals that no in-session bars remain.
    """
    if not config.calendar_validate:
        return market_data, signals
    calendar = config.instrument_calendar
    if calendar.is_always_open:
        return market_data, signals
    if config.calendar_strict:
        validate_timestamps(market_data.timestamps, calendar)
        return market_data, signals
    filtered = in_session_pair(market_data, signals, calendar)
    if filtered is None:
        last_ts = pd.Timestamp(market_data.timestamps[-1])
        nxt = calendar.next_open_after(last_ts)
        when = (
            f" next open {nxt.isoformat(sep=' ')}"
            if nxt is not None
            else " (no future session found)"
        )
        warnings.warn(
            f"{engine_label}: market closed for "
            f"{getattr(config.base.instrument, 'symbol', calendar.name)!r} — all "
            f"{market_data.n_bars} incoming bar(s) fall outside the declared trading "
            f"calendar {calendar.name!r};{when}; skipping this slice",
            stacklevel=3,
        )
        return None
    kept_data, kept_signals = filtered
    if kept_data.n_bars < market_data.n_bars:
        warnings.warn(
            f"{engine_label}: dropped {market_data.n_bars - kept_data.n_bars} bar(s) "
            f"outside the declared trading calendar {calendar.name!r} (§4.4 skip mode)",
            stacklevel=3,
        )
    return kept_data, kept_signals


# ---------------------------------------------------------------------------
# Backend registry (mirrors ube.adapters.base).
# ---------------------------------------------------------------------------


class PaperEngine:
    """Base class for a paper-trading execution backend.

    A backend is *pure translation*: it consumes the canonical
    :class:`~ube.core.data.MarketData` + :class:`~ube.core.signals.Signals` + the
    :class:`~ube.papertrading.state.PaperState` (to read the open position / pending
    levels for resume) and returns the new :class:`~ube.core.ledger.LedgerEvent`\\s the
    run produced. It must not mutate canonical inputs; it may append to ``state.ledger``
    or update ``state.open_position`` / ``state.pending_levels`` directly, but the
    canonical bookkeeping (cursor, derived open position) is done by :func:`step`.
    """

    def execute(
        self,
        *,
        state: PaperState,
        data: MarketData,
        signals: Signals,
        config: PaperConfig,
        start_from_ns: int | None = None,
    ) -> list[LedgerEvent]:
        """Execute one slice of bars and return the new ledger events.

        ``start_from_ns`` is the first tradable bar (int64-ns) for a freshly-started
        session: a live launch must not trade the bars fetched for indicator warmup (the
        "past trades in the ledger" defect). Backends ignore it once ``last_processed_ns``
        is set; ``None`` keeps the legacy full-window replay semantics (library tests and
        the cross-engine parity/recomputability harness).
        """
        raise NotImplementedError

    # Whether the backend re-reads context bars at-or-before the idempotency cursor on
    # every call (window replay, §9.6). ``True`` for recompute-from-window engines
    # (vectorbt, backtrader) — the runner fetches "from trade open to the latest bar" and
    # the engine re-slices to its own ``window_start_ns``; ``False`` for incremental
    # engines (nautilus), whose runner trims each fetch to bars after the cursor.
    WINDOW_REPLAY: bool = False


_REGISTRY: dict[str, type[PaperEngine]] = {}


def _normalize(name: str) -> str:
    if not isinstance(name, str) or not name.strip():
        raise ConfigError(f"paper engine name must be a non-empty string; got {name!r}")
    return name.strip().lower()


def register_paper_engine(name: str, engine: type[PaperEngine]) -> None:
    """Register a backend class under ``name`` (§4.1, mirrored from adapters.base)."""
    key = _normalize(name)
    if not isinstance(engine, type) or not issubclass(engine, PaperEngine):
        raise ConfigError(
            f"register_paper_engine({name!r}, ...) expects a PaperEngine subclass; "
            f"got {engine!r}"
        )
    if engine is PaperEngine or bool(getattr(engine, "__abstractmethods__", False)):
        raise ConfigError(f"registered paper engine {name!r} must be a concrete class")
    current = _REGISTRY.get(key)
    if current is not None and current is not engine:
        raise ConfigError(
            f"paper engine {name!r} is already registered to {current.__name__}; "
            f"refusing to overwrite with {engine.__name__}"
        )
    _REGISTRY[key] = engine


def get_paper_engine(name: str = "nautilus") -> type[PaperEngine]:
    """Resolve the backend class for ``name``; lazily import a backend on first use."""
    key = _normalize(name)
    if key not in _REGISTRY:
        if key == "nautilus":
            try:
                importlib.import_module("ube.papertrading.nautilus")  # self-registers
            except ImportError as exc:
                raise EngineError(
                    "the nautilus paper backend requires nautilus-trader to be "
                    f"installed: {exc}"
                ) from exc
        elif key == "vectorbt":
            try:
                importlib.import_module("ube.papertrading.vbt")  # self-registers
            except ImportError as exc:
                raise EngineError(
                    "the vectorbt paper backend requires vectorbt to be "
                    f"installed: {exc}"
                ) from exc
        elif key == "backtrader":
            try:
                importlib.import_module("ube.papertrading.backtrader")  # self-registers
            except ImportError as exc:
                raise EngineError(
                    "the backtrader paper backend requires ube[paper-trading] [backtrader] "
                    f"to be installed: {exc}"
                ) from exc
        else:
            # Lazy plugin discovery: only an unknown name pays for the entry-point scan,
            # and a broken plugin never prevents the built-in backends from resolving.
            from ube.papertrading.discovery import register_entry_point_paper_engines

            failures = register_entry_point_paper_engines()
            if key not in _REGISTRY:
                detail = (
                    f"; plugin load failed for {key!r}: {failures[key]}"
                    if key in failures
                    else ""
                )
                raise ConfigError(
                    f"unknown paper engine {name!r}; "
                    f"registered: {sorted(_REGISTRY) or 'none'}{detail}"
                )
    return _REGISTRY[key]


# ---------------------------------------------------------------------------
# State-class registry (engine-specific PaperState subclasses).
# ---------------------------------------------------------------------------


_STATE_REGISTRY: dict[str, type[PaperState]] = {"nautilus": PaperState}


def register_state_class(name: str, state_cls: type[PaperState]) -> None:
    """Register the :class:`PaperState` subclass used by paper engine ``name``."""
    key = _normalize(name)
    if not isinstance(state_cls, type) or not issubclass(state_cls, PaperState):
        raise ConfigError(
            f"register_state_class({name!r}, ...) expects a PaperState subclass; "
            f"got {state_cls!r}"
        )
    current = _STATE_REGISTRY.get(key)
    if current is not None and current is not state_cls:
        raise ConfigError(
            f"paper engine {name!r} state class is already registered to "
            f"{current.__name__}; refusing to overwrite with {state_cls.__name__}"
        )
    _STATE_REGISTRY[key] = state_cls


def get_state_class(name: str | None = "nautilus") -> type[PaperState]:
    """Resolve the state class for paper engine ``name`` (lazy-loading the backend).

    ``None``/``""``/unknown engines resolve to the base :class:`PaperState` — the plan's
    backward-compatibility rule for configs that predate the engine tag. ``"vectorbt"``
    and ``"backtrader"`` lazily import their respective backends (which self-register) so
    ``core`` never hard-requires either optional package.
    """
    if name is None or (isinstance(name, str) and not name.strip()):
        return PaperState
    key = _normalize(name)
    if key not in _STATE_REGISTRY:
        if key == "vectorbt":
            try:
                # The module self-registers via `register_state_class`.
                importlib.import_module("ube.papertrading.vbt")
            except ImportError as exc:
                raise EngineError(
                    "the vectorbt paper backend requires vectorbt to be "
                    f"installed: {exc}"
                ) from exc
        elif key == "backtrader":
            try:
                # The module self-registers via `register_state_class`.
                importlib.import_module("ube.papertrading.backtrader")
            except ImportError as exc:
                raise EngineError(
                    "the backtrader paper backend requires ube[paper-trading] [backtrader] "
                    f"to be installed: {exc}"
                ) from exc
        else:
            # A plugin backend may register its state class at import time. Keep the
            # documented fallback: after discovery, a genuinely unknown name still
            # resolves to the base ``PaperState``.
            from ube.papertrading.discovery import register_entry_point_paper_engines

            register_entry_point_paper_engines()
    # After lazy import/discovery, the backend's ``register_state_class`` has already
    # added the subclass to ``_STATE_REGISTRY``; fall through to fetch it.
    return _STATE_REGISTRY.get(key, PaperState)


# ---------------------------------------------------------------------------
# Open-position derivation (from the ledger — never a duplicate source).
# ---------------------------------------------------------------------------


def _open_position_from_ledger(
    ledger: EventLedger, instrument_id: str
) -> OpenPosition | None:
    """Fold fills to the current open position (side/qty/entry/entry_ns/trade_id)."""
    position = 0.0
    entry_px = 0.0
    entry_ns = 0
    trade_id = ""
    for e in ledger.events:
        if e.event_type is not EventType.FILL or e.instrument_id != instrument_id:
            continue
        if e.side is None or e.quantity is None or e.price is None:
            continue
        position, entry_px, entry_ns, trade_id, _ = step_position_after_fill(
            position, entry_px, entry_ns, trade_id, e
        )
    if abs(position) <= _flat_tol(position, 0.0):
        return None
    return OpenPosition(
        side=1 if position > 0 else -1,
        quantity=abs(position),
        entry_price=entry_px,
        entry_ns=entry_ns,
        trade_id=trade_id,
    )


def _validate_position_changes(
    new_events: list[LedgerEvent],
    instrument_id: str,
    prior_position: float,
) -> None:
    """Reject a backend event batch whose ``position_after`` contradicts the fills.

    Folds the instrument's new fills chronologically and checks each timestamp's
    terminal ``position_change`` against the running fill position (scale-relative
    tolerance, matching :func:`_flat_tol`). A mismatch means the ledger would carry two
    contradictory position sources — the derived marks follow ``position_change`` while
    the open-position fold follows fills — which is how a phantom re-entry strands a
    carried position. Raise loudly instead of persisting an inconsistent ledger.
    """
    fill_delta: dict[int, float] = {}
    terminal_pc: dict[int, float] = {}
    scale = abs(float(prior_position))
    for event in new_events:
        if event.instrument_id != instrument_id:
            continue
        if event.event_type is EventType.FILL:
            if event.side is None or event.quantity is None or event.price is None:
                continue
            qty = float(event.quantity)
            scale = max(scale, abs(qty))
            ts = int(event.timestamp)
            fill_delta[ts] = fill_delta.get(ts, 0.0) + float(event.side) * qty
        elif event.event_type is EventType.POSITION_CHANGE:
            if event.position_after is None:
                continue
            terminal_pc[int(event.timestamp)] = float(event.position_after)
    running = float(prior_position)
    for ts in sorted(set(fill_delta) | set(terminal_pc)):
        running += fill_delta.get(ts, 0.0)
        declared = terminal_pc.get(ts)
        if declared is None:
            continue
        if abs(declared - running) > _flat_tol(declared, running, scale):
            raise StateCorruptionError(
                f"paper ledger inconsistent at ts={ts}: position_change declares "
                f"position_after={declared:.12g} but the fill fold implies "
                f"{running:.12g} for {instrument_id!r}; refusing to persist it"
            )


# ---------------------------------------------------------------------------
# Front-end.
# ---------------------------------------------------------------------------


def init(
    config: PaperConfig, *, run_id: str = "default", db_path: str | None = None
) -> PaperState:
    """Create a fresh :class:`PaperState` for a session (§9.1).

    Args:
        config: The paper-trading configuration.
        run_id: Identifier used for sqlite persistence (§9.5).
        db_path: Optional sqlite path for auto-save (when set, step() will
            auto-persist after each call).

    Returns:
        A fresh state with an empty ledger and no cursor.
    """
    instrument = config.base.instrument
    if not isinstance(instrument, Instrument):
        raise ConfigError("PaperConfig.base.instrument must be a canonical Instrument")
    # db_path may come from config.state_path if not explicitly passed
    if db_path is None:
        db_path = config.state_path
    if config.is_portfolio:
        return init_portfolio(config, run_id=run_id, db_path=db_path)
    state_cls = get_state_class(config.engine)
    return state_cls(
        instrument_id=instrument.symbol,
        ledger=EventLedger(),
        last_processed_ns=None,
        # Persist the resolved canonical config as YAML (plan blocker #10) so a resumed
        # run is self-contained — the caller need not re-supply ``base`` (though it may).
        config_ref=yaml.safe_dump(_yaml_safe_config(dataclasses.asdict(config.base))),
        run_id=run_id,
        db_path=db_path,
    )


def _yaml_safe_config(value: Any) -> Any:
    """Convert config leaves that ``yaml.safe_dump`` cannot represent.

    ``dataclasses.asdict`` leaves ``timedelta`` values (e.g. ``TimeExit.duration``) as
    objects, which PyYAML's safe dumper rejects. Durations are stored as ISO-8601 strings
    and parsed back by the paper CLI.
    """
    if isinstance(value, Mapping):
        return {k: _yaml_safe_config(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_yaml_safe_config(v) for v in value]
    if isinstance(value, timedelta):
        return pd.Timedelta(value).isoformat()
    return value


def _portfolio_shared_balance(config: PaperConfig) -> float:
    """The one shared pool's starting balance, denominated in the base currency."""
    value = config.starting_balance
    if value is None:
        value = config.overrides.get("starting_balance", DEFAULT_PORTFOLIO_BALANCE)
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ConfigError(
            f"portfolio starting_balance must be a number; got {value!r}"
        )
    balance = float(value)
    if not np.isfinite(balance) or balance <= 0.0:
        raise ConfigError(
            f"portfolio starting_balance must be finite and > 0; got {balance!r}"
        )
    return balance


def _portfolio_currency_rates(
    portfolio: PortfolioConfig, base_currency: str, overrides: Mapping[str, Any]
) -> dict[str, float]:
    """``symbol -> rate`` converting each leg's settlement currency into the base (§4.7).

    The ledger and the paper rollup both sum base-currency values, so a leg in another
    currency must be convertible at a declared rate (or the documented stablecoin peg).
    Anything else raises :class:`~ube.core.errors.FXRateUnavailableError`.
    """
    declared = declared_fx_rates(overrides)
    rates: dict[str, float] = {}
    warned: set[str] = set()
    for instrument in portfolio.instruments:
        settlement = instrument.settlement_currency
        if settlement is None:  # pragma: no cover — PortfolioConfig may omit it
            settlement = resolve_settlement_currency(instrument)
        rate = resolve_fx_rate(settlement, base_currency, declared)
        pair_keys = {settlement + base_currency, settlement.upper() + base_currency.upper()}
        if (
            stablecoin_peg_rate(settlement, base_currency) is not None
            and settlement.upper() != base_currency.upper()
            and not pair_keys & set(declared)
            and settlement.upper() not in warned
        ):
            warn_stablecoin_peg(settlement, base_currency, engine="paper")
            warned.add(settlement.upper())
        rates[instrument.symbol] = rate
    return rates


def _portfolio_unallocated(weights: Mapping[str, float], shared_balance: float) -> float:
    """The part of the shared pool a FixedWeight split leaves as base-currency cash."""
    return shared_balance * max(0.0, 1.0 - float(sum(weights.values())))


def init_portfolio(
    config: PaperConfig, *, run_id: str = "default", db_path: str | None = None
) -> PortfolioPaperState:
    """Create a fresh multi-asset paper session sharing one capital pool.

    Each instrument gets its own engine-specific :class:`PaperState` (so the proven
    per-engine resume logic is reused verbatim); the parent
    :class:`PortfolioPaperState` ties them together under one ``run_id``.
    """
    portfolio = config.portfolio_config
    if not isinstance(portfolio, PortfolioConfig):
        raise ConfigError("init_portfolio requires PaperConfig.portfolio")
    if db_path is None:
        db_path = config.state_path
    state_cls = get_state_class(config.engine)
    config_ref = yaml.safe_dump(_yaml_safe_config(dataclasses.asdict(config.base)))
    # Resolve every leg's settlement currency and validate it converts into the base;
    # an unconvertible pair fails here, not on the first equity snapshot.
    base_currency = config.base.base_currency or portfolio.base_currency
    _portfolio_currency_rates(portfolio, base_currency, config.overrides)
    shared_balance = _portfolio_shared_balance(config)
    weights = allocation_weights(portfolio.allocation, portfolio.instrument_ids)
    states: dict[str, PaperState] = {}
    for instrument in portfolio.instruments:
        resolved = (
            instrument
            if instrument.settlement_currency is not None
            else dataclasses.replace(
                instrument,
                settlement_currency=resolve_settlement_currency(instrument),
            )
        )
        states[resolved.symbol] = state_cls(
            instrument_id=resolved.symbol,
            ledger=EventLedger(),
            last_processed_ns=None,
            config_ref=config_ref,
            run_id=f"{run_id}::{resolved.symbol}",
            db_path=db_path,
        )
    return PortfolioPaperState(
        portfolio.instrument_ids,
        states,
        run_id=run_id,
        db_path=db_path,
        unallocated_cash=_portfolio_unallocated(weights, shared_balance),
    )


def _refresh_stats_snapshot(
    db_path: str,
    run_id: str,
    data: MarketData,
    config: PaperConfig,
    state: PaperState,
    closed: list[Trade],
) -> None:
    """Persist the §10 statistics snapshot for the current paper session.

    Refreshes only when the closed-trade count grows, or when a prior snapshot lacked the
    returns tier and the equity grid has since grown past it.
    """
    from ube.stats import load_stats, save_stats

    closed_trades = len(closed)
    latest_closed_trade_ns = (
        max(int(trade.exit_timestamp) for trade in closed) if closed else None
    )
    latest_stats = load_stats(db_path, run_id)
    if latest_stats.empty:
        seen_trades = 0
        seen_equity_points = 0
        stats_complete = True
    else:
        latest_meta = latest_stats.iloc[0]
        seen_trades = int(latest_meta["trade_count"])
        seen_equity_points = int(latest_meta["n_equity_points"])
        stats_complete = "returns" in str(latest_meta["tiers"]).split(",")
    from ube.papertrading.state import load_equity

    equity_history = load_equity(db_path, run_id)
    if latest_closed_trade_ns is None:
        equity_points_through_close = 0
    else:
        equity_points_through_close = int(
            (equity_history["timestamp"].astype("int64") <= latest_closed_trade_ns).sum()
        )
    retry_partial = not stats_complete and equity_points_through_close > seen_equity_points
    if not (closed_trades > seen_trades or (closed_trades == seen_trades and retry_partial)):
        return
    snapshot = state.stats(data, config, through_ns=latest_closed_trade_ns)
    save_stats(db_path, run_id, snapshot, trade_count=closed_trades)
    state.stats_trade_count = closed_trades


def step(
    data: MarketData,
    signals: Signals,
    state: PaperState,
    config: PaperConfig,
    aux_data: Mapping[str, Any] | None = None,
    start_from_ns: int | None = None,
    execution_data: object | None = None,
) -> tuple[PaperState, list[LedgerEvent]]:
    """Process one slice of bars through the paper engine (§9.1 "I'll call you").

    The slice must contain only *new* bars (idempotency, §9.6): every bar's timestamp
    must exceed ``state.last_processed_ns`` and the slice must be strictly increasing.

    Args:
        data: The new bars (single instrument), aligned with ``signals``.
        signals: The 4-column signals for the same bar grid.
        state: The current session state (mutated in place: ledger appended, cursor
            advanced, open position recomputed).
        config: The paper-trading configuration.
        aux_data: Optional derived-series map (§5.2) referenced by name from ATR exits
            (``ATRStop`` / ``ChandelierExit``) — e.g. ``{"atr_1m": <MarketData>}`` for
            ``ATRStop(atr="atr_1m")``. Stored on ``state.aux_data`` (and therefore
            persisted) so the backend can hand it to the adapter with the exact names the
            exit configs reference. A precomputed array may be used for a full-window
            (non-window-replay) engine; window-replay engines re-align ``MarketData``
            values to their own sliced window by timestamp.
        execution_data: Optional finer execution-grid bars (§6.1). When supplied, the
            slice is translated onto that grid with the same kernel a backtest uses: the
            decisions in ``signals`` stay on the ``data`` bars, while fills and every risk
            exit are simulated bar-by-bar on ``execution_data``. Must share ``data``'s bar
            boundaries and cover the same time span. Single-instrument only.
        start_from_ns: Optional int64-ns timestamp of the first *tradable* bar for a
            fresh session (the live anchor). The bars fetched before it are indicator
            warmup only — their entry signals are suppressed until the anchor, so a live
            launch never books "past" trades from the backfill. Ignored once a session
            has processed bars (``state.last_processed_ns`` is set). When ``None``, the
            anchor is auto-derived from wall-clock ``now`` (§9.6): only a window whose
            final bar is within a few minutes of the system clock is treated as a live
            launch, so it needs no threading through call sites — a historical window
            (backtests, the parity harness) keeps the exact full-window replay semantics.

    Returns:
        ``(state, new_events)`` — the (same) state and the events this slice produced.

    Raises:
        DuplicateBarError: A bar is stale/duplicate (idempotency violation, §9.6).
        InvalidSignalError: Signal/bar shape mismatch or a long-only asset asked to short.
        ConfigError: Malformed config.
    """
    if not isinstance(config, PaperConfig):
        raise ConfigError("step expects a PaperConfig for config")
    if config.is_portfolio or isinstance(state, PortfolioPaperState):
        if execution_data is not None:
            raise ConfigError(
                "execution_data is not supported on a portfolio paper session; run each "
                "instrument as its own single-instrument two-grid session"
            )
        return step_portfolio(data, signals, state, config, aux_data, start_from_ns)

    if not isinstance(data, MarketData):
        raise ConfigError("step expects a MarketData for data")
    if not isinstance(signals, Signals):
        raise ConfigError("step expects a Signals for signals")
    if not isinstance(state, PaperState):
        raise ConfigError("step expects a PaperState for state")

    # Two-grid run (§6.1): translate the signal-grid slice onto its execution grid with the
    # same kernel the backtest uses, then drive the unchanged backends on the fine grid.
    # Everything below — the cursor, idempotency, aux, the ledger — therefore lives on the
    # execution clock, exactly as if the caller had supplied the fine bars directly.
    if execution_data is not None:
        data, signals, config, aux_data = _translate_two_grid(
            data, signals, config, aux_data, execution_data
        )

    # Enforce the explicit-over-default position-change policy (§9.3/§4.7) before any
    # backend work. This is the single source of truth for ``on_opposite_signal`` (plan
    # blocker #1) — it lives on ``base.signal``, not on ``PaperConfig``.
    config.base.validate(paper_trading=True)

    n = data.n_bars
    if signals.n_bars != n:
        raise InvalidSignalError(
            f"signals cover {signals.n_bars} bars but data has {n}; must be aligned"
        )
    if n == 0:
        return state, []

    instrument = config.base.instrument
    asset_class = instrument.asset_class if isinstance(instrument, Instrument) else ""
    # §4.5/§6.1: a long-only asset class cannot express a short; reject before any
    # backend work (same validate phase as the backtest adapters).
    validate_long_only(signals, asset_class)

    ts = data.timestamps.as_unit("ns").asi8  # type: ignore[attr-defined, unused-ignore]
    ts = np.asarray(ts, dtype=np.int64)
    # Monotonicity of the *slice* guards against corrupt/out-of-order data (still a
    # DuplicateBarError — these are effectively replays of already-seen bars).
    if not (np.diff(ts) > 0).all():
        raise DuplicateBarError("paper bars must be strictly increasing in time")
    # Idempotency (§9.6): replay protection. A bar at or before the cursor is a
    # stale/duplicate and must never be reprocessed. Window-replay engines (vectorbt,
    # backtrader) are the exception: they *must* re-read context bars (the carried entry,
    # or an indicator warmup) before the cursor each call, so a "window call" that
    # advances the cursor is allowed; a slice that does not advance it is still a
    # duplicate.
    engine_cls = get_paper_engine(config.engine)
    is_window_call = (
        bool(getattr(engine_cls, "WINDOW_REPLAY", False))
        and state.last_processed_ns is not None
        and int(ts[-1]) > int(state.last_processed_ns)
    )
    if (
        not is_window_call
        and state.last_processed_ns is not None
        and (ts <= state.last_processed_ns).any()
    ):
        raise DuplicateBarError(
            f"bar timestamp {int(ts[ts <= state.last_processed_ns][0])} is not after "
            f"last_processed_ns={state.last_processed_ns} (idempotency, §9.6)"
        )
    # Gaps (bars skipped between runs) are *allowed* — they are inherent to streaming
    # feeds and are not replays. The plan previously conflated gaps with stale/duplicate
    # by requiring contiguity; that requirement is dropped (plan blocker #9).

    # Aux data for ATR-based exits (§5.2): the exit configs reference names, the backend
    # reads them from ``state.aux_data`` on every step. Storing on the state (and thereby
    # persisting it) keeps the engine invocation a plain ``execute(state, data, signals,
    # config)`` call — no per-backend signature drift.
    if aux_data is not None:
        state.aux_data = dict(aux_data)

    # Fresh-session live anchor (§9.6): when the caller did not pin one explicitly
    # (workers do not — see _auto_live_anchor_ns), auto-derive it from wall-clock now so a
    # live launch starts trading at the current bar and ignores the warmup backfill.
    if start_from_ns is None and state.last_processed_ns is None:
        start_from_ns = _auto_live_anchor_ns(data)

    try:
        engine = engine_cls()
        new_events = engine.execute(
            state=state,
            data=data,
            signals=signals,
            config=config,
            start_from_ns=start_from_ns,
        )
    except DuplicateBarError:
        raise
    except EngineError:
        raise
    except CalendarMismatchError:
        # §4.4 strict mode: the declared calendar has authority — surface the data error
        # unchanged (backtest parity) instead of wrapping it as an execution failure.
        raise
    except DataShapeError:
        # §5.2 contract: a misaligned precomputed aux array is a data error, not an engine
        # failure — surface it unchanged (backtest parity) so callers can handle it.
        raise
    except Exception as exc:  # noqa: BLE001 — wrap engine failure as §15 EngineError
        raise EngineError(f"paper engine {config.engine!r} failed: {exc}") from exc

    prior_position = (
        0.0
        if state.open_position is None
        else float(state.open_position.side) * float(state.open_position.quantity)
    )
    _validate_position_changes(new_events, state.instrument_id, prior_position)
    for event in new_events:
        state.ledger.append(event)
    if new_events or is_window_call:
        # A window-replay engine re-reads bars <= the cursor, so a window call that
        # produces no *new* events still advances the cursor past the bars it evaluated.
        state.last_processed_ns = int(ts[-1])
    # Persist the last close so equity can be derived on resume even though bars are not
    # stored (plan blocker #5). Used to mark the open position to market on reload.
    if n > 0:
        state.last_price = float(data.close[-1])
    state.open_position = _open_position_from_ledger(state.ledger, state.instrument_id)
    # Auto-save if the state knows its db_path (new scheduled-run behavior)
    # The db_path may come from config.state_path or from PaperState.db_path
    db_path = getattr(state, "db_path", None) or getattr(config, "state_path", None)
    run_id = getattr(state, "run_id", None) or "default"
    if db_path:
        try:
            # also ensure the strategy registry is up to date
            state.db_path = db_path
            state.run_id = run_id
            # ensure strategy registry entry exists (for strategy_name-based runs)
            try:
                from ube.papertrading.state import get_or_create_run_id

                # if state was created via strategy_name, ensure the mapping exists
                # we don't have strategy_name here, but run_id is the strategy_name in new API
                get_or_create_run_id(db_path, run_id, state.instrument_id)
            except Exception:
                pass
            state.save(db_path, run_id=run_id)
            # also persist trades/equity for the trade_table view
            try:
                import pandas as pd

                # trades
                # we need instrument for trades()
                from ube.core.instrument import Instrument as _Instr
                from ube.core.ledger import trades as _trades
                from ube.papertrading.state import save_equity, save_trades

                instr = config.base.instrument
                if isinstance(instr, _Instr):
                    tlist = list(_trades(state.ledger, {instr.symbol: instr}))
                    save_trades(db_path, run_id, tlist)
                    # equity - build from ledger + current state (simple)
                    # For now, save a single equity point per step (the current equity)
                    # Full equity curve will be built incrementally
                    # Use the same logic as main.py: cash + unrealized
                    from ube.core.ledger import EventType as _ET

                    # Paper GBPUSD forex fix: running = start+Σnet, not equity_at
                    # same-bar reverse polluted; balance must be before next open
                    # (qty floor already fixed actor.py:578)
                    total_cash = 0.0
                    has_cash = False
                    for e in state.ledger.events:
                        if e.event_type == _ET.CASH_MOVEMENT and e.amount is not None:
                            has_cash = True
                            total_cash += float(e.amount)
                        elif (
                            e.event_type in (_ET.COMMISSION, _ET.FUNDING_PAYMENT)
                            and e.amount is not None
                        ):
                            has_cash = True
                            total_cash -= float(e.amount)
                    bal = total_cash if has_cash else 0.0
                    # Fix: paper notional must be balance*leverage*value/price —
                    # 100x 10% on GBPUSD 1.355 => 73k not 112
                    # (was using cash without leverage*value scaling for forex, giving 151 not 99k)
                    # position_size display 0-100: notional/(equity*leverage)*100 —
                    # keep sizing qty floor unchanged
                    _cfg_risk = getattr(getattr(config, "base", None), "risk", None)
                    _cfg_sizing = (
                        getattr(_cfg_risk, "sizing", None) if _cfg_risk is not None else None
                    )
                    _lev = (  # noqa: F841 — for trade_table display parity GBPUSD forex 10.05% not 1005%
                        float(_cfg_sizing.leverage)
                        if _cfg_sizing is not None and _cfg_sizing.leverage is not None
                        else 1.0
                    )
                    if state.open_position and state.last_price is not None:
                        mult = float(instr.contract_multiplier or 1.0)
                        pos = state.open_position
                        # Mark the open position at its full market value
                        # (qty*side*last*mult), matching equity_curve(): cash already
                        # booked the full ±notional fill legs (short opens credit,
                        # long opens debit), so the mark must offset them. Using
                        # PnL-from-entry here inflates/deflates equity by one notional
                        # per side (negative on open longs, +notional on open shorts).
                        bal += (
                            float(pos.quantity)
                            * float(pos.side)
                            * float(state.last_price)
                            * mult
                        )
                    # append one equity point
                    eq_df = pd.DataFrame(
                        [{"timestamp": int(ts[-1]), "equity": float(bal), "returns": 0.0}]
                    )
                    save_equity(db_path, run_id, eq_df)
                    # §10: statistics are auxiliary — a snapshot failure is logged (§15
                    # diagnostic logging) and never fails the step or the persisted ledger.
                    try:
                        _refresh_stats_snapshot(db_path, run_id, data, config, state, tlist)
                    except Exception:  # noqa: BLE001 — auxiliary; surface via logging
                        logging.getLogger("ube").warning(
                            "statistics snapshot failed for run %r", run_id, exc_info=True
                        )
            except Exception:
                pass
        except Exception:
            pass
    return state, new_events


def _normalize_portfolio_inputs(mapping: object, name: str) -> dict[str, Any]:
    """Key a paper-trading data/signal mapping by instrument symbol."""
    if not isinstance(mapping, Mapping):
        raise ConfigError(f"portfolio {name} must be a {{instrument_id: value}} mapping")
    out: dict[str, Any] = {}
    for key, value in mapping.items():
        symbol = getattr(key, "symbol", None)
        symbol = symbol if isinstance(symbol, str) and symbol.strip() else str(key)
        if symbol in out:
            raise ConfigError(f"duplicate portfolio {name} key {symbol!r}")
        out[symbol] = value
    return out


def _portfolio_aux(
    aux_data: Mapping[str, Any] | None, symbol: str
) -> Mapping[str, Any] | None:
    """Select a leg's aux map, accepting a flat map or ``symbol -> map``."""
    if aux_data is None:
        return None
    value = aux_data.get(symbol)
    if isinstance(value, Mapping):
        return value
    return aux_data


def _leg_equity(
    state: PaperState, instrument: Instrument, fx_rate: float = 1.0
) -> float:
    """Cash + open-position mark for one leg, converted into the base currency."""
    total_cash = 0.0
    has_cash = False
    for event in state.ledger.events:
        if event.event_type is EventType.CASH_MOVEMENT and event.amount is not None:
            has_cash = True
            total_cash += float(event.amount)
        elif (
            event.event_type in (EventType.COMMISSION, EventType.FUNDING_PAYMENT)
            and event.amount is not None
        ):
            has_cash = True
            total_cash -= float(event.amount)
    balance = total_cash if has_cash else 0.0
    if state.open_position is not None and state.last_price is not None:
        multiplier = float(instrument.contract_multiplier or 1.0)
        position = state.open_position
        balance += (
            float(position.quantity)
            * float(position.side)
            * float(state.last_price)
            * multiplier
        )
    return float(balance) * float(fx_rate)


def _refresh_portfolio_stats_snapshot(
    db_path: str,
    run_id: str,
    data: Mapping[str, MarketData],
    config: PaperConfig,
    state: PortfolioPaperState,
    closed: list[Trade],
) -> None:
    """Persist the §10 statistics snapshot for the combined portfolio.

    Mirrors the single-instrument guard: recompute only when the closed-trade count grows
    (or a prior snapshot's returns tier can be retried once the equity grid has grown).
    """
    from ube.stats import load_stats, save_stats

    closed_trades = len(closed)
    latest_closed_trade_ns = (
        max(int(trade.exit_timestamp) for trade in closed) if closed else None
    )
    latest_stats = load_stats(db_path, run_id)
    if latest_stats.empty:
        seen_trades = 0
        seen_equity_points = 0
        stats_complete = True
    else:
        latest_meta = latest_stats.iloc[0]
        seen_trades = int(latest_meta["trade_count"])
        seen_equity_points = int(latest_meta["n_equity_points"])
        stats_complete = "returns" in str(latest_meta["tiers"]).split(",")
    from ube.papertrading.state import load_equity

    equity_history = load_equity(db_path, run_id)
    if latest_closed_trade_ns is None:
        equity_points_through_close = 0
    else:
        equity_points_through_close = int(
            (equity_history["timestamp"].astype("int64") <= latest_closed_trade_ns).sum()
        )
    retry_partial = not stats_complete and equity_points_through_close > seen_equity_points
    if not (closed_trades > seen_trades or (closed_trades == seen_trades and retry_partial)):
        return
    snapshot = state.stats(data, config, through_ns=latest_closed_trade_ns)
    save_stats(db_path, run_id, snapshot, trade_count=closed_trades)
    state.stats_trade_count = closed_trades


def _save_portfolio_rollup(
    state: PortfolioPaperState,
    market_data: Mapping[str, MarketData],
    config: PaperConfig,
    db_path: str,
    run_id: str,
) -> None:
    """Persist the parent session's combined trades, equity point and manifest."""
    portfolio = config.portfolio_config
    if not isinstance(portfolio, PortfolioConfig):  # pragma: no cover — caller guarantees
        raise ConfigError("_save_portfolio_rollup requires PaperConfig.portfolio")

    instruments = portfolio.instrument_map
    combined_trades = list(trades(state.ledger, instruments=instruments))
    save_trades(db_path, run_id, combined_trades)

    base_currency = config.base.base_currency or portfolio.base_currency
    rates = _portfolio_currency_rates(portfolio, base_currency, config.overrides)
    cursor = state.last_processed_ns
    if cursor is not None:
        total = (
            sum(
                _leg_equity(state.states[symbol], instruments[symbol], rates[symbol])
                for symbol in state.instrument_ids
            )
            + state.unallocated_cash
        )
        equity_df = pd.DataFrame(
            [{"timestamp": int(cursor), "equity": float(total), "returns": 0.0}]
        )
        save_equity(db_path, run_id, equity_df)
    state.save(db_path, run_id=run_id)

    # The stats snapshot remains auxiliary: never fail a step because of it.
    try:
        _refresh_portfolio_stats_snapshot(
            db_path, run_id, market_data, config, state, combined_trades
        )
    except Exception:  # noqa: BLE001 — auxiliary
        logging.getLogger("ube").debug("portfolio statistics snapshot skipped", exc_info=True)


def step_portfolio(
    data: object,
    signals: object,
    state: PaperState,
    config: PaperConfig,
    aux_data: Mapping[str, Any] | None = None,
    start_from_ns: int | None = None,
) -> tuple[PaperState, list[LedgerEvent]]:
    """Process one portfolio slice through the engine's per-instrument backends.

    Every leg runs through the *existing* single-instrument :func:`step` with its own
    engine-specific state; only the capital feeding each leg changes: the shared balance
    is split by the configured :data:`~ube.core.portfolio.AllocationPolicy` and handed to
    that leg as its ``starting_balance``. The parent session then persists one combined
    equity point and one trade table under its own ``run_id``.
    """
    portfolio = config.portfolio_config
    if not isinstance(portfolio, PortfolioConfig):
        raise ConfigError("step_portfolio requires PaperConfig.portfolio")
    if not isinstance(state, PortfolioPaperState):
        raise ConfigError("step_portfolio requires a PortfolioPaperState")
    if not isinstance(config, PaperConfig):
        raise ConfigError("step_portfolio requires a PaperConfig")

    data_map = _normalize_portfolio_inputs(data, "data")
    signal_map = _normalize_portfolio_inputs(signals, "signals")
    portfolio.validate_data(list(data_map))
    portfolio.validate_data(list(signal_map))
    config.base.validate(paper_trading=True)

    weights = allocation_weights(portfolio.allocation, portfolio.instrument_ids)
    overrides = config.overrides
    shared_balance = _portfolio_shared_balance(config)
    base_currency = config.base.base_currency or portfolio.base_currency
    rates = _portfolio_currency_rates(portfolio, base_currency, overrides)
    state.unallocated_cash = _portfolio_unallocated(weights, shared_balance)
    sizing = portfolio.sizing or config.base.risk.sizing
    if sizing.kind == "fixed_units":
        raise ConfigError(
            "portfolio paper trading cannot use fixed_units sizing: units are not scaled "
            "by the shared-capital allocation"
        )

    instruments = portfolio.instrument_map
    new_events: list[LedgerEvent] = []
    for symbol in portfolio.instrument_ids:
        md = data_map[symbol]
        sig = signal_map[symbol]
        if not isinstance(md, MarketData):
            raise ConfigError(
                f"portfolio data[{symbol!r}] must be a MarketData; got {type(md).__name__}"
            )
        if not isinstance(sig, Signals):
            raise ConfigError(
                f"portfolio signals[{symbol!r}] must be Signals; got {type(sig).__name__}"
            )
        # The leg is funded in its settlement currency, so divide the base-currency share
        # by the conversion rate; the combined equity then sums to the shared balance.
        share = shared_balance * float(weights[symbol]) / rates[symbol]
        if share <= 0.0:
            # A zero allocation means this instrument gets none of the pool. Skipping
            # keeps zero-balance legs out of engines that reject them, and matches the
            # backtest orchestrator's behaviour.
            continue
        leg_overrides = dict(overrides)
        leg_overrides["starting_balance"] = share
        leg_base = dataclasses.replace(
            config.base,
            instrument=instruments[symbol],
            risk=dataclasses.replace(config.base.risk, sizing=sizing),
            engine_overrides=leg_overrides,
            portfolio=None,
        )
        leg_config = dataclasses.replace(
            config,
            base=leg_base,
            portfolio=None,
            starting_balance=share,
        )
        _, events = step(
            md,
            sig,
            state.states[symbol],
            leg_config,
            aux_data=_portfolio_aux(aux_data, symbol),
            start_from_ns=start_from_ns,
        )
        new_events.extend(events)

    state.last_processed_ns = state._max_cursor()
    db_path = state.db_path or config.state_path
    run_id = state.run_id or "default"
    if db_path:
        _save_portfolio_rollup(state, data_map, config, db_path, run_id)

    new_events.sort(key=lambda event: (int(event.timestamp), event.instrument_id))
    return state, new_events


def run(
    strategy_name: str,
    data: object,
    signals: object,
    config: PaperConfig,
    *,
    db_path: str | None = None,
    run_id: str | None = None,
    aux_data: Mapping[str, Any] | None = None,
    start_from_ns: int | None = None,
    execution_data: object | None = None,
) -> tuple[PaperState, list[LedgerEvent]]:
    """One-call scheduled-run entry point (strategy_name → run_id → step → auto-save).

    This is the `strategy_name`-keyed API the scheduled paper-trading scripts
    actually need: it owns `load-or-init` + `step` + durable `trades`/`equity`
    persistence internally, so every `step` call is atomic and survives a
    process exit (memory discarded each run). The caller no longer needs to
    manually `try: load() except: init()` and `save()`.

    Args:
        strategy_name: Human-readable strategy name (e.g. ``"BITCOIN_m5"``).
            Used as the stable key in the ``strategies`` table and as the
            ``run_id`` for ``paper_state`` (one row per strategy).
        data: New bars for a single instrument, or ``{instrument_id: MarketData}`` for a
            portfolio session, aligned with ``signals``.
        signals: 4-column signals for the same bar grid, or ``{instrument_id: Signals}``
            for a portfolio session.
        config: Canonical ``PaperConfig`` (already built externally from
            ``config.yaml`` — never a raw dict).
        db_path: Explicit sqlite path. When ``None``, uses
            ``config.state_path``.
        run_id: Optional explicit run_id override (defaults to
            ``strategy_name``).
        aux_data: Optional derived-series map (§5.2) referenced by name from ATR exits —
            forwarded to :func:`step` and stored on ``state.aux_data``. For a portfolio
            run a flat map (shared by every leg) or ``{instrument_id: map}`` is accepted.
        start_from_ns: Optional int64-ns first-tradable-bar anchor for a fresh session —
            forwarded to :func:`step` (suppresses pre-anchor entries on a live launch).

    Returns:
        ``(state, new_events)`` — same as ``step`` but with auto-persistence
        already done.
    """
    # canonical config is required (never a raw yaml dict)
    if not isinstance(config, PaperConfig):
        raise ConfigError(
            "ube.paper.run expects a canonical PaperConfig (build it externally from config.yaml)"
        )

    effective_db = db_path if db_path is not None else getattr(config, "state_path", None)
    if not effective_db:
        raise ConfigError(
            "db_path is required for scheduled paper trading "
            "(set config.state_path or pass db_path)"
        )

    is_str_name = isinstance(strategy_name, str) and strategy_name.strip()
    effective_run_id = (
        (run_id or strategy_name).strip() if is_str_name else (run_id or "default")
    )
    if not effective_run_id:
        raise ConfigError("strategy_name / run_id must be a non-empty string")

    # ensure strategy registry entry exists and get the stable run_id
    try:
        from ube.papertrading.state import get_or_create_run_id

        # instrument_id may not be known until after load/init, so use config's instrument
        # for the first creation. A portfolio session registers every leg, in order.
        portfolio = config.portfolio_config
        if portfolio is not None:
            instr_id = ",".join(portfolio.instrument_ids)
        else:
            instr = config.base.instrument
            instr_id = instr.symbol if isinstance(instr, Instrument) else str(instr)
        effective_run_id = get_or_create_run_id(
            str(effective_db), str(effective_run_id), str(instr_id)
        )
    except Exception:
        # if registry fails, fall back to the raw run_id — step will still work
        pass

    # load-or-init (the try-load-fallback every caller was hand-rolling)
    state_cls = get_state_class(config.engine)
    try:
        if config.is_portfolio:
            state: PaperState = PortfolioPaperState.load(
                str(effective_db),
                run_id=str(effective_run_id),
                state_cls=state_cls,
            )
        else:
            state = state_cls.load(str(effective_db), run_id=str(effective_run_id))
        # ensure the loaded state knows its persistence location for auto-save
        state.db_path = str(effective_db)
        state.run_id = str(effective_run_id)
    except Exception as exc:
        # distinguish "no row for run_id" (fresh strategy) from corrupt DB
        msg = str(exc)
        if "no paper state for run_id" in msg or "does not exist" in msg:
            state = init(config, run_id=str(effective_run_id), db_path=str(effective_db))
        else:
            raise

    if config.is_portfolio:
        if execution_data is not None:
            raise ConfigError(
                "execution_data is not supported on a portfolio paper session; run each "
                "instrument as its own single-instrument two-grid session"
            )
        if not isinstance(state, PortfolioPaperState):
            raise ConfigError("portfolio paper run requires a PortfolioPaperState")
        return step_portfolio(
            data,
            signals,
            state,
            config,
            aux_data=aux_data,
            start_from_ns=start_from_ns,
        )
    if not isinstance(data, MarketData):
        raise ConfigError("paper run expects a MarketData")
    if not isinstance(signals, Signals):
        raise ConfigError("paper run expects Signals")

    # delegate to step (which now auto-saves and persists trades/equity)
    return step(
        data,
        signals,
        state,
        config,
        aux_data=aux_data,
        start_from_ns=start_from_ns,
        execution_data=execution_data,
    )


def _suffix_signals(full_targets: list[int], a: int) -> Signals:
    """Build the not-yet-processed slice of a target-derived signal set."""
    full_signals = from_target(np.asarray(full_targets, dtype=np.int64))
    return Signals(
        long_entry=full_signals.long_entry[a:],
        long_exit=full_signals.long_exit[a:],
        short_entry=full_signals.short_entry[a:],
        short_exit=full_signals.short_exit[a:],
    )


def _suffix_market_data(data: MarketData, a: int) -> MarketData:
    """The not-yet-processed slice of a bar series."""
    return MarketData(
        open=data.open[a:],
        high=data.high[a:],
        low=data.low[a:],
        close=data.close[a:],
        volume=data.volume[a:],
        index=data.timestamps[a:],
    )


def _cursor_offset(data: MarketData, last_processed_ns: int | None) -> int:
    """First bar index strictly after the persisted cursor."""
    ts = np.asarray(data.timestamps.as_unit("ns").asi8, dtype=np.int64)  # type: ignore[attr-defined, unused-ignore]
    if last_processed_ns is None:
        return 0
    return int(np.searchsorted(ts, int(last_processed_ns), side="right"))


def run_auto(
    data: object,
    signal_fn: Callable[[MarketData], int] | Mapping[str, Callable[[MarketData], int]],
    config: PaperConfig,
    state: PaperState | None = None,
    *,
    run_id: str = "default",
    execution_data: object | None = None,
) -> list[LedgerEvent]:
    """Mode B (§9.1 "call me"): stream a signal callable over the bars (§9.2).

    The callable is invoked per bar with a growing window (``data.head(i + 1)``), exactly
    like :func:`ube.core.signals.from_callable`. Only bars *after* the state cursor are
    processed, so repeated calls with appended history continue the session (the
    signal-function state lives in ``state.signal_fn_state``; the full target array is
    recomputed from history each call, which matches ``from_callable`` semantics).
    Window-replay engines (vectorbt, backtrader) are handed the full supplied series,
    not just the post-cursor suffix: they have to re-read the carried entry and warmup
    bars to rebuild an open position.

    Args:
        data: The (possibly full) bar series, or ``{instrument_id: MarketData}`` for a
            portfolio session.
        signal_fn: A callable returning ``-1/0/1`` for a growing window. A portfolio run
            accepts one shared callable or ``{instrument_id: callable}``.
        config: The paper-trading configuration.
        state: An existing session state, or ``None`` to create one (ephemeral unless
            ``config.state_path`` is set).
        execution_data: Optional finer execution-grid bars (§6.1) for a two-grid session.
            When supplied, the signal callable is evaluated on the coarse ``data`` and the
            whole history is translated at once onto the fine grid, so a later coarse bar
            can still fill the prior bar's ``next_open``/``next_close`` decision before the
            per-engine slice is taken. Single-instrument only.

    Returns:
        The list of ledger events produced by this call (empty if no new bars).
    """
    if config.is_portfolio or isinstance(state, PortfolioPaperState):
        if execution_data is not None:
            raise ConfigError(
                "execution_data is not supported on a portfolio paper session; run each "
                "instrument as its own single-instrument two-grid session"
            )
        return _run_auto_portfolio(data, signal_fn, config, state, run_id=run_id)

    if not isinstance(data, MarketData):
        raise ConfigError("run_auto expects a MarketData")
    if not callable(signal_fn):
        raise ConfigError("run_auto expects a signal callable")
    if state is None:
        state = init(config, run_id=run_id)

    n_coarse = data.n_bars
    if n_coarse == 0:
        return []
    full_targets = [int(signal_fn(data.head(i + 1))) for i in range(n_coarse)]
    state.signal_fn_state["targets"] = full_targets
    full_signals = _suffix_signals(full_targets, 0)

    # Two-grid run (§6.1): translate the *whole* supplied signal history once, so a coarse
    # bar that fills the previous bar's next_open/next_close decision is present whenever it
    # arrives. Every backend then runs on the fine grid exactly as in a single-grid session.
    if execution_data is not None:
        data, full_signals, config, _ = _translate_two_grid(
            data, full_signals, config, None, execution_data
        )

    n = data.n_bars
    a = _cursor_offset(data, state.last_processed_ns)
    if a >= n:
        return []

    # Window-replay engines rebuild an open position from the bars they replay, so the
    # slice must keep the history before the cursor; the backend derives its own window
    # start from the state. Streaming engines only ever see the new bars.
    start = 0 if get_paper_engine(config.engine).WINDOW_REPLAY else a
    sliced_signals = Signals(
        long_entry=full_signals.long_entry[start:],
        long_exit=full_signals.long_exit[start:],
        short_entry=full_signals.short_entry[start:],
        short_exit=full_signals.short_exit[start:],
    )
    _, events = step(
        _suffix_market_data(data, start),
        sliced_signals,
        state,
        config,
    )
    return events


def _run_auto_portfolio(
    data: object,
    signal_fn: Callable[[MarketData], int] | Mapping[str, Callable[[MarketData], int]],
    config: PaperConfig,
    state: PaperState | None,
    *,
    run_id: str,
) -> list[LedgerEvent]:
    """Portfolio variant of :func:`run_auto`: stream one callable per instrument."""
    portfolio = config.portfolio_config
    if not isinstance(portfolio, PortfolioConfig):
        raise ConfigError("run_auto portfolio mode requires PaperConfig.portfolio")
    data_map = _normalize_portfolio_inputs(data, "data")
    portfolio.validate_data(list(data_map))
    if isinstance(signal_fn, Mapping):
        fn_map = _normalize_portfolio_inputs(signal_fn, "signal_fn")
        portfolio.validate_data(list(fn_map))
    elif callable(signal_fn):
        fn_map = {symbol: signal_fn for symbol in portfolio.instrument_ids}
    else:
        raise ConfigError(
            "run_auto portfolio mode expects one callable or {instrument_id: callable}"
        )

    if state is None:
        state = init(config, run_id=run_id)
    if not isinstance(state, PortfolioPaperState):  # pragma: no cover — init guarantees
        raise ConfigError("run_auto portfolio state must be a PortfolioPaperState")

    slices_data: dict[str, MarketData] = {}
    slices_signals: dict[str, Signals] = {}
    window_replay = get_paper_engine(config.engine).WINDOW_REPLAY
    for symbol in portfolio.instrument_ids:
        md = data_map[symbol]
        fn = fn_map[symbol]
        if not isinstance(md, MarketData):
            raise ConfigError(
                f"portfolio data[{symbol!r}] must be a MarketData; got {type(md).__name__}"
            )
        if not callable(fn):
            raise ConfigError(f"portfolio signal_fn[{symbol!r}] must be callable")
        n = md.n_bars
        if n == 0:
            continue
        full_targets = [int(fn(md.head(i + 1))) for i in range(n)]
        leg_state = state.states[symbol]
        leg_state.signal_fn_state["targets"] = full_targets
        a = _cursor_offset(md, leg_state.last_processed_ns)
        if a >= n:
            continue
        start = 0 if window_replay else a
        slices_data[symbol] = _suffix_market_data(md, start)
        slices_signals[symbol] = _suffix_signals(full_targets, start)

    if not slices_data:
        return []
    _, events = step_portfolio(slices_data, slices_signals, state, config)
    return events


# ---------------------------------------------------------------------------
# RecordingBackend — a deterministic in-memory broker for unit tests (no engine dep).
# ---------------------------------------------------------------------------


def decide_action(
    sim_side: int,
    *,
    long_entry: bool,
    long_exit: bool,
    short_entry: bool,
    short_exit: bool,
    allow_short: bool,
    policy: str,
) -> str:
    """Resolve the per-bar position-change action from the 4-column signal.

    Shared by every backend (the recording fake *and* the nautilus strategy) so the
    engine-agnostic decision logic has a single source of truth (§9.4 comparability).

    Returns one of: ``"hold"``, ``"open_long"``, ``"open_short"``, ``"close"``,
    ``"reverse"`` (close the current position and open the opposite).
    """
    desired = 0
    if long_entry:
        desired = 1
    elif short_entry and allow_short:
        desired = -1
    elif long_exit or short_exit:
        desired = 0

    if sim_side == 0:
        if desired == 0:
            return "hold"
        return "open_long" if desired == 1 else "open_short"
    if desired == sim_side:
        return "hold"
    if desired == 0:
        return "close"
    # opposite signal -> apply the §9.3 position-change policy
    if policy == "reverse":
        return "reverse"
    if policy == "exit_only":
        return "close"
    return "hold"  # ignore


def encode_policy_signals(
    signals: Signals,
    *,
    allow_short: bool,
    policy: str,
    initial_side: int = 0,
) -> Signals:
    """Translate raw 4-column events into the stream the window-replay engines execute.

    Shared by the vectorbt and backtrader paper backends (the nautilus actor applies
    :func:`decide_action` per fill instead). It encodes the §9.3 ``on_opposite_signal``
    policy — a bare *opposite* entry (e.g. ``short_entry`` while long, with no matching
    ``long_exit``) becomes a reverse / exit-only / hold per ``policy`` — while passing
    *same-direction* entries straight through.

    Why same-direction entries are NOT collapsed onto a simulated position: these backends
    hand the whole window to a single engine call, so a ``sim_side`` tally cannot see the
    engine's *risk* exits (stop / take-profit / trailing / time). A stale tally would drop
    every later re-entry as "already long" and collapse a condition-style signal into a
    single trade, diverging from the backtest (which re-enters after each risk exit). By
    emitting the entry event and letting the engine resolve it, the engine opens when flat
    (including right after a risk exit) and ignores the redundant event while a position is
    still open — exactly the backtest's behaviour. ``sim_side`` is therefore only consulted
    to resolve an *opposite* bare signal into the configured policy action.

    ``initial_side`` seeds the tally from a carried position (``0`` on a cold window) so a
    resumed trade encodes its closes/flips against the side it actually holds. A bar whose
    four raw columns are all ``False`` carries no action and is skipped.
    """
    n = signals.n_bars
    long_entry = np.zeros(n, dtype=bool)
    long_exit = np.zeros(n, dtype=bool)
    short_entry = np.zeros(n, dtype=bool)
    short_exit = np.zeros(n, dtype=bool)
    sim_side = int(initial_side)
    for i in range(n):
        a_le = bool(signals.long_entry[i])
        a_lx = bool(signals.long_exit[i])
        a_se = bool(signals.short_entry[i]) and allow_short
        a_sx = bool(signals.short_exit[i])
        if not (a_le or a_lx or a_se or a_sx):
            continue
        if a_le:
            if sim_side == -1:  # bare long entry while short -> opposite policy
                if policy == "reverse":
                    short_exit[i] = True
                    long_entry[i] = True
                    sim_side = 1
                elif policy == "exit_only":
                    short_exit[i] = True
                    sim_side = 0
                # ignore -> drop the entry, hold the short
            else:
                # Same-direction (or from flat): pass through. The engine opens if flat
                # (including after a risk exit) and ignores it while already long.
                long_entry[i] = True
                sim_side = 1
            continue
        if a_se:  # (a_le is False here)
            if sim_side == 1:  # bare short entry while long -> opposite policy
                if policy == "reverse":
                    long_exit[i] = True
                    short_entry[i] = True
                    sim_side = -1
                elif policy == "exit_only":
                    long_exit[i] = True
                    sim_side = 0
                # ignore -> drop the entry, hold the long
            else:
                short_entry[i] = True
                sim_side = -1
            continue
        # Pure exit bar (no entry): any exit column closes the held side, matching
        # ``decide_action`` (both ``long_exit`` and ``short_exit`` set the desired
        # position flat). An exit while believed flat has nothing to close and is dropped.
        if a_lx or a_sx:
            if sim_side == 1:
                long_exit[i] = True
                sim_side = 0
            elif sim_side == -1:
                short_exit[i] = True
                sim_side = 0
    return Signals(
        long_entry=long_entry,
        long_exit=long_exit,
        short_entry=short_entry,
        short_exit=short_exit,
    )


class RecordingBackend(PaperEngine):
    """A dependency-free reference broker used by unit tests of the engine-agnostic core.

    It honors ``config.on_opposite_signal`` and the long-only guard, and emits the same
    ledger event kinds a real backend would (``signal_evaluated`` / ``order_submitted`` /
    ``fill`` / ``position_change`` / ``commission``). It is *not* a production backend —
    it is the spec's ``_RecordingBackend`` fake (plan §7, T2).
    """

    def execute(
        self,
        *,
        state: PaperState,
        data: MarketData,
        signals: Signals,
        config: PaperConfig,
        start_from_ns: int | None = None,
    ) -> list[LedgerEvent]:
        from ube.core.cost import fill_cost, resolve_cost_model, slipped_price

        # §4.4 calendar gate — the same policy every engine enforces: skip off-session
        # bars (warned) by default, raise CalendarMismatchError when strict. The front-end
        # (step/run/run_auto) reaches this via PaperEngine.execute in every backend.
        filtered = apply_calendar_policy(data, signals, config, engine_label="recording")
        if filtered is None:
            return []
        data, signals = filtered

        instrument = config.base.instrument
        asset_class = instrument.asset_class if isinstance(instrument, Instrument) else ""
        cost_model = resolve_cost_model(instrument if isinstance(instrument, Instrument) else None)
        allow_short = allows_short(asset_class)
        # on_opposite_signal is explicit-over-default (§4.7) — validate() already
        # guarantees it is set for paper trading, so no fallback is needed.
        assert config.base.signal.on_opposite_signal is not None
        policy = config.base.signal.on_opposite_signal

        events: list[LedgerEvent] = []
        iid = state.instrument_id
        ts = data.timestamps.as_unit("ns").asi8  # type: ignore[attr-defined, unused-ignore]

        # Resume the simulated position from the state (so resume is exercised).
        sim_side = 0
        sim_qty = 0.0
        if state.open_position is not None:
            sim_side = state.open_position.side
            sim_qty = state.open_position.quantity

        for i in range(data.n_bars):
            le = bool(signals.long_entry[i])
            lx = bool(signals.long_exit[i])
            se = bool(signals.short_entry[i])
            sx = bool(signals.short_exit[i])
            if not (le or lx or se or sx):
                continue
            price = float(data.close[i])
            t = int(ts[i])
            # Fresh-session live anchor (§9.6): bars fetched for indicator warmup are not
            # tradable — suppress their entries until ``start_from_ns`` (exits are inert
            # here: a fresh session holds no position before the anchor).
            if (
                start_from_ns is not None
                and state.last_processed_ns is None
                and t < int(start_from_ns)
            ):
                le = se = False
            action = decide_action(
                sim_side,
                long_entry=le,
                long_exit=lx,
                short_entry=se,
                short_exit=sx,
                allow_short=allow_short,
                policy=policy,
            )
            if action == "hold":
                continue
            close_first = action in ("close", "reverse")
            desired = 0
            if action == "open_long":
                desired = 1
            elif action == "open_short":
                desired = -1
            elif action == "reverse":
                desired = -sim_side  # open opposite of the current position

            # Emit the close (if any) then the open, as separate fills.
            if close_first and sim_qty > 0:
                close_side = -sim_side
                # §8 price-level slippage by the closing fill's direction.
                close_price = float(slipped_price(price, close_side, cost_model.slippage))
                notional = sim_qty * close_price
                commission = float(fill_cost(cost_model, notional=notional))
                close_order_id = f"close-{t}"
                events.append(
                    LedgerEvent(
                        EventType.ORDER_SUBMITTED,
                        t,
                        iid,
                        order_id=close_order_id,
                        side=close_side,
                        quantity=sim_qty,
                    )
                )
                events.append(
                    LedgerEvent(
                        EventType.FILL,
                        t,
                        iid,
                        order_id=close_order_id,
                        side=close_side,
                        quantity=sim_qty,
                        price=close_price,
                        notional=notional,
                        exit_reason="signal",
                    )
                )
                events.append(
                    LedgerEvent(
                        EventType.POSITION_CHANGE, t, iid, side=0, position_after=0.0
                    )
                )
                if commission > 0:
                    events.append(
                        LedgerEvent(EventType.COMMISSION, t, iid, amount=commission, currency="USD")
                    )
                sim_side, sim_qty = 0, 0.0

            if desired != 0:
                side = 1 if desired == 1 else -1
                # Use an all-in-ish size: 1.0 unit for the fake (deterministic).
                qty = 1.0
                # §8 price-level slippage by the opening fill's direction.
                open_price = float(slipped_price(price, side, cost_model.slippage))
                notional = qty * open_price
                commission = float(fill_cost(cost_model, notional=notional))
                order_id = f"{action}-{t}"
                events.append(
                    LedgerEvent(
                        EventType.SIGNAL_EVALUATED, t, iid, action=action
                    )
                )
                events.append(
                    LedgerEvent(
                        EventType.ORDER_SUBMITTED,
                        t,
                        iid,
                        order_id=order_id,
                        side=side,
                        quantity=qty,
                    )
                )
                events.append(
                    LedgerEvent(
                        EventType.FILL,
                        t,
                        iid,
                        side=side,
                        quantity=qty,
                        price=open_price,
                        notional=notional,
                        order_id=order_id,
                    )
                )
                events.append(
                    LedgerEvent(
                        EventType.POSITION_CHANGE,
                        t,
                        iid,
                        side=side,
                        position_after=side * qty,
                    )
                )
                if commission > 0:
                    events.append(
                        LedgerEvent(EventType.COMMISSION, t, iid, amount=commission, currency="USD")
                    )
                sim_side, sim_qty = side, qty
        return events
