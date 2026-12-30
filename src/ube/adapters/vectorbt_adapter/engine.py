"""vectorbt portfolio execution (mirrors ``actor.py`` for the Nautilus adapter).

vectorbt is *vectorized*: there is no per-bar actor. This module builds the
``vbt.Portfolio.from_signals`` call once from the translated signal frame (§6.1) and the
exit stop primitives (§4.2), wrapping any engine exception in
:class:`~ube.core.errors.EngineError`. The caller drives the two-pass sizing loop and folds
the resulting trade records into the canonical ledger.
"""

from __future__ import annotations

from typing import Any

from ube.adapters.vectorbt_adapter.adapt_data import VbtSignalInputs
from ube.core.errors import EngineError

__all__ = ["build_portfolio", "vbt"]

# vectorbt is an optional dependency (installed by the user). Guard the import so the module
# does not hard-fail when the package is absent; callers validate ``vbt is not None`` first.
try:  # pragma: no cover - exercised only when vectorbt is installed
    import vectorbt as vbt
    from vectorbt.portfolio.enums import StopEntryPrice as _StopEntryPrice
except ImportError:  # pragma: no cover
    vbt = None  # type: ignore[assignment]
    _StopEntryPrice = None  # type: ignore[assignment]


def build_portfolio(
    signals: VbtSignalInputs,
    *,
    init_cash: float,
    fees: float,
    sl_stop: Any,
    tp_stop: Any,
    sl_trail: Any,
    size: Any,
    price: Any = None,
) -> Any:
    """Call ``vbt.Portfolio.from_signals`` once and return the resulting portfolio.

    Args:
        signals: The translated signal frame from :func:`to_vbt_inputs`.
        init_cash: Starting cash (from the ``starting_balance`` override).
        fees: Per-trade commission fraction (must be commission-only — slippage is applied
            at the fill price level in the ledger fold, not via this parameter).
        sl_stop: Per-bar stop-loss fraction array/scalar, or ``None``.
        tp_stop: Take-profit fraction, or ``None``.
        sl_trail: Trailing-stop fraction, or ``None``.
        size: Per-bar ``size`` (amount) series, or ``1.0`` for the nominal pass.
        price: Optional engine fill-price series. ``None`` keeps vectorbt's native
            same-bar close fill; for ``execution_timing="next_open"`` the caller passes
            the execution frame's ``open`` so a decision on bar ``t`` fills at
            ``open[t+1]``.

    Returns:
        The ``vbt.Portfolio`` object (typed ``Any`` — vectorbt ships no stubs).

    Raises:
        EngineError: If vectorbt raises for any reason (wrapped with context).
    """
    if vbt is None:  # pragma: no cover - depends on the optional package
        raise EngineError(
            "vectorbt is not installed; install it (e.g. `pip install vectorbt`) "
            "to use the vectorbt engine"
        )
    try:
        return vbt.Portfolio.from_signals(
            close=signals.close,
            price=price,
            entries=signals.entries,
            exits=signals.long_exits,
            short_entries=signals.short_entries,
            short_exits=signals.short_exits,
            init_cash=init_cash,
            fees=fees,
            sl_stop=sl_stop,
            tp_stop=tp_stop,
            sl_trail=sl_trail,
            open=signals.open,
            high=signals.high,
            low=signals.low,
            size=size,
            size_type="amount",
            stop_entry_price=_StopEntryPrice.FillPrice,
            freq=signals.freq,
        )
    except Exception as exc:  # noqa: BLE001 - wrap whatever vectorbt raised
        raise EngineError(f"vectorbt backtest failed: {exc}") from exc
