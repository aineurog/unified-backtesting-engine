"""Position-sizing subsystem (§6.3, §8).

Direction and timing (signals, §6.1) and magnitude (sizing) are decoupled and
extensible independently: the signal says *what* to do, sizing says *how much*. Five
sizing kinds (§6.3):

- ``fixed_fraction``   — allocate ``value`` fraction of capital
  (position notional = ``value * capital``).
- ``fixed_units``      — buy exactly ``value`` units.
- ``volatility_target``— size so position volatility = ``value`` fraction of *unleveraged
  equity* (the exposure is then capped by the account's buying power, §6.3).
- ``all_in``           — 100% of capital per position (units = ``capital / price``).
- ``equal_weight``     — split capital equally across ``n`` positions (portfolio).

:class:`SizeModel` is a frozen dataclass carrying the ``kind`` and, where the kind needs
one, a ``value``. All sizers are pure, vectorized functions of capital/price/params that
return position size in *units* (float64), with no per-bar Python loops (§3 principle 1).

The ``fixed_fraction`` interpretation ("risk X% of capital") is deliberately *allocation
of a value-fraction of capital* (notional = ``value * capital``), not a risk-per-stop
scheme. A risk-per-stop variant ("risk X% of capital, stop distance D away") needs a stop
distance input and is out of scope here (flagged in the item report).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal, cast

import numpy as np
from numpy.typing import ArrayLike

from ube.core.cost import CostModel, fill_cost
from ube.core.errors import ConfigError

__all__ = [
    "SizeKind",
    "SIZE_KINDS",
    "SizeModel",
    "size_position",
    "size_with_capacity",
    "fixed_fraction_size",
    "fixed_units_size",
    "volatility_target_size",
    "all_in_size",
    "equal_weight_size",
    "floor_to_step",
]

SizeKind = Literal[
    "fixed_fraction", "fixed_units", "volatility_target", "all_in", "equal_weight"
]

#: The valid sizing kinds, in the §6.3 order.
SIZE_KINDS: tuple[str, ...] = (
    "fixed_fraction",
    "fixed_units",
    "volatility_target",
    "all_in",
    "equal_weight",
)

#: Kinds that require a ``value`` (the fraction / unit count / target volatility).
_VALUE_REQUIRED: frozenset[str] = frozenset(
    {"fixed_fraction", "fixed_units", "volatility_target"}
)


def _validate_value(value: object, name: str = "SizeModel.value") -> float:
    """Validate a sizing ``value``: a finite, strictly positive number."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"{name} must be a number; got {value!r}")
    f = float(value)
    if not math.isfinite(f) or f <= 0:
        raise ConfigError(f"{name} must be finite and positive; got {value!r}")
    return f


def _validate_leverage(value: object) -> float:
    """Validate ``leverage``: a finite multiplier strictly greater than zero."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"SizeModel.leverage must be a number; got {value!r}")
    f = float(value)
    if not math.isfinite(f) or f <= 0:
        raise ConfigError(f"SizeModel.leverage must be finite and > 0; got {value!r}")
    return f


@dataclass(frozen=True)
class SizeModel:
    """Frozen position-sizing model (§6.3).

    Attributes:
        kind: One of :data:`SIZE_KINDS` (default ``"all_in"``, the §7.1 default).
        value: The sizing parameter, required for ``fixed_fraction`` /
            ``fixed_units`` / ``volatility_target`` and forbidden otherwise. Its
            meaning depends on ``kind`` (a fraction of capital, a unit count, or a
            target volatility fraction respectively).
        vol: The name of an ``aux_data`` series supplying the per-bar volatility
            estimate for ``volatility_target`` sizing (a dimensionless fraction of
            price — e.g. ``0.02`` = 2%, an ATR/price ratio or a return standard
            deviation). Required by the *adapter* for ``volatility_target`` (§6.3):
            the library never computes volatility from the signal bars. Forbidden
            for every other ``kind``. The core sizers take the resolved ``vol`` array
            as an explicit argument and do not read this name.
    """

    kind: SizeKind = "all_in"
    value: float | None = None
    leverage: float = 1.0
    vol: str | None = None

    def __post_init__(self) -> None:
        if self.kind not in SIZE_KINDS:
            raise ConfigError(
                f"unsupported sizing kind={self.kind!r}; expected one of {SIZE_KINDS}"
            )
        if self.kind in _VALUE_REQUIRED:
            if self.value is None:
                raise ConfigError(f"sizing kind={self.kind!r} requires a value")
            object.__setattr__(self, "value", _validate_value(self.value))
        elif self.value is not None:
            raise ConfigError(
                f"sizing kind={self.kind!r} does not take a value; got {self.value!r}"
            )
        # ``vol`` names an aux_data series and is only meaningful for volatility_target
        # (§6.3); the adapter enforces that it is actually supplied, mirroring how the
        # ``ATRStop.atr`` reference is optional here but enforced there (§5.2).
        if self.vol is not None:
            if self.kind != "volatility_target":
                raise ConfigError(
                    f"sizing kind={self.kind!r} does not take a vol; got {self.vol!r}"
                )
            if not isinstance(self.vol, str) or not self.vol.strip():
                raise ConfigError(
                    f"SizeModel.vol must be a non-empty aux_data name; got {self.vol!r}"
                )
        # Leverage is the account's *buying-power* multiplier (§3.2 single source of
        # truth): the most notional one entry may commit is ``equity * leverage``.
        # Allocation sizers spend it as an exposure multiplier on allocated capital;
        # ``volatility_target`` budgets off unleveraged equity and is merely *capped* by
        # it (see :func:`size_with_capacity`). The adapter derives the venue's margin
        # capacity from it; cash accounts ignore it (force 1.0 in the adapter).
        object.__setattr__(self, "leverage", _validate_leverage(self.leverage))


def _as_float(value: ArrayLike, name: str) -> np.ndarray:
    """Coerce ``value`` to a float64 array and reject non-finite entries."""
    arr = np.asarray(value, dtype=np.float64)
    if not np.isfinite(arr).all():
        raise ConfigError(f"{name} must be finite")
    return arr


def _require_nonnegative(capital: np.ndarray) -> None:
    if (capital < 0).any():
        raise ConfigError("capital must be non-negative")


def _require_positive_price(price: np.ndarray) -> None:
    if (price <= 0).any():
        raise ConfigError("price must be positive")


def _divide(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    """Element-wise division, typed.

    numpy 2.x stubs type ``ndarray / ndarray`` (and ``np.divide``) as returning ``Any``,
    which trips ``mypy --strict``'s ``warn_return_any`` when returned directly. A typed
    local keeps the result honest without changing the (correct) element-wise semantics.
    """
    result: np.ndarray = numerator / denominator
    return result


def _entry_fee_rate(cost_model: CostModel | None) -> float:
    """Entry-fill commission rate as a fraction of notional.

    Reuses :func:`ube.core.cost.fill_cost` so the fee math has a single source of truth
    (§4.5) — this is not a second, independent implementation of the same calculation.
    Slippage is *not* reserved here: it is a price-level adjustment (see
    :func:`ube.core.cost.slipped_price`) applied to the fill price itself, so the
    entry notional the sizer prices already includes it. ``None`` means zero-cost (the
    §7.1 default), preserving fee-less behavior for callers that don't pass a cost
    model. Entry fee only: the exit fill is paid out of proceeds, not out of the
    upfront capital being sized here.
    """
    if cost_model is None:
        return 0.0
    return float(fill_cost(cost_model, notional=1.0).item())


def _check_affordable(
    capital: ArrayLike, price: ArrayLike, units: np.ndarray, cost_model: CostModel | None
) -> None:
    """Raise if the entry outlay (notional + entry fee) exceeds available capital (§7.1).

    Surfaces a genuine shortfall as a clear error in core — *before* the order reaches the
    venue — instead of letting the engine halt internally on a negative balance. A tiny
    tolerance absorbs float rounding at the exact-capital boundary (the fee-adjusted
    ``all_in`` / ``equal_weight`` sizers land exactly on capital).
    """
    cap = np.asarray(capital, dtype=np.float64)
    px = np.asarray(price, dtype=np.float64)
    gross = px * units
    total = gross + fill_cost(cost_model, notional=gross) if cost_model is not None else gross
    if (total > cap * (1.0 + 1e-9)).any():
        raise ConfigError(
            "position entry cost (notional + fees) exceeds available capital; "
            "the requested size cannot be funded"
        )


def floor_to_step(units: ArrayLike, step: float) -> np.ndarray:
    """Floor sized units onto the instrument's tradable lot grid (§7.1).

    The adapter converts a sized float into the venue's lot size; that conversion must
    never round **up**. An up-rounded quantity can exceed the exact size the
    affordability guard verified (e.g. 52.37 whole-lot units flooring to 52 is safe, but a
    venue rounding to 53 re-breaches capital by up to one lot's notional + fee — observed
    as a small residual account shortfall and an internal engine halt). Flooring keeps the
    final tradable quantity at or below the checked size. The tiny epsilon absorbs float
    representation error so a value like ``3.0`` stored as ``2.9999999996`` floors to 3,
    not 2.
    """
    if isinstance(step, bool) or not isinstance(step, (int, float)):
        raise ConfigError(f"step must be a positive number; got {step!r}")
    s = float(step)
    if not math.isfinite(s) or s <= 0:
        raise ConfigError(f"step must be finite and positive; got {step!r}")
    arr = _as_float(units, "units")
    return np.floor(arr / s + 1e-9) * s


def fixed_fraction_size(fraction: float, *, capital: ArrayLike, price: ArrayLike) -> np.ndarray:
    """Units for ``fraction`` of capital allocated to a position (§6.3).

    Position notional = ``fraction * capital``; ``units = fraction * capital / price``.
    ``capital`` and ``price`` may be scalars or arrays (broadcast together). ``fraction``
    is a fraction of capital — not a risk-per-stop amount (see the module docstring).
    """
    f = _validate_value(fraction, "fixed_fraction fraction")
    cap = _as_float(capital, "capital")
    px = _as_float(price, "price")
    _require_nonnegative(cap)
    _require_positive_price(px)
    return _divide(f * cap, px)


def fixed_units_size(units: ArrayLike) -> np.ndarray:
    """Units for the exact-unit-count sizer (§6.3): buy exactly ``value`` units."""
    arr = _as_float(units, "fixed_units value")
    if (arr <= 0).any():
        raise ConfigError("fixed_units value must be positive")
    return arr


def all_in_size(
    capital: ArrayLike, price: ArrayLike, cost_model: CostModel | None = None
) -> np.ndarray:
    """Fee-aware all-in sizer: 100% of capital, reserving the entry fee (§7.1).

    ``units = capital / (price * (1 + entry_fee_rate))``, where the entry-fee rate is the
    commission fraction from :func:`ube.core.cost.fill_cost` (slippage is already
    reflected in ``price`` via :func:`ube.core.cost.slipped_price`). Reserving
    the fee up front means the order no longer pushes the account negative when the venue
    charges commission on top of the notional (the previously-silent empty-result bug).
    """
    cap = _as_float(capital, "capital")
    px = _as_float(price, "price")
    _require_nonnegative(cap)
    _require_positive_price(px)
    fee = _entry_fee_rate(cost_model)
    return _divide(cap, px * (1.0 + fee))


def equal_weight_size(
    capital: ArrayLike, price: ArrayLike, n: int, cost_model: CostModel | None = None
) -> np.ndarray:
    """Fee-aware equal split of capital across ``n`` positions (portfolio, §7.1).

    ``units = (capital / n) / (price * (1 + entry_fee_rate))`` — like
    :func:`all_in_size`, the entry fee is reserved up front (§7.1).
    """
    if isinstance(n, bool) or not isinstance(n, int) or n <= 0:
        raise ConfigError(f"equal_weight n must be a positive integer; got {n!r}")
    cap = _as_float(capital, "capital")
    px = _as_float(price, "price")
    _require_nonnegative(cap)
    _require_positive_price(px)
    fee = _entry_fee_rate(cost_model)
    return _divide(cap / float(n), px * (1.0 + fee))


def volatility_target_size(
    target: float, *, capital: ArrayLike, price: ArrayLike, vol: ArrayLike
) -> np.ndarray:
    """Units so that position volatility equals ``target`` fraction of portfolio.

    The position's currency volatility is ``units * price * vol``, where ``vol`` is the
    instrument's per-bar volatility expressed as a fraction of price (dimensionless —
    e.g. ``0.02`` = 2%, i.e. an ATR/price ratio or a return standard deviation). Setting
    that equal to ``target * capital`` gives::

        units = target * capital / (price * vol)

    ``vol`` is a required *estimate input* (not computed here) — the caller supplies it
    from aux_data / an indicator (§5.2). Pure and vectorized.
    """
    t = _validate_value(target, "volatility_target value")
    cap = _as_float(capital, "capital")
    px = _as_float(price, "price")
    v = _as_float(vol, "vol")
    _require_nonnegative(cap)
    _require_positive_price(px)
    if (v <= 0).any():
        raise ConfigError("vol must be positive")
    return _divide(t * cap, px * v)


def size_position(
    kind_or_model: SizeModel | SizeKind,
    *,
    capital: ArrayLike,
    price: ArrayLike,
    n: int | None = None,
    vol: ArrayLike | None = None,
    cost_model: CostModel | None = None,
    capacity: ArrayLike | None = None,
) -> np.ndarray:
    """Dispatch a :class:`SizeModel` (or a bare ``kind``) to its sizer (§6.3).

    ``kind_or_model`` is either a :class:`SizeModel`, or a bare :data:`SizeKind` string
    (valid only for value-free kinds — ``all_in`` / ``equal_weight``). ``n`` is required
    for ``equal_weight``; ``vol`` is required for ``volatility_target``. ``cost_model``
    (optional) lets the fee-aware sizers reserve the entry fee. Returns units as a
    float64 array (0-d for scalar inputs).

    ``capacity`` is the maximum entry outlay (notional + fees) the account can fund —
    its *buying power*. It defaults to ``capital`` (the legacy single-pool behaviour, so
    a bare ``size_position`` call still holds every kind to the capital it is given).
    Every kind is checked against ``capacity``: a request that cannot be funded raises a
    :class:`~ube.core.errors.ConfigError` — it is never silently clipped (§7.1). This is
    why ``volatility_target`` is no longer exempt: its implied leverage is allowed only
    up to ``capacity`` (see :func:`size_with_capacity` for the account-level rule).
    """
    model = (
        kind_or_model
        if isinstance(kind_or_model, SizeModel)
        else SizeModel(kind=kind_or_model)
    )

    if model.kind == "fixed_fraction":
        units = fixed_fraction_size(
            cast(float, model.value), capital=capital, price=price
        )
    elif model.kind == "fixed_units":
        units = fixed_units_size(cast(float, model.value))
    elif model.kind == "volatility_target":
        if vol is None:
            raise ConfigError("volatility_target sizing requires a vol estimate")
        units = volatility_target_size(
            cast(float, model.value), capital=capital, price=price, vol=vol
        )
    elif model.kind == "all_in":
        units = all_in_size(capital, price, cost_model)
    else:  # equal_weight
        if n is None:
            raise ConfigError("equal_weight sizing requires n")
        units = equal_weight_size(capital, price, n, cost_model)

    _check_affordable(capital if capacity is None else capacity, price, units, cost_model)
    return units


def size_with_capacity(
    sizing: SizeModel,
    *,
    equity: float,
    leverage: float,
    price: float,
    n: int | None = None,
    vol: float | None = None,
    cost_model: CostModel | None = None,
) -> float:
    """Size one entry under the account buying-power rule (single source of truth, §6.3).

    The account holds ``equity`` (unleveraged, settlement currency) and is granted a
    ``leverage`` multiplier, so its **buying power** is ``capacity = equity * leverage``
    — the most notional (plus entry fee) one entry may commit. Every engine calls this
    (not the raw sizers) so the rule is identical across vectorbt / backtrader / nautilus
    and paper:

    * Allocation sizers (``all_in`` / ``fixed_fraction`` / ``equal_weight``) treat
      leverage as an **exposure multiplier on allocated capital**: they size off
      ``capacity`` (so ``all_in`` with ``leverage=3`` commits 3x equity).
    * ``volatility_target`` sizes off **unleveraged equity** — its volatility budget is a
      fraction of true equity, *not* of buying power — and is then held to ``capacity``:
      a target/vol ratio implying more than ``leverage`` turns of exposure is a loud
      ``ConfigError`` (never a silent clip). This removes the old double-count where a
      leveraged vol target compounded the multiplier (``target/vol * leverage``).

    Returns the requested units as a plain float; the caller is responsible for flooring
    to the venue lot grid and for any final fill-vs-request verification.
    """
    eq = float(equity)
    lev = float(leverage)
    capacity = eq * lev
    # Allocation kinds deploy buying power; volatility_target budgets off true equity.
    capital = eq if sizing.kind == "volatility_target" else capacity
    units = size_position(
        sizing,
        capital=capital,
        price=price,
        n=n,
        vol=vol,
        cost_model=cost_model,
        capacity=capacity,
    )
    return float(np.asarray(units).ravel()[0])
