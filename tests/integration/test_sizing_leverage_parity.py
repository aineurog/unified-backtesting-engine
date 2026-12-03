"""Account buying-power sizing parity across the public engines (§6.3, §7.1).

Leverage is the account's *buying power* (``equity * leverage``). Allocation sizers
(``all_in`` / ``fixed_fraction``) spend it as an exposure multiplier; ``volatility_target``
budgets volatility off **unleveraged equity** and is merely capped by it. These tests pin
the rule identically across vectorbt / backtrader / nautilus:

* vol_target exposure is ``target / vol`` turns of equity — *not* compounded by leverage
  (the old double-count);
* allocation sizers commit their fraction of the buying power;
* a request beyond the buying power is a loud ``EngineError`` on every engine — never a
  silent clip (the original vectorbt vol-target bug);
* tiny vol, leverage=1 over-exposure, and cash accounts (leverage forced to 1) behave the
  same everywhere;
* a multi-entry run funds later entries correctly so vectorbt does not clip them.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import ube
from ube.core.config import BacktestConfig, SignalConfig
from ube.core.cost import CostModel
from ube.core.data import MarketData
from ube.core.errors import ConfigError, EngineError
from ube.core.risk import RiskConfig, SizeModel
from ube.core.signals import from_target
from ube.testing.synthetic import PRESETS

_ENGINES = ["vectorbt", "backtrader", "nautilus"]
_INSTR = PRESETS["crypto_perp"].instrument
_VOL = 0.2
_EQUITY = 10_000.0


def _flat(price: float = 100.0, n: int = 8) -> MarketData:
    idx = pd.date_range("2024-01-01", periods=n, freq="1h", tz="UTC")
    close = np.full(n, price)
    return MarketData(
        open=close.copy(),
        high=close + 0.5,
        low=close - 0.5,
        close=close,
        volume=np.full(n, 1000.0),
        index=idx,
    )


def _path(n: int = 40, seed: int = 0) -> tuple[MarketData, object]:
    """A gently wandering 100-ish price path with four entry pulses."""
    rng = np.random.default_rng(seed)
    close = 100.0 * np.cumprod(1 + rng.normal(0.0, 0.01, n))
    open_ = np.r_[close[0], close[:-1]]
    data = MarketData(
        open=open_,
        high=np.maximum(open_, close) * 1.002,
        low=np.minimum(open_, close) * 0.998,
        close=close,
        volume=np.full(n, 1000.0),
        index=pd.date_range("2024-01-01", periods=n, freq="1h", tz="UTC"),
    )
    target = np.zeros(n, dtype=int)
    for a in (2, 10, 18, 26):
        target[a : a + 5] = 1
    return data, from_target(target)


def _run(
    engine: str,
    data: MarketData,
    signals,
    sizing: SizeModel,
    *,
    balance: float = _EQUITY,
    account_type: str = "margin",
    commission: float = 0.0,
    vol: float = _VOL,
):
    overrides = {"starting_balance": balance, "account_type": account_type}
    cfg = BacktestConfig(
        instrument=_INSTR,
        risk=RiskConfig(sizing=sizing),
        engine=engine,
        engine_overrides=overrides,
        cost_model=CostModel(commission=commission, slippage=0.0),
        compute_stats=False,
    )
    return ube.run(data, signals, cfg, aux_data={"v": np.full(data.n_bars, vol)})


def _qty(result) -> list[float]:
    return [float(t.quantity) for t in result.trades]


# ---------------------------------------------------------------------------
# vol_target budgets off unleveraged equity (no leverage double-count).
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("engine", _ENGINES)
def test_vol_target_exposure_is_target_over_vol_not_compounded(engine):
    # value/vol = 0.5/0.2 = 2.5 turns of equity. With leverage=3 the *same* 2.5x must
    # result (capacity 3x just admits it); the old code gave 2.5 * 3 = 7.5x.
    result = _run(
        engine,
        _flat(),
        from_target(np.array([1, 1, 1, 0, 0, 0, 0, 0])),
        SizeModel(kind="volatility_target", value=0.5, vol="v", leverage=3.0),
    )
    assert _qty(result) == pytest.approx([250.0])  # 0.5 * 10_000 / (100 * 0.2)
    assert result.trades[0].quantity * 100.0 == pytest.approx(2.5 * _EQUITY)


@pytest.mark.parametrize("engine", _ENGINES)
def test_allocation_sizer_spends_buying_power(engine):
    # all_in with leverage=3 commits the full buying power: 3x equity.
    result = _run(
        engine,
        _flat(),
        from_target(np.array([1, 1, 1, 0, 0, 0, 0, 0])),
        SizeModel(kind="all_in", leverage=3.0),
    )
    assert _qty(result) == pytest.approx([300.0])  # 30_000 / 100


@pytest.mark.parametrize("engine", _ENGINES)
def test_fixed_fraction_scales_with_buying_power(engine):
    # 0.3 of the 3x buying power = 0.9x equity = 90 units at price 100.
    result = _run(
        engine,
        _flat(),
        from_target(np.array([1, 1, 1, 0, 0, 0, 0, 0])),
        SizeModel(kind="fixed_fraction", value=0.3, leverage=3.0),
    )
    assert _qty(result) == pytest.approx([90.0])


# ---------------------------------------------------------------------------
# Requests beyond the buying power: loud on every engine, never a silent clip.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("engine", _ENGINES)
def test_vol_target_beyond_buying_power_is_rejected(engine):
    # value/vol = 0.7/0.2 = 3.5 turns > leverage 3 — cannot be funded.
    with pytest.raises(EngineError):
        _run(
            engine,
            _flat(),
            from_target(np.array([1, 1, 1, 0, 0, 0, 0, 0])),
            SizeModel(kind="volatility_target", value=0.7, vol="v", leverage=3.0),
        )


@pytest.mark.parametrize("engine", _ENGINES)
def test_tiny_vol_is_a_loud_rejection(engine):
    with pytest.raises(EngineError):
        _run(
            engine,
            _flat(),
            from_target(np.array([1, 1, 1, 0, 0, 0, 0, 0])),
            SizeModel(kind="volatility_target", value=0.1, vol="v"),
            vol=1e-9,
        )


@pytest.mark.parametrize("engine", _ENGINES)
def test_leverage_one_within_capacity_is_unchanged(engine):
    # 0.2/0.2 = 1.0x of equity is exactly the capacity at leverage=1.
    result = _run(
        engine,
        _flat(),
        from_target(np.array([1, 1, 1, 0, 0, 0, 0, 0])),
        SizeModel(kind="volatility_target", value=0.2, vol="v"),
    )
    assert _qty(result) == pytest.approx([100.0])


@pytest.mark.parametrize("engine", ["vectorbt", "backtrader"])
def test_cash_account_forces_leverage_one(engine):
    # A cash account cannot be leveraged: leverage=3 is ignored, so all_in = 1x equity.
    # (Nautilus structurally forbids a crypto perpetual on a CASH venue, so it cannot
    # exercise this case; its actor still forces leverage=1 for cash, like the others.)
    result = _run(
        engine,
        _flat(),
        from_target(np.array([1, 1, 1, 0, 0, 0, 0, 0])),
        SizeModel(kind="all_in", leverage=3.0),
        account_type="cash",
    )
    assert _qty(result) == pytest.approx([100.0])  # 10_000 / 100


# ---------------------------------------------------------------------------
# Multi-entry: later entries are funded, so vectorbt does not clip them.
# ---------------------------------------------------------------------------


def test_multi_entry_vol_target_no_silent_clip():
    # With leverage>1 the account's *buying power* grows faster than vectorbt's cash on a
    # profitable path; the second pass must fund each entry so no approved size clips.
    # vectorbt and nautilus must agree on every trade quantity.
    data, signals = _path()
    sizing = SizeModel(kind="volatility_target", value=0.4, vol="v", leverage=3.0)
    vbt = _run("vectorbt", data, signals, sizing, commission=0.001)
    naut = _run("nautilus", data, signals, sizing, commission=0.001)

    assert len(vbt.trades) == len(naut.trades) == 4
    np.testing.assert_allclose(_qty(vbt), _qty(naut), rtol=1e-9)
    # target/vol = 2.0x equity at each entry (equity drifts with PnL, so allow slack); a
    # silent clip at capacity would show as ~3x or ~1x instead.
    for trade in vbt.trades:
        exposure = trade.quantity * trade.entry_price / _EQUITY
        assert 1.7 < exposure < 2.3, exposure


@pytest.mark.parametrize("engine", _ENGINES)
def test_paper_vol_target_matches_backtest_buying_power(engine):
    # The paper path (vbt/backtrader reuse the adapter; nautilus uses the shared helper)
    # must size identically to the backtest: 2.5x equity, not 7.5x.
    import ube.papertrading as paper
    from ube.core.ledger import trades as ledger_trades
    from ube.papertrading.config import PaperConfig

    data = _flat()
    signals = from_target(np.array([1, 1, 1, 0, 0, 0, 0, 0]))
    sizing = SizeModel(kind="volatility_target", value=0.5, vol="v", leverage=3.0)
    base = BacktestConfig(
        instrument=_INSTR,
        risk=RiskConfig(sizing=sizing),
        engine=engine,
        engine_overrides={"starting_balance": _EQUITY},
        cost_model=CostModel(commission=0.0, slippage=0.0),
        signal=SignalConfig(on_opposite_signal="reverse"),
        compute_stats=False,
    )
    cfg = PaperConfig(base=base, engine=engine, starting_balance=_EQUITY)
    state = paper.init(cfg)
    state, _ = paper.step(data, signals, state, cfg, aux_data={"v": np.full(data.n_bars, _VOL)})
    paper_trades = ledger_trades(state.ledger, instruments={_INSTR.symbol: _INSTR})
    assert [float(t.quantity) for t in paper_trades] == pytest.approx([250.0])


def test_size_position_and_core_reject_are_config_errors():
    # The core (non-adapter) contract still raises ConfigError; adapters translate it to
    # the engine-facing EngineError at the run boundary.
    from ube.core.risk import size_with_capacity

    model = SizeModel(kind="volatility_target", value=0.5, vol="v")
    with pytest.raises(ConfigError):
        size_with_capacity(model, equity=10_000.0, leverage=1.0, price=100.0, vol=0.2)
