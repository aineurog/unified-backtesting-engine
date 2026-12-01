"""Paper trading must re-arm an entry after a *risk* exit, exactly like the backtest.

A condition-style strategy emits an entry **pulse** (``long_entry=True``) on each bar it
wants to be long; a risk exit (here a one-bar ``TimeExit``) closes the trade a bar later.
The backtest re-enters on the next pulse because the engine tracks the real position.
This suite pins that the window-replay paper backends (vectorbt, backtrader) reproduce it:
the §9.3 policy encoder used to keep a static ``sim_side`` tally that never saw the
engine's risk exits, so every pulse after the first read as "already long" and the whole
run collapsed to a single trade. The fix passes same-direction entries through and lets the
engine open-if-flat / ignore-if-long, which is also why the event-driven nautilus paper
actor was already correct.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import ube
from ube.core.config import BacktestConfig, SignalConfig
from ube.core.data import MarketData
from ube.core.instrument import Instrument
from ube.core.ledger import trades
from ube.core.risk import TimeExit
from ube.core.risk.exits import RiskConfig
from ube.core.signals import Signals
from ube.papertrading import init, step
from ube.papertrading.config import PaperConfig

ENGINES = ["vectorbt", "backtrader", "nautilus"]

#: A sawtooth so a one-bar time exit closes each pulse's trade a bar after entry.
_PX = np.array(
    [100, 102, 104, 106, 103, 100, 102, 104, 106, 103, 100, 102, 104, 106, 103, 100],
    dtype=float,
)
_PULSE_BARS = (0, 3, 6, 9, 12)


def _md() -> MarketData:
    idx = pd.date_range("2024-01-01", periods=_PX.size, freq="h", tz="UTC")
    return MarketData(
        open=_PX,
        high=_PX + 0.5,
        low=_PX - 0.5,
        close=_PX,
        volume=np.full(_PX.size, 10.0),
        index=idx,
    )


def _pulse_signals() -> Signals:
    n = _PX.size
    long_entry = np.zeros(n, dtype=bool)
    long_entry[list(_PULSE_BARS)] = True
    zeros = np.zeros(n, dtype=bool)
    return Signals(
        long_entry=long_entry,
        long_exit=zeros,
        short_entry=zeros,
        short_exit=zeros,
    )


def _instrument() -> Instrument:
    return Instrument("X", "crypto_spot", calendar="24/7", settlement_currency="USD")


def _backtest_trades(engine: str) -> int:
    cfg = BacktestConfig(
        instrument=_instrument(),
        engine=engine,
        risk=RiskConfig(exit=(TimeExit(bars=1),)),
        engine_overrides={"starting_balance": 100_000.0},
    )
    result = ube.run(_md(), _pulse_signals(), cfg, log_path=f"/tmp/rearm_{engine}.db")
    assert result is not None
    return len(result.trades)


def _paper_trades(engine: str) -> int:
    bc = BacktestConfig(
        instrument=_instrument(),
        signal=SignalConfig(on_opposite_signal="reverse"),
        risk=RiskConfig(exit=(TimeExit(bars=1),)),
    )
    cfg = PaperConfig(base=bc, engine=engine, starting_balance=100_000.0)
    state = init(cfg)
    step(_md(), _pulse_signals(), state, cfg)
    return len(trades(state.ledger, instruments={"X": _instrument()}))


@pytest.mark.parametrize("engine", ENGINES)
def test_paper_reenters_after_risk_exit_like_backtest(engine: str) -> None:
    if engine == "nautilus":
        pytest.importorskip("nautilus_trader")
    backtest = _backtest_trades(engine)
    paper = _paper_trades(engine)
    # One trade per pulse: the risk exit frees the slot and the next pulse re-enters.
    assert backtest == len(_PULSE_BARS), f"{engine} backtest did not re-enter per pulse"
    assert paper == backtest, f"{engine} paper did not re-arm like the backtest"
