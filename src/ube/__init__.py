"""Unified Backtesting Engine — one interface and one output across engines.

The package exposes its user-facing surface at the top level so a typical run needs only
``import ube`` (§7.1): the orchestrator (:func:`ube.run`), the engine registry, and the
core types/functions needed to compose a :class:`~ube.core.config.BacktestConfig`
(instrument, data, signals, risk/exits, cost, benchmark) and build its signals.
"""

import sys

from ube import stats
from ube.adapters import (
    AUTO_ENGINE_ORDER,
    EngineAdapter,
    get_engine,
    register_engine,
    registered_engines,
    resolve_engine_name,
)
from ube.core import signals as signals
from ube.core.benchmark import BenchmarkConfig
from ube.core.config import (
    EXECUTION_TIMINGS,
    BacktestConfig,
    ExecutionTiming,
    SignalConfig,
)
from ube.core.cost import CostModel
from ube.core.data import MarketData
from ube.core.instrument import Instrument
from ube.core.portfolio import (
    AllocationPolicy,
    EqualWeight,
    FixedWeight,
    PortfolioConfig,
    size_portfolio_entry,
)
from ube.core.risk import (
    ATRStop,
    ATRTakeProfit,
    ChandelierExit,
    Exit,
    RiskConfig,
    RiskRewardTP,
    SizeModel,
    StopLoss,
    TakeProfit,
    TimeExit,
    TrailingStop,
)
from ube.core.signals import Signals, from_callable, from_target
from ube.run import ensure_builtin_engines_registered, run

# Re-export the signals submodule itself (§6.2: ``ube.signals.from_target(...)``), not just
# its members, so both ``ube.from_target(...)`` and ``ube.signals.from_target(...)`` work.
# Register it in sys.modules so ``import ube.signals`` also resolves (it lives at
# ``ube.core.signals``; there is no ``ube/signals.py`` shim to import).
sys.modules["ube.signals"] = signals

# Paper trading (§9): ``ube.paper.init / step / run_auto``. The package only imports
# ``core`` (never the nautilus backend) so importing ``ube`` never requires nautilus.
from ube import papertrading as paper  # noqa: E402

sys.modules["ube.paper"] = paper

__version__ = "0.7.10"

__all__ = [
    "AUTO_ENGINE_ORDER",
    "ATRStop",
    "ATRTakeProfit",
    "AllocationPolicy",
    "BacktestConfig",
    "BenchmarkConfig",
    "ChandelierExit",
    "CostModel",
    "EXECUTION_TIMINGS",
    "EngineAdapter",
    "ExecutionTiming",
    "EqualWeight",
    "Exit",
    "FixedWeight",
    "Instrument",
    "MarketData",
    "PortfolioConfig",
    "RiskConfig",
    "RiskRewardTP",
    "SignalConfig",
    "Signals",
    "SizeModel",
    "StopLoss",
    "TakeProfit",
    "TimeExit",
    "TrailingStop",
    "__version__",
    "ensure_builtin_engines_registered",
    "from_callable",
    "from_target",
    "get_engine",
    "paper",
    "register_engine",
    "registered_engines",
    "resolve_engine_name",
    "run",
    "signals",
    "size_portfolio_entry",
    "stats",
]
