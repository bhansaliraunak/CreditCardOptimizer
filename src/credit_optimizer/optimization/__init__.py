"""
Optimization Engine Module

Two utility engines coexist here:

LIVE path (used by reasoning/engine.py):
  utility.RetrievalBasedUtilityCalculator  →  utility.UtilityBreakdown (dataclass, .total)
  weights.OptimizationWeights / get_weights()
  constraints.RetrievalBasedConstraintChecker

UNUSED path (used by reasoning/orchestrator.py, which is not wired into cli.py):
  optimizer.OptimizationEngine  →  models.UtilityBreakdown (Pydantic, .total_utility)
  models.TransactionContext / UserProfile / UtilityScore / CardRecommendation

The live UtilityBreakdown is the dataclass in utility.py.
The Pydantic UtilityBreakdown in models.py is only used by the unused OptimizationEngine.
They are NOT interchangeable — both carry a field called `total` (dataclass) vs
`total_utility` (Pydantic), and ranker.py reads `.total`.

Public imports intentionally expose the LIVE types.
"""

# Live path — these are what ranking/ranker.py and reasoning/engine.py consume.
from .utility import UtilityBreakdown, RetrievalBasedUtilityCalculator, RetrievalBasedConstraintChecker
from .weights import OptimizationWeights, get_weights, UserPersona, RiskTolerance

# Unused parallel path — kept for reference; not used by cli.py → engine.py.
# Imported under an explicit alias so they remain importable without polluting
# the primary namespace or silently shadowing the live UtilityBreakdown.
from .models import UtilityBreakdown as _PydanticUtilityBreakdown  # noqa: F401
from .optimizer import OptimizationEngine  # noqa: F401

__all__ = [
    # Live path
    "UtilityBreakdown",
    "RetrievalBasedUtilityCalculator",
    "RetrievalBasedConstraintChecker",
    "OptimizationWeights",
    "get_weights",
    "UserPersona",
    "RiskTolerance",
]

# Made with Bob
