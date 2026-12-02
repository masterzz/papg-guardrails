"""PAPG: Process-Aware Risk-Graded Guardrails for LLM Agents.

Reference implementation accompanying the manuscript:

    "Process-Aware Risk-Graded Guardrails for LLM Agents: From Internal-Control
     Constraints to Model-Agnostic Warning and Workload Guarantees"

The package has zero mandatory third-party dependencies (Python >= 3.10) and
implements the three-tier LTLf/Declare deterministic shield, prefix risk scoring,
the trajectory-level model-agnostic GuaranteeLayer (binned Clopper-Pearson bounds,
continuous-score conformal risk control, decoupled/LTT workload control, and
online ACI), two-step non-monotonic efficacy-aware pruning, and the Lead-to-Cash,
live LLM, and BPIC 2012/2017 evaluation suites.
"""

from .constraints import ConstraintSet, Parameters, default_constraints
from .guardrail import Decision, NoGuardrail, PAPGGuardrail, ReactiveGuardrail
from .monitor import MonitoringState
from .policy import Intervention, Policy, Thresholds

__all__ = [
    "ConstraintSet",
    "Decision",
    "Intervention",
    "MonitoringState",
    "NoGuardrail",
    "PAPGGuardrail",
    "Parameters",
    "Policy",
    "ReactiveGuardrail",
    "Thresholds",
    "default_constraints",
]

__version__ = "1.0.0"
