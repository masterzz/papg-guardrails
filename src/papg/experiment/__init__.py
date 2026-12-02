"""Dataset construction, training, calibration and evaluation."""

from .dataset import Dataset, Sample, collect_reference_samples, make_cases, split_by_case
from .evaluate import SuiteResult, build_guardrails, run_suite
from .metrics import markdown_table, per_fault, summarize
from .training import TrainedArtifacts, TrainingConfig, train_artifacts

__all__ = [
    "Dataset",
    "Sample",
    "SuiteResult",
    "TrainedArtifacts",
    "TrainingConfig",
    "build_guardrails",
    "collect_reference_samples",
    "make_cases",
    "markdown_table",
    "per_fault",
    "run_suite",
    "split_by_case",
    "summarize",
    "train_artifacts",
]
