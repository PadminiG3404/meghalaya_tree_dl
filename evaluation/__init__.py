"""evaluation package — metrics and statistical testing utilities."""

from evaluation.metrics import (
    ClassificationMetrics,
    RegressionMetrics,
    MultiTaskMetrics,
)
from evaluation.statistical_tests import (
    McnemarTest,
    WilcoxonTest,
    BootstrapCI,
)

__all__ = [
    "ClassificationMetrics",
    "RegressionMetrics",
    "MultiTaskMetrics",
    "McnemarTest",
    "WilcoxonTest",
    "BootstrapCI",
]
