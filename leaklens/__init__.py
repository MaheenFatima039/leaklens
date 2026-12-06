"""LeakLens: an AI-assisted data leakage detector for machine learning projects.

It reads a Jupyter notebook (or .py script) and its dataset, finds mistakes
that let a model "see the answers" during training, measures how much those
mistakes inflate the score, and explains each problem with a suggested fix.
"""

from .models import Finding, Severity
from .analyzer import analyze_project, AnalysisResult

__version__ = "1.0.0"
__all__ = ["Finding", "Severity", "analyze_project", "AnalysisResult", "__version__"]
