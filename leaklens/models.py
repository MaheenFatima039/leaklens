"""Shared data structures used by every checker."""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from enum import Enum
from typing import Optional


class Severity(str, Enum):
    HIGH = "High"
    MEDIUM = "Medium"
    LOW = "Low"

    @property
    def weight(self) -> int:
        return {"High": 30, "Medium": 12, "Low": 4}[self.value]

    @property
    def rank(self) -> int:
        return {"High": 0, "Medium": 1, "Low": 2}[self.value]

    @property
    def icon(self) -> str:
        return {"High": "🔴", "Medium": "🟠", "Low": "🟡"}[self.value]


@dataclass
class Finding:
    """One detected (or suspected) leakage problem."""

    check_id: str                 # machine id, e.g. "preprocess_before_split"
    title: str                    # short human title
    severity: Severity
    category: str                 # "Code" | "Data" | "AI review"
    explanation: str              # plain-language explanation
    fix: str                      # plain-language fix
    evidence: str = ""            # what we saw (code line, statistic ...)
    fix_code: str = ""            # example corrected code
    cell: Optional[int] = None    # notebook cell number (1-based), if any
    line: Optional[int] = None    # line inside that cell (1-based), if any
    columns: list[str] = field(default_factory=list)  # dataset columns involved
    source: str = "rules"         # "rules" or "llm"

    @property
    def location(self) -> str:
        if self.cell is not None and self.line is not None:
            return f"Cell {self.cell}, line {self.line}"
        if self.cell is not None:
            return f"Cell {self.cell}"
        if self.columns:
            return "Column(s): " + ", ".join(self.columns)
        return ""

    def to_dict(self) -> dict:
        d = asdict(self)
        d["severity"] = self.severity.value
        d["location"] = self.location
        return d
