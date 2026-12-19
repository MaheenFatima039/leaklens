"""Glue code: runs every check, scores the result and builds reports."""

from __future__ import annotations

import html
import io
import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

import pandas as pd

from .code_checks import CodeContext, run_code_checks
from .data_checks import (DataProfile, detect_date_columns, group_split_cost, impact_test, near_duplicate_check,
                          run_data_checks, too_good_finding)
from .llm_reviewer import AIReview
from .models import Finding, Severity
from .notebook_parser import CodeCell, notebook_as_text, parse_notebook_bytes


@dataclass
class AnalysisResult:
    findings: list[Finding]
    cells: list[CodeCell]
    target: Optional[str]
    target_source: str
    code_ctx: Optional[CodeContext]
    profile: Optional[DataProfile]
    impact: Optional[dict]
    ai: Optional[AIReview] = None
    resolved: list[Finding] = field(default_factory=list)   # data issues the notebook already handles
    insights: dict = field(default_factory=dict)            # data health, drift, fairness, overfitting, explain
    notebook_name: str = ""
    dataset_name: str = ""
    created: str = field(default_factory=lambda: datetime.now().strftime("%Y-%m-%d %H:%M"))

    # ---------------------------------------------------------------- score
    def active_findings(self) -> list[Finding]:
        """Findings minus those the AI reviewer marked as false positives."""
        if not self.ai or not self.ai.ok:
            return self.findings
        rule_count = len(self.findings) - len(self.ai.additional)
        return [f for i, f in enumerate(self.findings)
                if not (i < rule_count and self.ai.verdicts.get(i, ("",))[0] == "false_positive")]

    @property
    def risk_score(self) -> int:
        return min(100, sum(f.severity.weight for f in self.active_findings()))

    @property
    def verdict(self) -> str:
        s = self.risk_score
        if s >= 40:
            return "High risk: the reported score is probably not trustworthy"
        if s >= 10:
            return "Some risk: fix the issues below before trusting the score"
        if s > 0:
            return "Low risk: only minor things to double-check"
        return "No leakage found by the checks"

    def counts(self) -> dict[str, int]:
        out = {s.value: 0 for s in Severity}
        for f in self.active_findings():
            out[f.severity.value] += 1
        return out

    def summary_text(self) -> str:
        if self.ai and self.ai.ok and self.ai.summary:
            return self.ai.summary
        c = self.counts()
        total = sum(c.values())
        if total:
            parts = [f"LeakLens found {total} possible problem(s): "
                     f"{c['High']} high, {c['Medium']} medium and {c['Low']} low severity."]
        else:
            parts = ["LeakLens found no leakage problems in this notebook."]
        if self.resolved:
            parts.append(f"The dataset itself has {len(self.resolved)} leakage trap(s) (e.g. "
                         f"{self.resolved[0].title.lower()}), but your notebook already handles them.")
        if self.impact and self.impact.get("naive") and self.impact.get("clean"):
            m = next(iter(self.impact["naive"]))
            a, b = self.impact["naive"][m], self.impact["clean"].get(m)
            if b is not None and a - b > 0.01:
                parts.append(f"Impact test on this dataset: a careless setup scores {m} = {a:.3f}, a clean setup "
                             f"{b:.3f}, so about {a - b:.3f} of a careless score would come from leakage.")
            elif b is not None:
                parts.append(f"Impact test: the score barely changes when leaks are removed ({a:.3f} vs {b:.3f}).")
        high = [f.title for f in self.active_findings() if f.severity == Severity.HIGH][:3]
        if high:
            parts.append("Most serious: " + "; ".join(high) + ".")
        return " ".join(parts)

    # ------------------------------------------------------------- exports
    def to_markdown(self) -> str:
        lines = [f"# LeakLens Data Leakage Report", "",
                 f"- **Notebook:** {self.notebook_name or '-'}",
                 f"- **Dataset:** {self.dataset_name or '-'}",
                 f"- **Target column:** {self.target or '-'} ({self.target_source})",
                 f"- **Generated:** {self.created}",
                 f"- **Leakage risk score:** {self.risk_score}/100 ({self.verdict})", "",
                 "## Summary", "", self.summary_text(), ""]
        if self.impact and self.impact.get("naive"):
            lines += ["## Impact test", "",
                      "| Metric | Leaky setup | Clean setup |", "|---|---|---|"]
            for m, v in self.impact["naive"].items():
                cv = self.impact["clean"].get(m)
                lines.append(f"| {m} | {v:.3f} | {cv:.3f} |" if cv is not None else f"| {m} | {v:.3f} | - |")
            lines += ["", f"Clean setup: dropped {', '.join(self.impact['dropped_columns']) or 'nothing'}; "
                          f"removed {self.impact['duplicates_removed']} duplicate rows; {self.impact['split']}.", ""]
        lines += ["## Findings", ""]
        for i, f in enumerate(sorted(self.active_findings(), key=lambda x: x.severity.rank), 1):
            lines += [f"### {i}. {f.severity.icon} [{f.severity.value}] {f.title}",
                      f"*{f.category}{' | ' + f.location if f.location else ''}*", "",
                      f"**What is wrong:** {f.explanation}", "", f"**How to fix:** {f.fix}", ""]
            if f.evidence:
                lines += [f"**Evidence:** `{f.evidence}`", ""]
            if f.fix_code:
                lines += ["```python", f.fix_code, "```", ""]
        lines += insights_markdown(self.insights)
        if self.ai and self.ai.ok and self.ai.fixed_code:
            lines += ["## AI-corrected code", "", "```python", self.ai.fixed_code, "```", ""]
        return "\n".join(lines)

    def to_html(self) -> str:
        import markdown_it  # bundled with streamlit (markdown-it-py)
        body = markdown_it.MarkdownIt("commonmark").enable("table").render(self.to_markdown())
        return f"""<!DOCTYPE html><html><head><meta charset="utf-8">
<title>LeakLens report - {html.escape(self.notebook_name)}</title>
<style>
body{{font-family:Segoe UI,Arial,sans-serif;max-width:900px;margin:40px auto;padding:0 20px;color:#1f2933;line-height:1.55}}
h1{{color:#0b4f6c}} h2{{border-bottom:2px solid #e4e7eb;padding-bottom:4px;margin-top:32px}}
h3{{margin-bottom:2px}} pre{{background:#f5f7fa;padding:12px;border-radius:6px;overflow-x:auto}}
code{{background:#f5f7fa;padding:1px 4px;border-radius:3px}} table{{border-collapse:collapse}}
td,th{{border:1px solid #cbd2d9;padding:6px 14px}}
</style></head><body>{body}</body></html>"""


# --------------------------------------------------------------------------
def read_dataset(data: bytes, filename: str) -> pd.DataFrame:
    name = filename.lower()
    buf = io.BytesIO(data)
    if name.endswith((".xlsx", ".xls")):
        return pd.read_excel(buf)
    if name.endswith(".parquet"):
        return pd.read_parquet(buf)
    if name.endswith(".json"):
        return pd.read_json(buf)
    try:
        return pd.read_csv(buf)
    except UnicodeDecodeError:
        buf.seek(0)
        return pd.read_csv(buf, encoding="latin-1")


def dataset_summary(df: pd.DataFrame, prof: Optional[DataProfile], target: Optional[str]) -> str:
    rows = [f"{len(df):,} rows x {df.shape[1]} columns. Target: {target}. Task: {prof.task if prof else '?'}"]
    for c in df.columns[:60]:
        s = df[c]
        power = ""
        if prof and c in prof.feature_power:
            power = f", single-feature {prof.power_metric}={prof.feature_power[c]:.3f}"
        sample = ", ".join(map(str, s.dropna().unique()[:3]))
        rows.append(f"- {c} ({s.dtype}, {s.isna().mean():.0%} missing, {s.nunique()} unique{power}); e.g. {sample}")
    if prof:
        rows.append(f"Duplicate rows: {prof.duplicate_rows}. Date columns: {prof.date_columns}. "
                    f"ID columns: {prof.id_columns}. Group column: {prof.group_column}.")
    return "\n".join(rows)


def analyze_project(notebook_bytes: bytes, notebook_name: str,
                    df: Optional[pd.DataFrame] = None, dataset_name: str = "",
                    target: Optional[str] = None, run_impact: bool = True) -> AnalysisResult:
    """Run all rule-based checks. (The AI review is added separately so the
    tool keeps working offline / without an API key.)"""
    cells = parse_notebook_bytes(notebook_bytes, notebook_name) if notebook_bytes else []

    has_dates = bool(df is not None and detect_date_columns(df, {target} if target else set()))
    code_findings, ctx = run_code_checks(cells, dataset_has_dates=has_dates, target=target) if cells else ([], None)

    target_source = "chosen by you" if target else ""
    if not target and ctx and ctx.target_guess:
        if df is None or ctx.target_guess in df.columns:
            target, target_source = ctx.target_guess, "detected from the notebook code"
            # re-run so target-specific code rules can use it
            code_findings, ctx = run_code_checks(cells, dataset_has_dates=has_dates, target=target)

    data_findings, prof, impact, resolved = [], None, None, []
    if df is not None and target and target in df.columns:
        data_findings, prof = run_data_checks(df, target)
        if ctx is not None:
            data_findings, resolved = _reconcile(data_findings, ctx)
        else:
            resolved = []
        if run_impact:
            data_findings = _extra_checks(df, target, prof, ctx, data_findings, resolved)
            try:
                impact = impact_test(df, target, prof, data_findings + resolved)
                flagged = {c for f in data_findings + resolved if f.severity != Severity.LOW for c in f.columns}
                tg = too_good_finding(impact, flagged)
                if tg is not None:
                    tg_kept, tg_res = _reconcile([tg], ctx) if ctx is not None and tg.columns else ([tg], [])
                    data_findings += tg_kept
                    resolved += tg_res
            except Exception as exc:          # never let the impact test break the report
                impact = {"naive": {}, "clean": {}, "error": str(exc), "dropped_columns": [],
                          "duplicates_removed": 0, "split": ""}

    insights = {}
    if df is not None and target and target in df.columns and run_impact:
        from .insights import run_insights
        insights = run_insights(df, target, prof, impact)

    findings = sorted(code_findings + data_findings, key=lambda f: (f.severity.rank, f.category))
    return AnalysisResult(findings=findings, cells=cells, target=target, target_source=target_source,
                          code_ctx=ctx, profile=prof, impact=impact, resolved=resolved, insights=insights,
                          notebook_name=notebook_name, dataset_name=dataset_name)


def _extra_checks(df, target, prof, ctx, data_findings: list[Finding], resolved: list[Finding]) -> list[Finding]:
    """Checks that join code and data (survey gaps 1 and 5): a random split that ignores a group
    column is pinned to the notebook line that made the split, with what it costs in score;
    and near-duplicate rows across the split are counted, with an honest re-score."""
    out = list(data_findings)
    try:
        nd, _ = near_duplicate_check(df, target, prof, data_findings + resolved)
        if nd is not None:
            out.append(nd)
    except Exception:
        pass
    grp = next((f for f in out if f.check_id == "group_leakage"), None)
    if grp is not None and ctx is not None and ctx.random_split_at:
        cell, line, code = ctx.random_split_at
        g = prof.group_column
        grp.category = "Code + data"
        grp.cell, grp.line = cell, line
        ent = re.sub(r"[_ ]?(id|ids|key|code|no|number)$", "", g, flags=re.I).replace("_", " ").strip() or "group"
        grp.title = f"The split ignores `{g}`: the same {ent}s appear in both train and test"
        grp.explanation += (f" The notebook splits rows at random on this line instead of keeping each `{g}` "
                            f"on one side.")
        grp.evidence = code
        cost = None
        if not prof.date_columns:            # with dates, a time split (separate finding) is the right fix
            try:
                cost = group_split_cost(df, target, prof, data_findings + resolved)
            except Exception:
                cost = None
        if cost and cost["grouped"] == cost["grouped"]:
            drop = cost["random"] - cost["grouped"]
            grp.explanation += (f" Measured on this data with a leak-free model: {cost['metric']} {cost['random']:.3f} "
                                f"with a random split vs {cost['grouped']:.3f} when whole groups are held out "
                                f"({drop:+.3f}{' : the random split overstates the score' if drop > 0.01 else ''}).")
            grp.evidence = f"{code}   |   {cost['metric']}: random split {cost['random']:.3f} vs group split {cost['grouped']:.3f}"
        grp.fix_code = ("from sklearn.model_selection import GroupShuffleSplit\n\n"
                        "gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)\n"
                        f"train_idx, test_idx = next(gss.split(X, y, groups=df['{g}']))\n"
                        "X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]\n"
                        "y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]\n\n"
                        "# for cross-validation: GroupKFold(n_splits=5) with groups=df['" + g + "']")
    return out


def _reconcile(data_findings: list[Finding], ctx: CodeContext) -> tuple[list[Finding], list[Finding]]:
    """A problem in the raw dataset is harmless if the notebook already deals with it
    (e.g. it drops the leaky column, removes duplicates before splitting, or uses a
    group / time-based split). Those findings are moved to a 'resolved' list."""
    dropped = set(ctx.dropped_columns)
    safe_split = ctx.group_split_used or (ctx.has_split and not ctx.random_split_used and not ctx.random_cv_used)
    keep, resolved = [], []
    for f in data_findings:
        handled = False
        if f.check_id in ("near_copy_of_target", "missingness_leak", "id_column", "suspicious_name",
                          "target_name_in_feature",
                          "too_good_to_be_true"):
            handled = bool(f.columns) and all(c in dropped for c in f.columns)
        elif f.check_id == "duplicate_rows":
            handled = ctx.drops_duplicates_early
        elif f.check_id == "group_leakage":
            handled = safe_split or bool(f.columns and f.columns[0] in dropped and safe_split)
        (resolved if handled else keep).append(f)
    return keep, resolved


def _is_duplicate(ai: Finding, existing: list[Finding]) -> bool:
    """True if an AI finding only repeats a problem the rule checks already reported
    (same column, or the same rule at the same notebook line)."""
    flagged = {c.lower() for f in existing for c in f.columns}
    ai_cols = {c.lower() for c in ai.columns}
    title = ai.title.lower()
    if ai_cols & flagged or any(c and c in title for c in flagged):
        return True
    for f in existing:
        if f.cell is not None and f.cell == ai.cell and f.line == ai.line and f.category == "Code":
            words = set(re.findall(r"[a-z_]{5,}", f.title.lower()))
            if words & set(re.findall(r"[a-z_]{5,}", title)):
                return True
    return False


def attach_ai_review(result: AnalysisResult, review: AIReview) -> None:
    result.ai = review
    if review.ok:
        existing = result.findings + result.resolved
        review.additional = [f for f in review.additional if not _is_duplicate(f, existing)]
        result.findings = result.findings + review.additional


def ai_inputs(result: AnalysisResult, df: Optional[pd.DataFrame]) -> tuple[str, str]:
    nb_text = notebook_as_text(result.cells) if result.cells else "(no notebook uploaded)"
    ds = dataset_summary(df, result.profile, result.target) if df is not None else "(no dataset uploaded)"
    return nb_text, ds


def insights_markdown(ins: dict) -> list[str]:
    """Report sections for the model checks."""
    if not ins:
        return []
    out = ["## Model checks", ""]
    h = ins.get("health") or {}
    if "score" in h:
        out += [f"### Data health: {h['score']}/100", ""]
        out += [f"- **{i['level']}:** {i['title']}. {i['detail']}" for i in h["issues"]] or ["- No data quality issues found."]
        out.append("")
    d = ins.get("drift") or {}
    if d.get("auc") is not None:
        out += [f"### Drift (old vs new rows by {d['by']})", "",
                f"A model separates older from newer rows with ROC AUC = {d['auc']:.3f} ({d['level']} drift). "
                f"Most-changed columns: {', '.join(t['column'] for t in d['top'][:3])}.", ""]
    f = ins.get("fairness") or {}
    if f.get("columns"):
        out += ["### Fairness", ""]
        for c in f["columns"]:
            out.append(f"- **{c['column']}**: " + (" ".join(c["flags"]) if c["flags"] else "no large differences between groups."))
        out.append("")
    elif f.get("note"):
        out += ["### Fairness", "", f["note"], ""]
    o = ins.get("overfitting") or {}
    if "train" in o:
        out += ["### Overfitting (reference model)", "",
                f"{o['metric']}: training {o['train']:.3f}, test {o['test']:.3f}, gap {o['gap']:.3f} ({o['level']}).", ""]
    e = ins.get("explain") or {}
    if e.get("features"):
        out += [f"### What drives the predictions ({e['method']})", ""]
        out += [f"{k + 1}. `{x['feature']}` ({x['mean_abs']:.3f})" for k, x in enumerate(e["features"][:8])]
        out.append("")
    return out


def audit_context(result: "AnalysisResult", df: Optional[pd.DataFrame]) -> str:
    """Everything the chat assistant needs to know about this audit, as text."""
    nb_text, ds = ai_inputs(result, df)
    parts = [f"Notebook: {result.notebook_name}  Dataset: {result.dataset_name}  Target: {result.target}",
             f"Leakage risk: {result.risk_score}/100 ({result.verdict})", "", "FINDINGS:"]
    for f in result.active_findings():
        parts.append(f"- [{f.severity.value}] {f.title} ({f.location or f.category}). {f.explanation} Fix: {f.fix}")
    if result.resolved:
        parts.append("Already handled by the notebook: " + "; ".join(f.title for f in result.resolved))
    if result.impact and result.impact.get("naive"):
        parts.append(f"Impact test: careless {result.impact['naive']} vs leaks removed {result.impact['clean']} "
                     f"({result.impact['split']}).")
    parts += [""] + insights_markdown(result.insights)
    parts += ["", "DATASET SUMMARY:", ds, "", "NOTEBOOK CODE:", nb_text[:14000]]
    return "\n".join(parts)
