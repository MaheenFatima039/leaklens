"""Checks that look at the dataset itself, plus the 'impact test' that measures
how much the leakage inflates the model's score."""

from __future__ import annotations

import re
import warnings
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import accuracy_score, r2_score, roc_auc_score
from sklearn.model_selection import (GroupShuffleSplit, KFold, StratifiedKFold,
                                     cross_val_score, train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from .models import Finding, Severity

warnings.filterwarnings("ignore", category=UserWarning)

MAX_ROWS = 20000
ID_NAME = re.compile(r"(^id$|_id$|^id_|uuid|guid|^index$|^unnamed|row_?num|serial)", re.I)
ENTITY_NAME = re.compile(r"(customer|client|user|patient|account|member|person|employee|"
                         r"student|device|store|subject|driver|household|borrower)", re.I)
POST_OUTCOME_TOKENS = {
    "after", "post", "outcome", "result", "final", "resolved", "closed", "settled",
    "settlement", "recovery", "recovered", "refund", "refunded", "chargeoff",
    "collection", "collections", "late", "overdue", "cancelled", "canceled",
    "terminated", "churned", "writeoff", "penalty", "default",
}


@dataclass
class DataProfile:
    n_rows: int = 0
    n_cols: int = 0
    task: str = "classification"            # or "regression"
    target: Optional[str] = None
    date_columns: list[str] = field(default_factory=list)
    id_columns: list[str] = field(default_factory=list)
    group_column: Optional[str] = None
    duplicate_rows: int = 0
    feature_power: dict[str, float] = field(default_factory=dict)   # single-feature score
    power_metric: str = "ROC AUC"
    baseline: float = 0.5


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def _datetime_to_float(s: pd.Series) -> np.ndarray:
    """Datetimes -> float nanoseconds, NaT -> NaN (works on pandas 2 and 3)."""
    v = s.dt.tz_localize(None) if getattr(s.dt, "tz", None) is not None else s
    out = v.to_numpy(dtype="datetime64[ns]").astype("int64").astype(float)
    out[s.isna().to_numpy()] = np.nan
    return out


def _is_text(s: pd.Series) -> bool:
    """True for object / string columns (pandas 2 and 3)."""
    return pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s)


def detect_task(y: pd.Series) -> str:
    if pd.api.types.is_bool_dtype(y) or _is_text(y) or str(y.dtype) == "category":
        return "classification"
    n = y.nunique(dropna=True)
    if n <= 15 and np.allclose(y.dropna() % 1, 0):
        return "classification"
    return "regression"


def detect_date_columns(df: pd.DataFrame, exclude: set[str]) -> list[str]:
    dates = []
    for c in df.columns:
        if c in exclude:
            continue
        s = df[c]
        if pd.api.types.is_datetime64_any_dtype(s):
            dates.append(c)
            continue
        if _is_text(s):
            sample = s.dropna().astype(str).head(200)
            if len(sample) == 0 or not sample.str.contains(r"\d{1,4}[-/.]\d{1,2}[-/.]\d{1,4}").mean() > 0.9:
                continue
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                parsed = pd.to_datetime(sample, errors="coerce")
            if parsed.notna().mean() > 0.9:
                dates.append(c)
    return dates


def _encode_column(s: pd.Series) -> np.ndarray:
    if pd.api.types.is_datetime64_any_dtype(s):
        return np.nan_to_num(_datetime_to_float(s), nan=-1e18).reshape(-1, 1)
    if pd.api.types.is_bool_dtype(s):
        return s.astype(float).fillna(-1).to_numpy().reshape(-1, 1)
    if pd.api.types.is_numeric_dtype(s):
        return s.astype(float).fillna(-1e18).to_numpy().reshape(-1, 1)
    codes = s.astype("category").cat.codes.astype(float)
    return codes.to_numpy().reshape(-1, 1)


def _single_feature_score(x: np.ndarray, y: np.ndarray, task: str, binary: bool) -> float:
    try:
        if task == "classification":
            model = DecisionTreeClassifier(max_depth=4, min_samples_leaf=20, random_state=0)
            cv = StratifiedKFold(3, shuffle=True, random_state=0)
            scoring = "roc_auc" if binary else "balanced_accuracy"
        else:
            model = DecisionTreeRegressor(max_depth=4, min_samples_leaf=20, random_state=0)
            cv = KFold(3, shuffle=True, random_state=0)
            scoring = "r2"
        return float(np.nanmean(cross_val_score(model, x, y, cv=cv, scoring=scoring)))
    except Exception:
        return float("nan")


def _prepare_xy(df: pd.DataFrame, target: str):
    data = df[df[target].notna()]
    if len(data) > MAX_ROWS:
        data = data.sample(MAX_ROWS, random_state=0)
    y_raw = data[target]
    task = detect_task(y_raw)
    if task == "classification":
        y = y_raw.astype("category").cat.codes.to_numpy()
    else:
        y = y_raw.astype(float).to_numpy()
    return data, y, task


# --------------------------------------------------------------------------
# main data checks
# --------------------------------------------------------------------------
def run_data_checks(df: pd.DataFrame, target: str) -> tuple[list[Finding], DataProfile]:
    if target not in df.columns:
        raise ValueError(f"Target column '{target}' is not in the dataset.")

    findings: list[Finding] = []
    prof = DataProfile(n_rows=len(df), n_cols=df.shape[1], target=target)
    data, y, task = _prepare_xy(df, target)
    prof.task = task
    binary = task == "classification" and len(np.unique(y)) == 2
    prof.power_metric = "ROC AUC" if binary else ("Balanced accuracy" if task == "classification" else "R²")
    if task == "classification":
        prof.baseline = 0.5 if binary else 1.0 / max(len(np.unique(y)), 1)
    else:
        prof.baseline = 0.0
    features = [c for c in df.columns if c != target]
    prof.date_columns = detect_date_columns(df, {target})

    # ---------------- ID-like and group columns --------------------------
    dedup = df.drop_duplicates()
    for c in features:
        s = dedup[c]
        uniq = s.nunique(dropna=True) / max(len(s), 1)
        int_like = pd.api.types.is_integer_dtype(s) or _is_text(s)
        if ID_NAME.search(str(c)) or (int_like and uniq > 0.98 and c not in prof.date_columns
                                      and (_is_text(s) or s.is_monotonic_increasing)):
            if uniq > (0.9 if ID_NAME.search(str(c)) else 0.98):
                prof.id_columns.append(c)
            elif 0.0005 < uniq < 0.9 and (ENTITY_NAME.search(str(c)) or ID_NAME.search(str(c))):
                prof.group_column = prof.group_column or c

    # ---------------- single-feature predictive power --------------------
    hi_cut, mid_cut = ((0.97, 0.90) if binary else
                       (0.95, 0.85) if task == "classification" else (0.95, 0.85))
    for c in features:
        x = _encode_column(data[c])
        score = _single_feature_score(x, y, task, binary)
        prof.feature_power[c] = score
        if np.isnan(score):
            continue
        if c in prof.id_columns and score < mid_cut:
            continue
        if score >= mid_cut:
            sev = Severity.HIGH if score >= hi_cut else Severity.MEDIUM
            findings.append(Finding(
                check_id="near_copy_of_target", category="Data", severity=sev,
                title=(f"`{c}` almost perfectly predicts the target on its own" if sev == Severity.HIGH
                       else f"`{c}` is suspiciously strong on its own"),
                explanation=(f"Using ONLY the column `{c}`, a tiny decision tree already reaches "
                             f"{prof.power_metric} = {score:.3f} (a random guess gives about {prof.baseline:.2f}). "
                             f"Real-world features are rarely this powerful. Usually it means the column was recorded "
                             f"after the outcome happened, or was calculated from the target, so it will not be "
                             f"available (or will not behave like this) when you make real predictions."),
                fix=(f"Ask: 'Would I know `{c}` at the moment I make the prediction?' If not, drop it. "
                     f"If it is genuinely available, keep it but double-check how it was created."),
                evidence=f"Single-feature {prof.power_metric}: {score:.3f}",
                fix_code=f"X = X.drop(columns=['{c}'])",
                columns=[c]))

    # ---------------- missing values that reveal the target --------------
    for c in features:
        miss = data[c].isna()
        rate = miss.mean()
        if rate < 0.01 or rate > 0.99:
            continue
        ind = miss.astype(int).to_numpy()
        if binary:
            try:
                auc = roc_auc_score(y, ind)
            except ValueError:
                continue
            strength = abs(auc - 0.5) * 2         # 0 = useless, 1 = perfect
            shown = f"ROC AUC of 'is {c} missing?' = {max(auc, 1 - auc):.3f}"
        else:
            sc = _single_feature_score(ind.reshape(-1, 1), y, task, binary)
            strength = (sc - prof.baseline) / max(1 - prof.baseline, 1e-9)
            shown = f"'is {c} missing?' alone scores {sc:.3f}"
        if strength >= 0.6:
            findings.append(Finding(
                check_id="missingness_leak", category="Data",
                severity=Severity.HIGH if strength >= 0.8 else Severity.MEDIUM,
                title=f"Whether `{c}` is empty or not gives away the answer",
                explanation=(f"`{c}` is missing in {rate:.0%} of rows, and the pattern of WHICH rows are missing is "
                             f"strongly linked to the target. This often happens when a field is only filled in after "
                             f"the outcome (e.g. a 'recovery amount' that only exists for loans that defaulted)."),
                fix=f"Find out why `{c}` is missing. If it is filled in only after the outcome, remove the column.",
                evidence=shown, fix_code=f"X = X.drop(columns=['{c}'])", columns=[c]))

    # ---------------- duplicate rows ------------------------------------
    dup_cols = [c for c in df.columns if c not in prof.id_columns]
    dups = int(df.duplicated(subset=dup_cols).sum())
    prof.duplicate_rows = dups
    if dups > 0 and dups / len(df) >= 0.005:
        # simulate a random 80/20 split: how many test rows have a twin in train?
        keys = pd.util.hash_pandas_object(df[dup_cols], index=False)
        idx_tr, idx_te = train_test_split(np.arange(len(df)), test_size=0.2, random_state=42)
        twins = keys.iloc[idx_te].isin(set(keys.iloc[idx_tr])).mean()
        findings.append(Finding(
            check_id="duplicate_rows", category="Data",
            severity=Severity.HIGH if twins >= 0.05 else Severity.MEDIUM,
            title=f"{dups:,} duplicate rows ({dups / len(df):.1%} of the data)",
            explanation=(f"Identical rows appear more than once. After a random split, about {twins:.1%} of the test "
                         f"rows have an exact copy in the training set, so the model is partly tested on answers it "
                         f"has already memorised."),
            fix="Remove duplicates BEFORE splitting the data.",
            evidence=f"{dups:,} duplicated rows; {twins:.1%} of test rows have a twin in train (simulated 80/20 split)",
            fix_code="df = df.drop_duplicates()\n# then split", columns=[]))

    # ---------------- same entity in train and test ---------------------
    if prof.group_column:
        g = df[prof.group_column]
        rows_per = len(df) / max(g.nunique(), 1)
        idx_tr, idx_te = train_test_split(np.arange(len(df)), test_size=0.2, random_state=42)
        shared = g.iloc[idx_te].isin(set(g.iloc[idx_tr])).mean()
        if shared >= 0.1:
            findings.append(Finding(
                check_id="group_leakage", category="Data", severity=Severity.MEDIUM,
                title=f"The same `{prof.group_column}` appears in both train and test",
                explanation=(f"Each `{prof.group_column}` has about {rows_per:.1f} rows. With a random split, "
                             f"{shared:.0%} of test rows belong to someone who is also in the training set. The model "
                             f"can learn to recognise the person instead of learning general patterns, so it will look "
                             f"better than it really is on brand-new people."),
                fix=f"Split by `{prof.group_column}` so each one is only in train OR test (`GroupShuffleSplit` / `GroupKFold`).",
                evidence=f"{shared:.0%} of test rows share a {prof.group_column} with training rows",
                fix_code=("from sklearn.model_selection import GroupShuffleSplit\n\n"
                          "gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)\n"
                          f"train_idx, test_idx = next(gss.split(X, y, groups=df['{prof.group_column}']))"),
                columns=[prof.group_column]))

    # ---------------- unique ID columns used as features ----------------
    flagged = {c for f in findings for c in f.columns}
    for c in prof.id_columns:
        if c in flagged:
            continue
        findings.append(Finding(
            check_id="id_column", category="Data", severity=Severity.LOW,
            title=f"`{c}` looks like a row ID",
            explanation=(f"`{c}` is different for (almost) every row. IDs carry no real meaning, but if they were "
                         f"assigned in time order or by batch they can secretly correlate with the target."),
            fix=f"Remove `{c}` from the features.", fix_code=f"X = X.drop(columns=['{c}'])", columns=[c]))

    # ---------------- feature names that contain the target's name --------
    flagged = {c for f in findings for c in f.columns}
    tname = str(target).lower()
    if len(tname) >= 3:
        for c in features:
            if c in flagged or str(c).lower() == tname:
                continue
            if tname in str(c).lower():
                findings.append(Finding(
                    check_id="target_name_in_feature", category="Data", severity=Severity.MEDIUM,
                    title=f"`{c}` has the target's name in it",
                    explanation=(f"The column name contains `{target}`, which suggests it was calculated FROM the "
                                 f"target (e.g. `price_per_sqft` from `price`). Even if it is weak on its own, combined "
                                 f"with other columns it can give the answer back to the model."),
                    fix=f"Check how `{c}` is computed. If it uses `{target}`, remove it.",
                    evidence=f"Single-feature {prof.power_metric}: {prof.feature_power.get(c, float('nan')):.3f}",
                    fix_code=f"X = X.drop(columns=['{c}'])", columns=[c]))

    # ---------------- names that sound like 'after the outcome' ---------
    flagged = {c for f in findings for c in f.columns}
    for c in features:
        if c in flagged:
            continue
        tokens = set(re.split(r"[^a-z]+", str(c).lower()))
        hit = tokens & POST_OUTCOME_TOKENS
        if hit:
            findings.append(Finding(
                check_id="suspicious_name", category="Data", severity=Severity.LOW,
                title=f"`{c}` might be recorded after the outcome",
                explanation=(f"The name contains '{sorted(hit)[0]}', which often describes something that happens "
                             f"after the event you are predicting. Its statistics do not look alarming, so this is "
                             f"just a reminder to check."),
                fix=f"Confirm that `{c}` is known at prediction time.", columns=[c]))

    return findings, prof


# --------------------------------------------------------------------------
# impact test
# --------------------------------------------------------------------------
def _model(task: str, cat_idx: list[int]):
    pre = ColumnTransformer(
        [("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1,
                                encoded_missing_value=-1), cat_idx)],
        remainder="passthrough")
    est = (HistGradientBoostingClassifier(random_state=0, max_iter=200) if task == "classification"
           else HistGradientBoostingRegressor(random_state=0, max_iter=200))
    return Pipeline([("pre", pre), ("model", est)])


def _to_features(X: pd.DataFrame) -> tuple[pd.DataFrame, list[int]]:
    X = X.copy()
    cat_idx = []
    for i, c in enumerate(X.columns):
        s = X[c]
        if pd.api.types.is_datetime64_any_dtype(s):
            X[c] = _datetime_to_float(s)
        elif pd.api.types.is_bool_dtype(s):
            X[c] = s.astype(float)
        elif not pd.api.types.is_numeric_dtype(s):
            X[c] = s.astype(str).where(s.notna(), np.nan)
            cat_idx.append(i)
    return X, cat_idx


def _evaluate(task, X_tr, X_te, y_tr, y_te, return_model: bool = False):
    X_all, cat_idx = _to_features(pd.concat([X_tr, X_te]))
    X_tr2, X_te2 = X_all.iloc[:len(X_tr)], X_all.iloc[len(X_tr):]
    model = _model(task, cat_idx)
    model.fit(X_tr2, y_tr)
    pred = model.predict(X_te2)
    out = {}
    if task == "classification":
        out["Accuracy"] = accuracy_score(y_te, pred)
        if len(np.unique(y_tr)) == 2 and len(np.unique(y_te)) == 2:
            out["ROC AUC"] = roc_auc_score(y_te, model.predict_proba(X_te2)[:, 1])
    else:
        out["R²"] = r2_score(y_te, pred)
    if return_model:
        return out, model, X_te2, X_tr2
    return out


def _too_good_suspects(task, model, X_te, y_te, main_metric: str, exclude: set) -> list[tuple[str, float]]:
    """When the leaky model is almost perfect, find which columns it leans on (permutation importance).
    This catches leaks that only work in COMBINATION with other columns (e.g. price_per_sqft + sqft -> price)."""
    from sklearn.inspection import permutation_importance
    scoring = {"ROC AUC": "roc_auc", "Accuracy": "accuracy", "R²": "r2"}[main_metric]
    imp = permutation_importance(model, X_te, y_te, n_repeats=3, random_state=0, scoring=scoring)
    scores = pd.Series(imp.importances_mean, index=X_te.columns).sort_values(ascending=False)
    if scores.empty or scores.iloc[0] < 0.05:
        return []
    top = scores[(scores >= 0.5 * scores.iloc[0]) & (scores >= 0.05)].head(3)
    return [(c, float(v)) for c, v in top.items() if c not in exclude]


def impact_test(df: pd.DataFrame, target: str, prof: DataProfile, findings: list[Finding]) -> dict:
    """Train the same model twice:
    * 'naive'  - like a leaky notebook: all columns, duplicates kept, random split
    * 'clean'  - leaky columns removed, duplicates removed, safe split
    and report both scores. The gap shows how much the leakage inflated the result."""
    data = df[df[target].notna()].copy()
    for c in prof.date_columns:
        if not pd.api.types.is_datetime64_any_dtype(data[c]):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                data[c] = pd.to_datetime(data[c], errors="coerce")
    if len(data) > MAX_ROWS:
        data = data.sample(MAX_ROWS, random_state=0)

    task = prof.task
    y_all = data[target].astype(str) if task == "classification" else data[target].astype(float)

    # ---- naive -----------------------------------------------------------
    X = data.drop(columns=[target])
    strat = y_all if task == "classification" and y_all.value_counts().min() >= 2 else None
    X_tr, X_te, y_tr, y_te = train_test_split(X, y_all, test_size=0.2, random_state=42, stratify=strat)
    naive, naive_model, X_te_enc, _ = _evaluate(task, X_tr, X_te, y_tr, y_te, return_model=True)
    leaky_cols = {c for f in findings
                  if f.check_id in ("near_copy_of_target", "missingness_leak", "target_name_in_feature")
                  and f.severity in (Severity.HIGH, Severity.MEDIUM) for c in f.columns}

    # ---- is the leaky model suspiciously perfect? ---------------------------
    main_metric = "ROC AUC" if "ROC AUC" in naive else next(iter(naive))
    main = naive[main_metric]
    suspects: list[tuple[str, float]] = []
    too_good = main >= (0.97 if main_metric == "R²" else 0.99)
    if too_good:
        try:
            suspects = _too_good_suspects(task, naive_model, X_te_enc, y_te, main_metric, leaky_cols)
        except Exception:
            suspects = []

    # ---- clean -----------------------------------------------------------
    drop = (leaky_cols | set(prof.id_columns)) - {target}
    if prof.group_column and not prof.date_columns:
        drop.add(prof.group_column)   # group split: an ID of an unseen group carries no information
    clean_df = data.drop_duplicates(subset=[c for c in data.columns if c not in prof.id_columns])
    split_note = "random stratified split"
    if prof.date_columns:
        dc = prof.date_columns[0]
        clean_df = clean_df.sort_values(dc)
        cut = int(len(clean_df) * 0.8)
        tr, te = clean_df.iloc[:cut], clean_df.iloc[cut:]
        split_note = f"time-based split on `{dc}` (train = oldest 80%, test = newest 20%)"
    elif prof.group_column:
        gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
        i_tr, i_te = next(gss.split(clean_df, groups=clean_df[prof.group_column]))
        tr, te = clean_df.iloc[i_tr], clean_df.iloc[i_te]
        split_note = f"group split on `{prof.group_column}`"
    else:
        y_c = clean_df[target].astype(str) if task == "classification" else None
        strat = y_c if y_c is not None and y_c.value_counts().min() >= 2 else None
        tr, te = train_test_split(clean_df, test_size=0.2, random_state=42, stratify=strat)

    feat = [c for c in clean_df.columns if c != target and c not in drop and c not in prof.date_columns]
    ytr = tr[target].astype(str) if task == "classification" else tr[target].astype(float)
    yte = te[target].astype(str) if task == "classification" else te[target].astype(float)
    near_note = ""
    if any(f.check_id == "near_duplicates" for f in findings) and feat:
        try:
            mask = _near_twin_mask(tr, te, feat)
            if mask is not None and (~mask).sum() >= 30:
                te = te[~mask]
                near_note = f"; {int(mask.sum())} near-duplicate test rows removed"
        except Exception:
            pass
    ytr = tr[target].astype(str) if task == "classification" else tr[target].astype(float)
    yte = te[target].astype(str) if task == "classification" else te[target].astype(float)
    clean_model = None
    if not feat or ytr.nunique() < 2 and task == "classification":
        clean = {}
    else:
        clean, model, X_te_c, X_tr_c = _evaluate(task, tr[feat], te[feat], ytr, yte, return_model=True)
        # kept for the model checks (fairness, overfitting, explanations); not part of the report
        clean_model = {"model": model, "X_tr": X_tr_c, "X_te": X_te_c, "y_tr": ytr, "y_te": yte,
                       "test_rows": te, "train_rows": tr, "features": feat, "task": task}

    return {
        "naive": naive, "clean": clean,
        "dropped_columns": sorted(drop | set(prof.date_columns)),
        "duplicates_removed": int(len(data) - len(clean_df)),
        "split": split_note + near_note,
        "rows_used": int(len(data)),
        "too_good": bool(too_good), "main_metric": main_metric,
        "suspects": suspects,
        "_clean_model": clean_model,
    }


def too_good_finding(impact: dict, already_flagged: set[str]) -> Finding | None:
    """Turn the 'suspiciously perfect model' result of the impact test into a finding."""
    if not impact or not impact.get("too_good"):
        return None
    if already_flagged:
        return None            # the perfect score is already explained by other data findings
    suspects = impact.get("suspects", [])
    m, score = impact["main_metric"], impact["naive"][impact["main_metric"]]
    cols = [c for c, _ in suspects]
    who = (", ".join(f"`{c}` (importance {v:.2f})" for c, v in suspects)
           if suspects else "no single column. The leak may come from how rows were collected")
    return Finding(
        check_id="too_good_to_be_true", category="Data", severity=Severity.MEDIUM,
        title=f"A standard model scores an almost perfect {m} = {score:.3f}",
        explanation=(f"On this dataset an ordinary model reaches {m} = {score:.3f}. Real prediction problems are "
                     f"almost never this easy, so something is probably leaking. The model relies most on: {who}. "
                     f"These columns may only be leaky in COMBINATION with others (for example `price_per_sqft` "
                     f"together with `sqft` gives away `price`)."),
        fix="Check how each suspect column was created and whether it uses the target. Remove it if it does.",
        evidence=f"{m} = {score:.3f}; permutation importance: " + (", ".join(f"{c}={v:.2f}" for c, v in suspects) or "-"),
        columns=cols)


# --------------------------------------------------------------------------
# group split cost  (survey gap 1: group leakage, linked to the split line)
# --------------------------------------------------------------------------
def _clean_frame(df: pd.DataFrame, target: str, prof: DataProfile, findings: list[Finding]):
    """Deduplicated rows and leak-free feature list shared by the extra checks."""
    data = df[df[target].notna()].copy()
    if len(data) > MAX_ROWS:
        data = data.sample(MAX_ROWS, random_state=0)
    leaky = {c for f in findings if f.check_id in ("near_copy_of_target", "missingness_leak", "target_name_in_feature")
             and f.severity in (Severity.HIGH, Severity.MEDIUM) for c in f.columns}
    data = data.drop_duplicates(subset=[c for c in data.columns if c not in prof.id_columns])
    skip = leaky | set(prof.id_columns) | set(prof.date_columns) | {target}
    if prof.group_column:
        skip.add(prof.group_column)
    feats = [c for c in data.columns if c not in skip]
    return data, feats


def _ycol(s: pd.Series, task: str) -> pd.Series:
    return s.astype(str) if task == "classification" else s.astype(float)


def _main(scores: dict) -> tuple[str, float]:
    m = "ROC AUC" if "ROC AUC" in scores else next(iter(scores))
    return m, scores[m]


def group_split_cost(df: pd.DataFrame, target: str, prof: DataProfile, findings: list[Finding]) -> Optional[dict]:
    """Same leak-free model, two splits: random rows vs whole groups. The drop is what
    ignoring the groups costs."""
    g = prof.group_column
    if not g:
        return None
    data, feats = _clean_frame(df, target, prof, findings)
    if not feats:
        return None
    y = _ycol(data[target], prof.task)
    strat = y if prof.task == "classification" and y.value_counts().min() >= 2 else None
    tr, te = train_test_split(data, test_size=0.2, random_state=42, stratify=strat)
    shared = float(te[g].isin(set(tr[g])).mean())
    rnd = _evaluate(prof.task, tr[feats], te[feats], _ycol(tr[target], prof.task), _ycol(te[target], prof.task))
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    i_tr, i_te = next(gss.split(data, groups=data[g]))
    gtr, gte = data.iloc[i_tr], data.iloc[i_te]
    grp = _evaluate(prof.task, gtr[feats], gte[feats], _ycol(gtr[target], prof.task), _ycol(gte[target], prof.task))
    m, a = _main(rnd)
    return {"metric": m, "random": a, "grouped": grp.get(m, float("nan")), "shared": shared, "group": g}


# --------------------------------------------------------------------------
# near-duplicates across the split  (survey gap 5)
# --------------------------------------------------------------------------
NEAR_TOL = 0.02          # continuous values within 2% of the column's typical spread (IQR), everything else equal


def _near_twin_mask(train: pd.DataFrame, test: pd.DataFrame, feats: list[str]) -> Optional[np.ndarray]:
    """True for each test row that has a near-identical row in train (None if the check does not apply)."""
    from sklearn.neighbors import NearestNeighbors
    both = pd.concat([train[feats], test[feats]])
    numeric = [c for c in feats if pd.api.types.is_numeric_dtype(both[c]) and not pd.api.types.is_bool_dtype(both[c])]
    cont = [c for c in numeric if both[c].nunique() > 20]
    if len(cont) < 3:
        return None
    parts = []
    for c in cont:
        v = both[c].astype(float)
        q1, q3 = v.quantile([0.25, 0.75])
        spread = (q3 - q1) or v.std() or 1.0
        parts.append(((v - v.median()) / spread).fillna(-1e6).to_numpy())
    for c in feats:
        if c not in cont:
            parts.append(both[c].astype(str).astype("category").cat.codes.to_numpy(dtype=float) * 1000)
    M = np.column_stack(parts)
    n_tr = len(train)
    dist = NearestNeighbors(n_neighbors=1, metric="chebyshev").fit(M[:n_tr]).kneighbors(M[n_tr:])[0][:, 0]
    return dist <= NEAR_TOL


def near_duplicate_check(df: pd.DataFrame, target: str, prof: DataProfile,
                         findings: list[Finding]) -> tuple[Optional[Finding], Optional[dict]]:
    """After removing exact duplicates, how many test rows have an almost identical row in
    training? Then score the model on all test rows vs only the rows without a twin."""
    data, feats = _clean_frame(df, target, prof, findings)
    if len(data) < 200:
        return None, None
    y = _ycol(data[target], prof.task)
    strat = y if prof.task == "classification" and y.value_counts().min() >= 2 else None
    idx_tr, idx_te = train_test_split(np.arange(len(data)), test_size=0.2, random_state=42, stratify=strat)
    twin = _near_twin_mask(data.iloc[idx_tr], data.iloc[idx_te], feats)
    if twin is None:                         # fewer than 3 continuous columns: rows match by chance
        return None, {"skipped": "fewer than 3 continuous columns"}
    share = float(twin.mean())
    stats = {"share": share, "count": int(twin.sum()), "test_rows": int(len(idx_te))}
    if share < 0.02:
        return None, stats
    tr, te = data.iloc[idx_tr], data.iloc[idx_te]
    ytr, yte = _ycol(tr[target], prof.task), _ycol(te[target], prof.task)
    all_scores = _evaluate(prof.task, tr[feats], te[feats], ytr, yte)
    honest = {}
    if (~twin).sum() >= 30 and (prof.task != "classification" or yte[~twin].nunique() >= 2):
        honest = _evaluate(prof.task, tr[feats], te[feats][~twin], ytr, yte[~twin])
    m, a = _main(all_scores)
    b = honest.get(m)
    stats.update({"metric": m, "all_test": a, "no_twin_test": b})
    cost = f" On all test rows the model scores {m} {a:.3f}; on test rows WITHOUT a twin it scores {b:.3f}." if b is not None else ""
    return Finding(
        check_id="near_duplicates", category="Data",
        severity=Severity.HIGH if share >= 0.1 else Severity.MEDIUM,
        title=f"{share:.0%} of test rows have a near-identical twin in training",
        explanation=(f"Even after exact duplicates are removed, {stats['count']:,} of {stats['test_rows']:,} test rows "
                     f"(after a random 80/20 split) are almost the same as a training row: every measurement within 2% of "
                     f"its typical spread and every other value equal. This happens with re-logged sensor readings, copied records or "
                     f"augmented data. The model is partly tested on rows it has effectively seen.{cost}"),
        fix=("Find out why near-copies exist. Merge or remove them before splitting, or keep each family of near-copies "
             "on one side of the split (group them and use GroupShuffleSplit)."),
        evidence=(f"{share:.1%} of test rows within 2% of IQR on every continuous column (and equal on all others) of a training row"
                  + (f"; {m}: {a:.3f} on all test rows vs {b:.3f} on rows without a twin" if b is not None else "")),
        fix_code=("# round the measurements and drop the near-copies before splitting\n"
                  "cols = X.select_dtypes('number').columns\n"
                  "key = (df[cols] / df[cols].std()).round(1).astype(str).agg('|'.join, axis=1)\n"
                  "df = df.loc[~key.duplicated()]"),
        columns=[]), stats
