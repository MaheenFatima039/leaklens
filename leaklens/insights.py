"""Model checks that go beyond leakage. They answer the wider question
"can I trust this model?":

* data_health        - missing values, constant columns, numbers stored as text, outliers, class imbalance
* drift_check        - adversarial validation: can a model tell older/earlier rows from newer ones?
* fairness_check     - does the model treat groups (gender, age, ...) differently?
* overfitting_check  - training vs test score and a learning curve
* explain_model      - which features drive the predictions (SHAP values)

Fairness, overfitting and explanations use the "leaks removed" model that the
impact test already trains, so they describe an honest model, not a leaky one.
"""

from __future__ import annotations

import re
import warnings
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, mean_absolute_error, r2_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, learning_curve

from .data_checks import DataProfile, _is_text, _to_features

warnings.filterwarnings("ignore")

SENSITIVE = re.compile(r"(^|_)(gender|sex|age|race|ethnicity|ethnic|religion|marital|nationality|"
                       r"disability|disabled|citizenship|pregnan\w*)($|_)", re.I)


# ============================================================================ data health
def data_health(df: pd.DataFrame, target: str, prof: Optional[DataProfile]) -> dict:
    issues: list[dict] = []
    rows = []
    penalty = 0
    n = len(df)
    ids = set(prof.id_columns) if prof else set()
    dates = set(prof.date_columns) if prof else set()

    def add(level: str, title: str, detail: str, cols: list[str], pts: int):
        nonlocal penalty
        issues.append({"level": level, "title": title, "detail": detail, "columns": cols})
        penalty += pts

    for c in df.columns:
        s = df[c]
        miss = float(s.isna().mean())
        nun = int(s.nunique(dropna=True))
        note = []
        outlier_share = None
        if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s) and nun > 10:
            q1, q3 = s.quantile([0.25, 0.75])
            iqr = q3 - q1
            if iqr > 0:
                outlier_share = float(((s < q1 - 3 * iqr) | (s > q3 + 3 * iqr)).mean())
        rows.append({"column": c, "type": str(s.dtype), "missing %": round(miss * 100, 1), "unique": nun,
                     "extreme outliers %": None if outlier_share is None else round(outlier_share * 100, 1)})
        if c == target:
            if miss > 0:
                add("Warning", f"Target `{c}` has missing values",
                    f"{miss:.1%} of rows have no answer. They cannot be used for training or testing.", [c], 6)
            continue
        if miss >= 0.4:
            add("Warning", f"`{c}` is mostly empty", f"{miss:.0%} of values are missing. Consider dropping it "
                "or adding a 'was missing' indicator.", [c], 6)
        elif miss >= 0.05:
            add("Info", f"`{c}` has missing values", f"{miss:.0%} missing. Impute it inside a Pipeline "
                "(fitted on training data only).", [c], 2)
        if nun <= 1:
            add("Warning", f"`{c}` has only one value", "A constant column carries no information. Drop it.", [c], 4)
        elif n and s.value_counts(normalize=True, dropna=True).iloc[0] > 0.98:
            add("Info", f"`{c}` is almost constant", "More than 98% of rows have the same value.", [c], 2)
        if _is_text(s) and c not in dates:
            numeric = pd.to_numeric(s.dropna().astype(str).str.replace(",", "").str.strip(), errors="coerce")
            share = float(numeric.notna().mean()) if len(numeric) else 0.0
            if 0.8 <= share < 1.0:
                add("Warning", f"`{c}` is numbers stored as text",
                    f"{share:.0%} of values are numbers, the rest are text (e.g. typos or units). "
                    "Clean it and convert it to a numeric type.", [c], 4)
            elif share < 0.8 and c not in ids and nun > 0.5 * max(n, 1):
                add("Info", f"`{c}` is free text or very high-cardinality",
                    f"{nun:,} different values. Models can't use it directly; encode or drop it.", [c], 2)
        if outlier_share is not None and outlier_share > 0.01:
            add("Info", f"`{c}` has extreme outliers",
                f"{outlier_share:.1%} of values are far outside the normal range (3×IQR rule). "
                "Check for data-entry errors or use a robust model or scaler.", [c], 2)

    balance = None
    if target in df.columns and prof is not None and prof.task == "classification":
        vc = df[target].value_counts(normalize=True, dropna=True)
        balance = {str(k): round(float(v), 4) for k, v in vc.items()}
        minority = float(vc.min()) if len(vc) else 1.0
        if minority < 0.1:
            add("Warning", "Classes are heavily imbalanced",
                f"The smallest class is only {minority:.1%} of rows. Accuracy will look good even for a useless "
                "model; report ROC AUC, F1 or recall, and use class weights or resampling INSIDE the pipeline.",
                [target], 8)
        elif minority < 0.25:
            add("Info", "Classes are imbalanced",
                f"The smallest class is {minority:.1%} of rows. Prefer ROC AUC or F1 over plain accuracy.", [target], 3)
    if prof is not None and prof.duplicate_rows:
        add("Info", f"{prof.duplicate_rows:,} duplicate rows",
            "See the Findings tab: duplicates also cause leakage between train and test.", [], 2)

    order = {"Warning": 0, "Info": 1}
    issues.sort(key=lambda i: order[i["level"]])
    return {"score": max(0, 100 - penalty), "issues": issues, "columns": rows, "class_balance": balance}


# ============================================================================ drift
def drift_check(df: pd.DataFrame, target: str, prof: DataProfile, max_rows: int = 15000) -> dict:
    """Adversarial validation: label the oldest 80% of rows 'old' and the newest 20% 'new'
    (by date if there is a date column, otherwise by row order) and see whether a model
    can tell them apart. AUC ~0.5 = no drift, AUC near 1 = the future looks different."""
    data = df[df[target].notna()].copy() if target in df.columns else df.copy()
    by = "row order in the file"
    if prof.date_columns:
        dc = prof.date_columns[0]
        data["_d"] = pd.to_datetime(data[dc], errors="coerce")
        data = data.sort_values("_d").drop(columns="_d")
        by = f"`{dc}`"
    if len(data) > max_rows:
        idx = np.sort(np.random.default_rng(0).choice(len(data), max_rows, replace=False))
        data = data.iloc[idx]
    cut = int(len(data) * 0.8)
    label = np.r_[np.zeros(cut, dtype=int), np.ones(len(data) - cut, dtype=int)]
    skip = {target, *prof.id_columns, *prof.date_columns, *([prof.group_column] if prof.group_column else [])}
    feats = [c for c in data.columns if c not in skip]
    if not feats or len(data) < 100:
        return {"auc": None, "note": "Not enough data or columns to check drift."}
    X, _ = _to_features(data[feats])
    X = X.apply(lambda s: s.astype("category").cat.codes if not pd.api.types.is_numeric_dtype(s) else s)
    X = X.fillna(-999)
    rf = RandomForestClassifier(n_estimators=150, max_depth=8, min_samples_leaf=10, n_jobs=-1, random_state=0)
    auc = float(np.mean(cross_val_score(rf, X, label, cv=StratifiedKFold(3, shuffle=True, random_state=0),
                                        scoring="roc_auc")))
    rf.fit(X, label)
    imp = pd.Series(rf.feature_importances_, index=feats).sort_values(ascending=False)
    top = []
    old, new = data.iloc[:cut], data.iloc[cut:]
    for c in imp.index[:6]:
        entry = {"column": c, "importance": round(float(imp[c]), 4)}
        if pd.api.types.is_numeric_dtype(data[c]):
            entry["old_mean"] = float(old[c].mean())
            entry["new_mean"] = float(new[c].mean())
        else:
            entry["old_top"] = str(old[c].mode().iloc[0]) if old[c].notna().any() else ""
            entry["new_top"] = str(new[c].mode().iloc[0]) if new[c].notna().any() else ""
        top.append(entry)
    level = "strong" if auc >= 0.75 else "moderate" if auc >= 0.6 else "none"
    target_shift = None
    if target in data.columns and prof.task == "classification":
        t_old = old[target].astype(str).value_counts(normalize=True)
        t_new = new[target].astype(str).value_counts(normalize=True)
        cls = t_old.index[-1] if len(t_old) else None
        if cls is not None:
            target_shift = {"class": cls, "old": float(t_old.get(cls, 0)), "new": float(t_new.get(cls, 0))}
    elif target in data.columns:
        target_shift = {"old": float(pd.to_numeric(old[target], errors="coerce").mean()),
                        "new": float(pd.to_numeric(new[target], errors="coerce").mean())}
    return {"auc": auc, "level": level, "by": by, "top": top, "target_shift": target_shift,
            "rows": int(len(data))}


# ============================================================================ helpers on the clean model
def _main_metric(cm: dict) -> str:
    if cm["task"] != "classification":
        return "R²"
    return "ROC AUC" if cm["y_tr"].nunique() == 2 else "Accuracy"


def _score(cm: dict, model, X, y, metric: str) -> float:
    if metric == "ROC AUC":
        return float(roc_auc_score(y, model.predict_proba(X)[:, 1]))
    if metric == "Accuracy":
        return float(accuracy_score(y, model.predict(X)))
    return float(r2_score(y, model.predict(X)))


# ============================================================================ fairness
def _groups(col: str, s: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(s) and s.nunique() > 10:
        if re.search(r"age", col, re.I):
            return pd.cut(s, [-np.inf, 29, 44, 59, np.inf], labels=["under 30", "30-44", "45-59", "60+"]).astype(str)
        return pd.qcut(s, 4, duplicates="drop").astype(str)
    return s.astype(str)


def fairness_check(cm: dict, min_group: int = 20) -> dict:
    test = cm["test_rows"]
    sens = [c for c in test.columns if SENSITIVE.search(str(c))]
    if not sens:
        return {"columns": [], "note": "No sensitive columns (gender, age, race, religion, marital status ...) were found."}
    model, X, y = cm["model"], cm["X_te"], cm["y_te"]
    pred = pd.Series(model.predict(X), index=test.index)
    yv = pd.Series(np.asarray(y), index=test.index)
    clf = cm["task"] == "classification"
    positive = None
    if clf:
        labels = list(pd.Series(cm["y_tr"]).value_counts().index)
        positive = next((l for l in labels if str(l).lower() in ("1", "true", "yes")), labels[-1])
    out = []
    for c in sens:
        g = _groups(c, test[c]).fillna("missing")
        rows = []
        order = ["under 30", "30-44", "45-59", "60+"]
        keys = sorted(g.unique(), key=lambda k: (order.index(k) if k in order else len(order), str(k)))
        for name in keys:
            idx = g.index[g == name]
            if len(idx) < min_group:
                continue
            r = {"group": str(name), "n": int(len(idx))}
            if clf:
                r["accuracy"] = float((pred[idx].astype(str) == yv[idx].astype(str)).mean())
                r["selection_rate"] = float((pred[idx].astype(str) == str(positive)).mean())
                actual_pos = yv[idx].astype(str) == str(positive)
                r["true_positive_rate"] = (float((pred[idx][actual_pos].astype(str) == str(positive)).mean())
                                           if actual_pos.any() else None)
            else:
                r["mae"] = float(mean_absolute_error(yv[idx].astype(float), pred[idx].astype(float)))
            rows.append(r)
        if len(rows) < 2:
            continue
        flags = []
        if clf:
            rates = [r["selection_rate"] for r in rows]
            ratio = min(rates) / max(rates) if max(rates) > 0 else 1.0
            gap = max(r["accuracy"] for r in rows) - min(r["accuracy"] for r in rows)
            if round(ratio, 3) < 0.8:
                flags.append(f"Selection-rate ratio is {ratio:.3f}, below the 0.8 'four-fifths' rule: some groups are "
                             f"predicted '{positive}' noticeably more often than others.")
            if gap > 0.1:
                flags.append(f"Accuracy differs by {gap:.0%} between groups.")
            summary = {"disparate_impact": round(ratio, 3), "accuracy_gap": round(gap, 3)}
        else:
            maes = [r["mae"] for r in rows]
            rel = (max(maes) - min(maes)) / max(np.mean(maes), 1e-9)
            if rel > 0.25:
                flags.append(f"Average error differs by {rel:.0%} between groups.")
            summary = {"error_gap": round(rel, 3)}
        out.append({"column": c, "groups": rows, "flags": flags, **summary})
    if not out:
        return {"columns": [], "note": "Sensitive columns were found, but the test groups are too small to compare."}
    return {"columns": out, "positive": None if positive is None else str(positive), "task": cm["task"]}


# ============================================================================ overfitting
REFERENCE_PARAMS = dict(learning_rate=0.05, max_iter=300, max_leaf_nodes=15, min_samples_leaf=40,
                        l2_regularization=1.0, early_stopping=True, validation_fraction=0.15,
                        n_iter_no_change=15, random_state=0)


def overfitting_check(cm: dict, max_rows: int = 6000) -> dict:
    """Train a regularised reference model on the leak-free training data and compare its
    training score with its test score; a learning curve shows whether more data would help."""
    metric = _main_metric(cm)
    model = clone(cm["model"]).set_params(**{f"model__{k}": v for k, v in REFERENCE_PARAMS.items()})
    model.fit(cm["X_tr"], cm["y_tr"])
    tr = _score(cm, model, cm["X_tr"], cm["y_tr"], metric)
    te = _score(cm, model, cm["X_te"], cm["y_te"], metric)
    gap = tr - te
    level = "high" if gap > 0.15 else "moderate" if gap > 0.07 else "low"
    X, y = cm["X_tr"], cm["y_tr"]
    if len(X) > max_rows:
        idx = np.random.default_rng(0).choice(len(X), max_rows, replace=False)
        X, y = X.iloc[idx], y.iloc[idx]
    est = clone(model)
    scoring = {"ROC AUC": "roc_auc", "Accuracy": "accuracy", "R²": "r2"}[metric]
    curve = None
    try:
        from sklearn.model_selection import KFold
        cv = (StratifiedKFold(3, shuffle=True, random_state=0) if cm["task"] == "classification"
              else KFold(3, shuffle=True, random_state=0))
        sizes, tr_s, va_s = learning_curve(est, X, y, train_sizes=[0.1, 0.3, 0.55, 0.8, 1.0], cv=cv,
                                           scoring=scoring, n_jobs=1, shuffle=True, random_state=0)
        curve = {"sizes": sizes.tolist(), "train": tr_s.mean(axis=1).tolist(), "valid": va_s.mean(axis=1).tolist()}
    except Exception:
        curve = None
    return {"metric": metric, "train": tr, "test": te, "gap": gap, "level": level, "curve": curve}


# ============================================================================ explanations
def explain_model(cm: dict, max_rows: int = 600, top_k: int = 12) -> dict:
    pipe = cm["model"]
    pre, est = pipe.named_steps["pre"], pipe.named_steps["model"]
    X = cm["X_te"]
    if len(X) > max_rows:
        X = X.sample(max_rows, random_state=0)
    Xt = pre.transform(X)
    names = [re.sub(r"^(cat|remainder)__", "", n) for n in pre.get_feature_names_out()]
    method = "SHAP (TreeExplainer)"
    try:
        import shap
        sv = shap.TreeExplainer(est).shap_values(Xt)
        sv = np.asarray(sv)
        if sv.ndim == 3:                         # multiclass: (n, features, classes) or (classes, n, features)
            sv = np.abs(sv).mean(axis=2 if sv.shape[1] == Xt.shape[1] else 0)
    except Exception:
        from sklearn.inspection import permutation_importance
        method = "Permutation importance (SHAP unavailable)"
        y = cm["y_te"].loc[X.index]
        imp = permutation_importance(pipe, X, y, n_repeats=3, random_state=0)
        order = np.argsort(imp.importances_mean)[::-1][:top_k]
        cols = list(X.columns)
        return {"method": method, "features": [{"feature": cols[i], "mean_abs": float(imp.importances_mean[i])}
                                               for i in order], "points": []}
    mean_abs = np.abs(sv).mean(axis=0)
    order = np.argsort(mean_abs)[::-1][:top_k]
    feats = [{"feature": names[i], "mean_abs": float(mean_abs[i])} for i in order]
    points = []
    for i in order[:8]:
        v = np.asarray(Xt[:, i], dtype=float)
        lo, hi = np.nanmin(v), np.nanmax(v)
        norm = (v - lo) / (hi - lo) if hi > lo else np.zeros_like(v)
        points.append({"feature": names[i], "shap": sv[:, i].astype(float).tolist(),
                       "value": np.nan_to_num(norm, nan=0.5).tolist()})
    return {"method": method, "features": feats, "points": points,
            "note": "Values are in the model's raw output units (log-odds for classification)."
                    if cm["task"] == "classification" else "Values are in the target's units."}


# ============================================================================ all together
def run_insights(df: pd.DataFrame, target: str, prof: Optional[DataProfile], impact: Optional[dict]) -> dict:
    out: dict = {}

    def safe(name, fn, *args):
        try:
            out[name] = fn(*args)
        except Exception as exc:                     # one failing check never breaks the audit
            out[name] = {"error": f"{type(exc).__name__}: {exc}"}

    safe("health", data_health, df, target, prof)
    if prof is not None and target in df.columns:
        safe("drift", drift_check, df, target, prof)
    cm = (impact or {}).get("_clean_model")
    if cm:
        safe("fairness", fairness_check, cm)
        safe("overfitting", overfitting_check, cm)
        safe("explain", explain_model, cm)
    return out
