"""Static analysis of notebook code for data-leakage mistakes.

The checker walks the Python syntax tree (AST) of every code cell, records
*events* in notebook order (a transformer is fitted, the data is split, a
metric is computed ...) and then applies leakage rules to that timeline.
Nothing in the notebook is executed.
"""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass, field
from typing import Optional

from .models import Finding, Severity
from .notebook_parser import CodeCell

# --------------------------------------------------------------------------
# Vocabulary
# --------------------------------------------------------------------------
TRANSFORMERS = {
    "StandardScaler", "MinMaxScaler", "RobustScaler", "MaxAbsScaler",
    "QuantileTransformer", "PowerTransformer", "SimpleImputer", "KNNImputer",
    "IterativeImputer", "OneHotEncoder", "OrdinalEncoder", "TargetEncoder",
    "PCA", "TruncatedSVD", "KBinsDiscretizer", "TfidfVectorizer",
    "CountVectorizer", "HashingVectorizer", "FactorAnalysis", "KernelPCA",
}
SUPERVISED_TRANSFORMERS = {"TargetEncoder"}
SELECTORS = {
    "SelectKBest", "SelectPercentile", "RFE", "RFECV", "SelectFromModel",
    "SequentialFeatureSelector", "GenericUnivariateSelect",
}
SELECTION_FUNCS = {"mutual_info_classif", "mutual_info_regression", "f_classif",
                   "f_regression", "chi2"}
RESAMPLERS = {
    "SMOTE", "ADASYN", "BorderlineSMOTE", "SVMSMOTE", "KMeansSMOTE",
    "RandomOverSampler", "RandomUnderSampler", "SMOTETomek", "SMOTEENN",
    "NearMiss", "TomekLinks",
}
SPLIT_FUNCS = {"train_test_split"}
CV_FUNCS = {"cross_val_score", "cross_validate", "cross_val_predict",
            "learning_curve", "validation_curve"}
SEARCHERS = {"GridSearchCV", "RandomizedSearchCV", "HalvingGridSearchCV",
             "HalvingRandomSearchCV", "BayesSearchCV"}
RANDOM_CV = {"KFold", "StratifiedKFold", "ShuffleSplit", "StratifiedShuffleSplit",
             "RepeatedKFold", "RepeatedStratifiedKFold"}
METRICS = {
    "accuracy_score", "f1_score", "precision_score", "recall_score",
    "roc_auc_score", "r2_score", "mean_squared_error", "mean_absolute_error",
    "root_mean_squared_error", "balanced_accuracy_score", "log_loss",
    "classification_report", "confusion_matrix", "average_precision_score",
    "mean_absolute_percentage_error",
}
FIT_METHODS = {"fit", "fit_transform", "fit_resample", "fit_predict"}
X_NAMES = {"X", "x", "features", "X_all", "X_full", "feature_df", "X_data",
           "X_df", "df_X", "inputs", "data_X"}
Y_NAMES = {"y", "Y", "y_all", "y_full", "target", "labels", "y_data", "label"}
Y_PATTERN = re.compile(r"^(y|Y)(_\w+)?$|^(target|labels?)(_\w+)?$")
GROUP_SPLITS = {"GroupKFold", "GroupShuffleSplit", "StratifiedGroupKFold", "LeaveOneGroupOut"}

TEST_ARG = re.compile(r"test|valid|\bval\b|_val\b|holdout", re.I)
TRAIN_ARG = re.compile(r"train|_tr\b|\btr_", re.I)
TRAIN_VAR = re.compile(r"train", re.I)


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def _call_name(node: ast.AST) -> Optional[str]:
    """Name of the thing being called: foo() -> 'foo', a.b.foo() -> 'foo'."""
    if isinstance(node, ast.Call):
        node = node.func
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return None


def _strings_in(node: ast.AST, consts: dict) -> list[str]:
    """All string constants inside a node. Names are resolved through `consts`,
    which maps NAME -> "str" or NAME -> ["str", ...] (simple constant lists)."""
    out = []
    for sub in ast.walk(node):
        if isinstance(sub, ast.Constant) and isinstance(sub.value, str):
            out.append(sub.value)
        elif isinstance(sub, ast.Name) and sub.id in consts:
            v = consts[sub.id]
            out.extend(v if isinstance(v, list) else [v])
    return out


def _target_names(target: ast.AST) -> list[str]:
    names = []
    for sub in ast.walk(target):
        if isinstance(sub, ast.Name):
            names.append(sub.id)
    return names


@dataclass(order=True)
class Pos:
    cell: int
    line: int


@dataclass
class Event:
    kind: str
    pos: Pos
    code: str
    cls: str = ""
    arg: str = ""
    extra: dict = field(default_factory=dict)


@dataclass
class CodeContext:
    """What the code analysis learned about the notebook (used by other parts)."""
    target_guess: Optional[str] = None
    has_split: bool = False
    split_pos: Optional[Pos] = None
    uses_pipeline: bool = False
    uses_time_split: bool = False
    parses_dates: bool = False
    random_split_used: bool = False
    dropped_columns: list[str] = field(default_factory=list)
    model_count: int = 0
    drops_duplicates_early: bool = False
    random_cv_used: bool = False
    group_split_used: bool = False
    random_split_at: Optional[tuple] = None      # (cell, line, code) of the first random split / CV


# --------------------------------------------------------------------------
# Event collection
# --------------------------------------------------------------------------
class _Collector:
    def __init__(self, cells: list[CodeCell]):
        self.cells = cells
        self.events: list[Event] = []
        self.instances: dict[str, str] = {}        # variable -> transformer class
        self.consts: dict = {}                     # NAME -> "string" or ["str", ...]
        self.ctx = CodeContext()
        self.syntax_errors: list[int] = []

    def run(self) -> None:
        # pass 1: simple string constants (TARGET = "price") anywhere in the notebook
        for cell in self.cells:
            tree = self._parse(cell, record_error=False)
            if tree is None:
                continue
            for node in ast.walk(tree):
                if not (isinstance(node, ast.Assign) and len(node.targets) == 1
                        and isinstance(node.targets[0], ast.Name)):
                    continue
                name, value = node.targets[0].id, node.value
                if isinstance(value, ast.Constant) and isinstance(value.value, str):
                    self.consts[name] = value.value
                elif isinstance(value, (ast.List, ast.Tuple, ast.BinOp)) and all(
                        isinstance(n, (ast.List, ast.Tuple, ast.BinOp, ast.Add, ast.Constant, ast.Name, ast.Load))
                        for n in ast.walk(value)):
                    self.consts[name] = _strings_in(value, self.consts)

        # pass 2: statements in order
        for cell in self.cells:
            tree = self._parse(cell, record_error=True)
            if tree is None:
                continue
            for stmt in tree.body:
                self._statement(stmt, cell)
        self.events.sort(key=lambda e: (e.pos.cell, e.pos.line))

    def _parse(self, cell: CodeCell, record_error: bool):
        try:
            return ast.parse(cell.source)
        except SyntaxError:
            if record_error:
                self.syntax_errors.append(cell.number)
            return None

    def _seg(self, cell: CodeCell, node: ast.AST) -> str:
        seg = ast.get_source_segment(cell.source, node) or ""
        seg = " ".join(seg.split())
        return seg[:220]

    def _statement(self, stmt: ast.stmt, cell: CodeCell) -> None:
        # Recurse into compound statements (for / if / with / def bodies).
        for child_list in ("body", "orelse", "finalbody", "handlers"):
            for child in getattr(stmt, child_list, []) or []:
                if isinstance(child, ast.stmt):
                    self._statement(child, cell)
                elif isinstance(child, ast.ExceptHandler):
                    for s in child.body:
                        self._statement(s, cell)

        pos = Pos(cell.number, stmt.lineno)
        code = self._seg(cell, stmt)
        text = ast.get_source_segment(cell.source, stmt) or ""

        # ---- assignments ---------------------------------------------------
        if isinstance(stmt, (ast.Assign, ast.AnnAssign)):
            targets = stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target]
            value = stmt.value
            names = [n for t in targets for n in _target_names(t)]

            if value is not None and isinstance(value, ast.Call):
                cls = _call_name(value)
                if cls in TRANSFORMERS | SELECTORS | RESAMPLERS:
                    for n in names:
                        self.instances[n] = cls

            # first variable whose name says "train" marks the split
            if any(TRAIN_VAR.search(n) for n in names):
                self.events.append(Event("train_var", pos, code))

            # y = df["target"]  /  y = df.target  /  y = df.pop("target")
            if value is not None and self.ctx.target_guess is None:
                pairs = []
                for t in targets:
                    if isinstance(t, ast.Tuple) and isinstance(value, ast.Tuple) and len(t.elts) == len(value.elts):
                        pairs += list(zip(t.elts, value.elts))
                    else:
                        pairs.append((t, value))
                for t, v in pairs:
                    if isinstance(t, ast.Name) and Y_PATTERN.match(t.id):
                        tgt = self._target_from_expr(v)
                        if tgt:
                            self.ctx.target_guess = tgt
                            break

            # X = ... (to check whether the target was removed from the features)
            if value is not None and any(n in X_NAMES for n in names):
                self.events.append(Event("x_assign", pos, code, extra={"node": value}))

            if value is not None and "groupby" in text:
                self.events.append(Event("groupby_assign", pos, code, extra={"node": stmt}))

        # ---- every call inside the statement --------------------------------
        for node in ast.walk(stmt):
            if not isinstance(node, ast.Call):
                continue
            name = _call_name(node)
            if name is None:
                continue
            first_arg = self._seg(cell, node.args[0]) if node.args else ""

            if name in SPLIT_FUNCS:
                kw = {k.arg: k.value for k in node.keywords}
                shuffle_false = isinstance(kw.get("shuffle"), ast.Constant) and kw["shuffle"].value is False
                self.events.append(Event("split", pos, code, cls=name, extra={
                    "shuffle_false": shuffle_false,
                    "inputs": [self._seg(cell, a) for a in node.args],
                }))
            elif name in CV_FUNCS:
                self.events.append(Event("cv", pos, code, cls=name, arg=first_arg))
            elif name in SEARCHERS:
                self.events.append(Event("search", pos, code, cls=name))
            elif name == "TimeSeriesSplit":
                self.ctx.uses_time_split = True
            elif name in RANDOM_CV:
                self.ctx.random_cv_used = True
                self.events.append(Event("random_cv", pos, code, cls=name))
            elif name in GROUP_SPLITS:
                self.ctx.group_split_used = True
            elif name == "resample" and any(k.arg == "replace" and isinstance(k.value, ast.Constant)
                                             and k.value.value is True for k in node.keywords):
                self.events.append(Event("fit_resampler", pos, code, cls="resample(replace=True)", arg=first_arg))
            elif name == "sample" and any(k.arg == "replace" and isinstance(k.value, ast.Constant)
                                          and k.value.value is True for k in node.keywords):
                self.events.append(Event("fit_resampler", pos, code, cls="sample(replace=True)", arg=first_arg))
            elif name == "drop_duplicates":
                self.events.append(Event("dedupe", pos, code))
            elif name in ("Pipeline", "make_pipeline", "ColumnTransformer", "make_column_transformer"):
                self.ctx.uses_pipeline = True
            elif name in ("to_datetime",) or any(k.arg == "parse_dates" for k in node.keywords):
                self.ctx.parses_dates = True
            elif name in METRICS:
                args = " ".join(self._seg(cell, a) for a in node.args)
                self.events.append(Event("metric", pos, code, cls=name, arg=args))
            elif name == "score" and isinstance(node.func, ast.Attribute):
                self.events.append(Event("metric", pos, code, cls="score", arg=first_arg))
            elif name in SELECTION_FUNCS:
                self.events.append(Event("select_func", pos, code, cls=name, arg=first_arg))
            elif name == "fillna":
                args_text = " ".join(self._seg(cell, a) for a in node.args) + " " + \
                    " ".join(self._seg(cell, k.value) for k in node.keywords)
                if re.search(r"\.(mean|median|mode)\(", args_text):
                    self.events.append(Event("fillna_stat", pos, code))
            elif name == "drop":
                self.ctx.dropped_columns.extend(_strings_in(node, self.consts))

            # .fit / .fit_transform / .fit_resample
            if name in FIT_METHODS and isinstance(node.func, ast.Attribute):
                recv = node.func.value
                cls = None
                if isinstance(recv, ast.Name):
                    cls = self.instances.get(recv.id)
                    recv_name = recv.id
                elif isinstance(recv, ast.Call):
                    cls = _call_name(recv)
                    recv_name = cls or ""
                else:
                    recv_name = self._seg(cell, recv)
                kind = "fit_model"
                if cls in TRANSFORMERS:
                    kind = "fit_transformer"
                elif cls in SELECTORS:
                    kind = "fit_selector"
                elif cls in RESAMPLERS or name == "fit_resample":
                    kind = "fit_resampler"
                elif cls in SEARCHERS:
                    kind = "fit_search"
                self.events.append(Event(kind, pos, code, cls=cls or recv_name, arg=first_arg,
                                         extra={"method": name, "receiver": recv_name}))

        # manual standardisation:  (df[c] - df[c].mean()) / df[c].std()
        if re.search(r"-\s*[\w\[\]'\".]+\.mean\(\)\s*\)\s*/\s*[\w\[\]'\".]+\.std\(\)", text) or \
           re.search(r"-\s*[\w\[\]'\".]+\.min\(\)\s*\)\s*/\s*\(?.*\.max\(\)", text):
            self.events.append(Event("manual_scale", pos, code))

    def _target_from_expr(self, value: ast.AST) -> Optional[str]:
        if isinstance(value, ast.Subscript):
            strs = _strings_in(value.slice, self.consts)
            if len(strs) == 1:
                return strs[0]
        if isinstance(value, ast.Attribute) and isinstance(value.value, ast.Name):
            if value.attr not in ("values", "iloc", "loc", "shape", "columns"):
                return value.attr
            return self._target_from_expr(value.value)
        if isinstance(value, ast.Call):
            if _call_name(value) == "pop" and value.args:
                strs = _strings_in(value.args[0], self.consts)
                if strs:
                    return strs[0]
            if isinstance(value.func, ast.Attribute):   # df["t"].values / .to_numpy()
                return self._target_from_expr(value.func.value)
        return None


# --------------------------------------------------------------------------
# Rules
# --------------------------------------------------------------------------
_PIPELINE_FIX = """from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

# 1) split FIRST
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

# 2) put preprocessing inside a Pipeline -> it is fitted on training data only
model = Pipeline([
    ("scaler", StandardScaler()),
    ("clf", RandomForestClassifier(random_state=42)),
])
model.fit(X_train, y_train)
print(model.score(X_test, y_test))"""


def run_code_checks(cells: list[CodeCell], dataset_has_dates: bool = False,
                    target: Optional[str] = None) -> tuple[list[Finding], CodeContext]:
    col = _Collector(cells)
    col.run()
    ev = col.events
    ctx = col.ctx
    if target:
        ctx.target_guess = target
    tgt = ctx.target_guess
    findings: list[Finding] = []

    # ---------------- where does the split happen? -----------------------
    boundary_kinds = {"split", "cv", "train_var", "fit_search"}
    boundary = next((e.pos for e in ev if e.kind in boundary_kinds), None)
    ctx.has_split = boundary is not None
    ctx.split_pos = boundary
    split_inputs: set[str] = set()
    for e in ev:
        if e.kind == "split":
            split_inputs.update(e.extra.get("inputs", []))

    def before(e: Event) -> bool:
        return boundary is None or e.pos < boundary

    ctx.drops_duplicates_early = any(e.kind == "dedupe" and before(e) for e in ev)

    def add(**kw):
        findings.append(Finding(category="Code", **kw))

    # ---------------- R1/R2/R3: fitting things before the split ----------
    for e in ev:
        on_full_after_split = (boundary is not None and not before(e)
                               and e.arg in split_inputs and not TRAIN_ARG.search(e.arg))
        if not (before(e) or on_full_after_split):
            continue
        if not boundary and e.kind == "fit_transformer" and not any(x.kind.startswith("fit_model") for x in ev):
            continue  # no model at all -> nothing to leak into
        if e.kind == "fit_transformer":
            supervised = e.cls in SUPERVISED_TRANSFORMERS
            add(check_id="preprocess_before_split",
                title=f"{e.cls} fitted on the full dataset (before the train/test split)",
                severity=Severity.HIGH,
                explanation=(f"`{e.cls}` learns numbers from the data it is fitted on "
                             f"(for example mean, standard deviation, categories or components). "
                             f"Here it was fitted on ALL rows, including the rows later used for testing. "
                             f"So the test set is no longer 'unseen': information from it has leaked into training"
                             + (", and because this encoder uses the target, the answers themselves leaked." if supervised else ".")
                             ),
                fix=("Split the data first, then fit the transformer on the training data only and just "
                     "`.transform()` the test data. The easiest safe way is to put it inside a scikit-learn `Pipeline`."),
                evidence=e.code, fix_code=_PIPELINE_FIX, cell=e.pos.cell, line=e.pos.line)
        elif e.kind == "fit_selector" or (e.kind == "select_func" and before(e)):
            add(check_id="selection_before_split",
                title=f"Feature selection ({e.cls}) done using all the data",
                severity=Severity.HIGH,
                explanation=("The features were chosen by looking at how well they relate to the target on the "
                             "whole dataset, test rows included. The model is then tested on rows that helped pick "
                             "its features, so the score is too optimistic (this is a classic hidden leak)."),
                fix="Do feature selection after splitting, fitted on training data only, ideally as a step inside a Pipeline.",
                evidence=e.code,
                fix_code=("from sklearn.pipeline import Pipeline\nfrom sklearn.feature_selection import SelectKBest, f_classif\n\n"
                          "model = Pipeline([\n    (\"select\", SelectKBest(f_classif, k=10)),\n"
                          "    (\"clf\", RandomForestClassifier(random_state=42)),\n])\n"
                          "model.fit(X_train, y_train)   # selection now only sees training rows"),
                cell=e.pos.cell, line=e.pos.line)
        elif e.kind == "fit_resampler":
            add(check_id="resample_before_split",
                title=f"Over/under-sampling ({e.cls}) applied before the split",
                severity=Severity.HIGH,
                explanation=("SMOTE-style methods create new synthetic rows by mixing real rows. When this happens "
                             "before splitting, copies and near-copies of the same rows land in both train and test, "
                             "so the model is tested on data it has basically already seen."),
                fix="Split first and resample ONLY the training set. Use `imblearn.pipeline.Pipeline` so it happens automatically inside cross-validation.",
                evidence=e.code,
                fix_code=("from imblearn.pipeline import Pipeline\nfrom imblearn.over_sampling import SMOTE\n\n"
                          "model = Pipeline([\n    (\"smote\", SMOTE(random_state=42)),\n"
                          "    (\"clf\", RandomForestClassifier(random_state=42)),\n])\n"
                          "model.fit(X_train, y_train)   # SMOTE only touches training rows"),
                cell=e.pos.cell, line=e.pos.line)

    # ---------------- R4: fitting on the test set -------------------------
    for e in ev:
        if e.kind.startswith("fit_") and e.arg and TEST_ARG.search(e.arg) and not TRAIN_ARG.search(e.arg):
            is_model = e.kind in ("fit_model", "fit_search")
            add(check_id="fit_on_test",
                title=("Model trained on the test data" if is_model
                       else f"{e.cls} re-fitted on the test data"),
                severity=Severity.HIGH,
                explanation=(("The model's `.fit()` was called with test data. A model that has studied the test set "
                              "will of course do well on it; the score says nothing about new data.") if is_model else
                             ("`fit_transform()` was called on the test set. The transformer re-learns its numbers from "
                              "the test data instead of reusing what it learned from the training data, so train and test "
                              "are scaled differently and test information is used.")),
                fix=("Fit only on training data. For the test set call `.transform()` (transformers) or "
                     "`.predict()`/`.score()` (models)."),
                evidence=e.code,
                fix_code="scaler.fit(X_train)\nX_train_s = scaler.transform(X_train)\nX_test_s  = scaler.transform(X_test)   # transform, never fit",
                cell=e.pos.cell, line=e.pos.line)

    # ---------------- R5: statistics of the full data ---------------------
    for e in ev:
        if e.kind in ("fillna_stat", "manual_scale") and before(e) and boundary is not None:
            what = "Missing values filled with a statistic" if e.kind == "fillna_stat" else "Manual scaling"
            add(check_id="full_data_statistics",
                title=f"{what} computed on the whole dataset",
                severity=Severity.MEDIUM,
                explanation=("A mean / median / min / max / std was calculated using every row, including the future "
                             "test rows, and then used to change the training data. It is a smaller leak than the "
                             "ones above, but the test set should never influence anything the model learns from."),
                fix="Compute these statistics from the training set only (e.g. `SimpleImputer` inside a Pipeline).",
                evidence=e.code,
                fix_code=("from sklearn.impute import SimpleImputer\n\nimputer = SimpleImputer(strategy=\"median\")\n"
                          "X_train = imputer.fit_transform(X_train)   # learn medians from train\n"
                          "X_test  = imputer.transform(X_test)        # reuse them on test"),
                cell=e.pos.cell, line=e.pos.line)

    # ---------------- R6: target encoding on the full data ----------------
    if tgt:
        for e in ev:
            if e.kind == "groupby_assign" and before(e) and boundary is not None:
                strs = _strings_in(e.extra["node"].value, col.consts)
                if tgt in strs:
                    add(check_id="target_encoding_full",
                        title="Feature built from the target using all rows (target/mean encoding)",
                        severity=Severity.HIGH,
                        explanation=(f"A new column was created from group averages of the target `{tgt}` over the "
                                     f"whole dataset. Each row's own answer (and the test rows' answers) is baked into "
                                     f"this feature, so the model can partly read the answer from it."),
                        fix=("Compute group averages on the training set only (and preferably out-of-fold), "
                             "or use `sklearn.preprocessing.TargetEncoder` inside a Pipeline, which does this safely."),
                        evidence=e.code,
                        fix_code=("from sklearn.preprocessing import TargetEncoder\n\n"
                                  "enc = TargetEncoder()   # uses internal cross-fitting\n"
                                  "X_train[\"city_te\"] = enc.fit_transform(X_train[[\"city\"]], y_train)\n"
                                  "X_test[\"city_te\"]  = enc.transform(X_test[[\"city\"]])"),
                        cell=e.pos.cell, line=e.pos.line, columns=[tgt])

    # ---------------- R7: target kept inside X ---------------------------
    if tgt:
        for e in ev:
            if e.kind != "x_assign":
                continue
            node = e.extra["node"]
            leak = False
            if isinstance(node, ast.Call) and _call_name(node) == "drop":
                leak = tgt not in _strings_in(node, col.consts)
            elif isinstance(node, ast.Subscript):
                leak = tgt in _strings_in(node.slice, col.consts)
            elif isinstance(node, ast.Name) and node.id not in X_NAMES:
                leak = True   # X = df
            if leak:
                add(check_id="target_in_features",
                    title=f"The target column `{tgt}` is still inside the features (X)",
                    severity=Severity.HIGH,
                    explanation=(f"`X` is supposed to hold only the inputs, but the answer column `{tgt}` was not "
                                 f"removed. The model can simply copy it, which gives a near-perfect but meaningless score."),
                    fix=f"Drop the target from X: `X = df.drop(columns=['{tgt}'])`.",
                    evidence=e.code, fix_code=f"y = df['{tgt}']\nX = df.drop(columns=['{tgt}'])",
                    cell=e.pos.cell, line=e.pos.line, columns=[tgt])

    # ---------------- R8: random split on time data ---------------------
    time_data = dataset_has_dates or ctx.parses_dates
    for e in ev:
        if e.kind in ("split", "random_cv") and not e.extra.get("shuffle_false") and ctx.random_split_at is None:
            ctx.random_split_at = (e.pos.cell, e.pos.line, e.code)
        if e.kind == "split" and not e.extra.get("shuffle_false"):
            ctx.random_split_used = True
            if time_data and not ctx.uses_time_split:
                add(check_id="random_split_time_data",
                    title="Random (shuffled) split on data that has dates",
                    severity=Severity.MEDIUM,
                    explanation=("The data contains dates, but `train_test_split` shuffles rows randomly. The model "
                                 "is trained on rows from the future and tested on rows from the past. In real life you "
                                 "always predict the future from the past, so this score is usually too optimistic."),
                    fix="Sort by date and split by time: train on older rows, test on newer rows (or use `TimeSeriesSplit`).",
                    evidence=e.code,
                    fix_code=("df = df.sort_values(\"date\")\ncut = int(len(df) * 0.8)\n"
                              "train, test = df.iloc[:cut], df.iloc[cut:]\n\n"
                              "# or for cross-validation\nfrom sklearn.model_selection import TimeSeriesSplit\n"
                              "cv = TimeSeriesSplit(n_splits=5)"),
                    cell=e.pos.cell, line=e.pos.line)
        if e.kind == "random_cv" and time_data and not ctx.uses_time_split:
            add(check_id="random_cv_time_data",
                title=f"{e.cls} cross-validation on time-ordered data",
                severity=Severity.MEDIUM,
                explanation="Normal K-fold mixes past and future rows between folds, so each fold may 'peek' at the future.",
                fix="Use `TimeSeriesSplit` so every validation fold comes after its training fold.",
                evidence=e.code, fix_code="from sklearn.model_selection import TimeSeriesSplit\ncv = TimeSeriesSplit(n_splits=5)",
                cell=e.pos.cell, line=e.pos.line)

    # ---------------- R9: evaluated only on training data ---------------
    metric_events = [e for e in ev if e.kind == "metric"]
    if metric_events:
        uses_test = any(TEST_ARG.search(e.arg) for e in metric_events) or any(e.kind == "cv" for e in ev)
        train_only = [e for e in metric_events if TRAIN_ARG.search(e.arg)]
        if train_only and not uses_test:
            e = train_only[0]
            add(check_id="eval_on_train",
                title="Model is only evaluated on its own training data",
                severity=Severity.MEDIUM,
                explanation=("The reported score was computed on the same rows the model learned from. That measures "
                             "memorisation, not how the model will do on new data."),
                fix="Report the score on the held-out test set (or with cross-validation).",
                evidence=e.code, fix_code="y_pred = model.predict(X_test)\nprint(accuracy_score(y_test, y_pred))",
                cell=e.pos.cell, line=e.pos.line)

    # ---------------- R10: no hold-out at all ----------------------------
    ctx.model_count = sum(1 for e in ev if e.kind == "fit_model")
    if ctx.model_count and boundary is None:
        e = next(x for x in ev if x.kind == "fit_model")
        add(check_id="no_holdout",
            title="No train/test split or cross-validation found",
            severity=Severity.MEDIUM,
            explanation=("A model is trained but the notebook never sets data aside for testing. Any score you "
                         "report will be measured on data the model has already seen."),
            fix="Use `train_test_split` (or cross-validation) before training and evaluate on the test part.",
            evidence=e.code,
            fix_code="X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)",
            cell=e.pos.cell, line=e.pos.line)

    if col.syntax_errors:
        findings.append(Finding(
            check_id="unparsed_cells", category="Code", severity=Severity.LOW,
            title=f"{len(col.syntax_errors)} cell(s) could not be analysed",
            explanation="These cells contain code that is not valid Python (or uses unusual syntax), so the rule checks skipped them.",
            fix="Make sure the notebook runs top-to-bottom. The AI review (if enabled) still reads these cells.",
            evidence="Cells: " + ", ".join(map(str, col.syntax_errors))))

    # de-duplicate (same rule at same place)
    seen, unique = set(), []
    for f in findings:
        key = (f.check_id, f.cell, f.line)
        if key not in seen:
            seen.add(key)
            unique.append(f)
    return unique, ctx
