"""Automated tests for LeakLens.  Run:  python -m pytest -q"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from leaklens.analyzer import analyze_project
from leaklens.code_checks import run_code_checks
from leaklens.data_checks import run_data_checks
from leaklens.notebook_parser import parse_notebook_bytes

DEMO = Path(__file__).resolve().parents[1] / "demo"


def ids_for(code: str, **kw) -> set[str]:
    cells = parse_notebook_bytes(code.encode(), "t.py")
    findings, _ = run_code_checks(cells, **kw)
    return {f.check_id for f in findings}


# ----------------------------------------------------------------- code rules
def test_clean_pipeline_has_no_code_findings():
    code = """
import pandas as pd
df = pd.read_csv('d.csv')
y = df['label']
X = df.drop(columns=['label'])
# %%
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
model = Pipeline([('s', StandardScaler()), ('m', LogisticRegression())])
model.fit(X_train, y_train)
print(accuracy_score(y_test, model.predict(X_test)))
"""
    assert ids_for(code) == set()


def test_scaler_before_split():
    code = """
scaler = StandardScaler()
X = scaler.fit_transform(X)
X_train, X_test, y_train, y_test = train_test_split(X, y)
model.fit(X_train, y_train)
"""
    assert "preprocess_before_split" in ids_for(code)


def test_scaler_on_full_data_after_split():
    code = """
X_train, X_test, y_train, y_test = train_test_split(X, y)
sc = MinMaxScaler()
sc.fit(X)
model.fit(sc.transform(X_train), y_train)
"""
    assert "preprocess_before_split" in ids_for(code)


def test_fit_on_test():
    code = """
X_train, X_test, y_train, y_test = train_test_split(X, y)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.fit_transform(X_test)
model.fit(X_train, y_train)
"""
    assert "fit_on_test" in ids_for(code)


def test_target_left_in_features():
    code = """
y = df['price']
X = df.drop(columns=['id'])
X_train, X_test, y_train, y_test = train_test_split(X, y)
model.fit(X_train, y_train)
"""
    assert "target_in_features" in ids_for(code)


def test_target_constant_is_resolved():
    code = """
TARGET = 'price'
y = df[TARGET]
X = df.drop(columns=[TARGET])
X_train, X_test, y_train, y_test = train_test_split(X, y)
model.fit(X_train, y_train)
"""
    assert "target_in_features" not in ids_for(code)


def test_smote_before_split():
    code = """
X_res, y_res = SMOTE().fit_resample(X, y)
X_train, X_test, y_train, y_test = train_test_split(X_res, y_res)
model.fit(X_train, y_train)
"""
    assert "resample_before_split" in ids_for(code)


def test_eval_only_on_train_and_no_holdout():
    code = """
model.fit(X, y)
print(accuracy_score(y, model.predict(X)))
"""
    assert "no_holdout" in ids_for(code)
    code2 = """
X_train, X_test, y_train, y_test = train_test_split(X, y)
model.fit(X_train, y_train)
print(accuracy_score(y_train, model.predict(X_train)))
"""
    assert "eval_on_train" in ids_for(code2)


def test_random_split_with_dates():
    code = """
df = pd.read_csv('x.csv', parse_dates=['date'])
X_train, X_test, y_train, y_test = train_test_split(X, y)
model.fit(X_train, y_train)
"""
    assert "random_split_time_data" in ids_for(code)
    code_ok = code.replace("train_test_split(X, y)", "train_test_split(X, y, shuffle=False)")
    assert "random_split_time_data" not in ids_for(code_ok)


def test_kaggle_style_separate_files_is_fine():
    code = """
train = pd.read_csv('train.csv')
test = pd.read_csv('test.csv')
scaler = StandardScaler()
Xtr = scaler.fit_transform(train[cols])
Xte = scaler.transform(test[cols])
model.fit(Xtr, train['y'])
"""
    assert ids_for(code) == set()


def test_magics_do_not_break_parsing():
    nb = ('{"cells":[{"cell_type":"code","source":["%matplotlib inline\\n","!pip install x\\n",'
          '"import pandas as pd"]}],"metadata":{},"nbformat":4,"nbformat_minor":5}')
    cells = parse_notebook_bytes(nb.encode(), "a.ipynb")
    findings, _ = run_code_checks(cells)
    assert not any(f.check_id == "unparsed_cells" for f in findings)


# ----------------------------------------------------------------- data rules
def _toy(n=2000, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    y = (x + rng.normal(scale=1.5, size=n) > 0).astype(int)
    return pd.DataFrame({"x": x, "noise": rng.normal(size=n),
                         "leak": y * 10 + rng.normal(scale=0.1, size=n), "y": y})


def test_near_copy_detected_and_honest_feature_not():
    findings, _ = run_data_checks(_toy(), "y")
    flagged = {c for f in findings if f.check_id == "near_copy_of_target" for c in f.columns}
    assert flagged == {"leak"}


def test_duplicates_detected():
    df = _toy().drop(columns=["leak"])
    df = pd.concat([df, df.sample(300, random_state=1)])
    findings, _ = run_data_checks(df, "y")
    assert "duplicate_rows" in {f.check_id for f in findings}


# ----------------------------------------------------------------- end to end
@pytest.mark.skipif(not (DEMO / "loan_data.csv").exists(), reason="demo data not generated")
def test_demo_leaky_vs_fixed():
    df = pd.read_csv(DEMO / "loan_data.csv")
    leaky = analyze_project((DEMO / "1_leaky_loan_model.ipynb").read_bytes(), "leaky.ipynb", df)
    fixed = analyze_project((DEMO / "2_fixed_loan_model.ipynb").read_bytes(), "fixed.ipynb", df)
    assert leaky.target == "default"
    assert leaky.risk_score >= 40
    assert fixed.risk_score < 10
    leaky_ids = {f.check_id for f in leaky.findings}
    assert {"preprocess_before_split", "selection_before_split", "target_encoding_full",
            "near_copy_of_target", "missingness_leak", "duplicate_rows"} <= leaky_ids
    assert leaky.impact["naive"]["Accuracy"] - leaky.impact["clean"]["Accuracy"] > 0.15
    assert "LeakLens" in leaky.to_markdown() and "<html>" in leaky.to_html()


# ----------------------------------------------------------------- AI reviewer (mocked)
def test_ai_review_parsing(monkeypatch):
    import json
    from leaklens import llm_reviewer
    from leaklens.analyzer import attach_ai_review

    fake = {"summary": "Two leaks.", "verdicts": [{"index": 0, "verdict": "false_positive", "reason": "ok"}],
            "additional": [{"title": "Look-ahead rolling mean", "severity": "high", "cell": 2, "line": 1,
                            "columns": ["sales"], "explanation": "x", "fix": "y", "fix_code": "z"}],
            "fixed_code": "print('fixed')"}
    monkeypatch.setattr(llm_reviewer, "_call", lambda *a, **k: "```json\n" + json.dumps(fake) + "\n```")
    code = "scaler = StandardScaler()\nX = scaler.fit_transform(X)\nX_train, X_test, y_train, y_test = train_test_split(X, y)\nm.fit(X_train, y_train)"
    res = analyze_project(code.encode(), "t.py")
    before = res.risk_score
    review = llm_reviewer.run_ai_review("Groq (free tier)", "key", "nb", "ds", res.findings)
    assert review.ok and review.fixed_code == "print('fixed')"
    attach_ai_review(res, review)
    assert res.findings[-1].source == "llm" and res.findings[-1].severity.value == "High"
    assert res.risk_score == before - 30 + 30          # one rule finding rejected, one AI finding added
    assert res.summary_text() == "Two leaks."


def _houses(with_leak: bool):
    rng = np.random.default_rng(1)
    n = 1500
    df = pd.DataFrame({"sqft": rng.normal(1500, 300, n), "rooms": rng.integers(1, 6, n)})
    df["price"] = df.sqft * 100 + df.rooms * 5000 + rng.normal(0, 20000, n)
    if with_leak:
        df["price_per_sqft"] = df.price / df.sqft
    return df


def test_combination_leak_via_target_name_and_regression_impact():
    code = b"y = df['price']\nX = df.drop(columns=['price'])\nX_train, X_test, y_train, y_test = train_test_split(X, y)\nm.fit(X_train, y_train)\n"
    leaky = analyze_project(code, "r.py", _houses(True))
    assert "target_name_in_feature" in {f.check_id for f in leaky.findings}
    assert leaky.impact["naive"]["R²"] - leaky.impact["clean"]["R²"] > 0.2
    honest = analyze_project(code, "r.py", _houses(False))
    assert honest.risk_score == 0


def test_too_good_finding_without_obvious_column():
    from leaklens.data_checks import too_good_finding
    impact = {"too_good": True, "main_metric": "ROC AUC", "naive": {"ROC AUC": 0.999}, "suspects": [("a", 0.4)]}
    f = too_good_finding(impact, set())
    assert f is not None and f.columns == ["a"]
    assert too_good_finding(impact, {"leak"}) is None


def test_manual_upsampling_before_split():
    code = """
fraud_up = resample(fraud, replace=True, n_samples=len(normal), random_state=0)
df = pd.concat([normal, fraud_up])
X_train, X_test, y_train, y_test = train_test_split(X, y)
model.fit(X_train, y_train)
"""
    assert "resample_before_split" in ids_for(code)


def test_ai_review_switches_model_when_unavailable(monkeypatch):
    import json
    import requests
    from leaklens import llm_reviewer

    calls = []

    def fake_call(provider, model, key, system, user, timeout=180):
        calls.append(model)
        if model == "llama-3.3-70b-versatile":
            resp = requests.Response()
            resp.status_code = 404
            resp._content = b'{"error":{"message":"The model does not exist","code":"model_not_found"}}'
            raise requests.HTTPError(response=resp)
        return json.dumps({"summary": "ok", "verdicts": [], "additional": [], "fixed_code": ""})

    monkeypatch.setattr(llm_reviewer, "_call", fake_call)
    monkeypatch.setattr(llm_reviewer, "list_models", lambda p, k: ["llama-3.1-8b-instant", "openai/gpt-oss-120b"])
    review = llm_reviewer.run_ai_review("Groq (free tier)", "key", "nb", "ds", [], model="llama-3.3-70b-versatile")
    assert review.ok and review.model == "openai/gpt-oss-120b"
    assert calls == ["llama-3.3-70b-versatile", "openai/gpt-oss-120b"]


def test_friendly_error_for_bad_key():
    import requests
    from leaklens.llm_reviewer import friendly_error
    resp = requests.Response()
    resp.status_code = 401
    resp._content = b'{"error":{"message":"Invalid API Key"}}'
    assert "key was rejected" in friendly_error(requests.HTTPError(response=resp))


def test_ai_duplicates_of_rule_findings_are_dropped():
    from leaklens.analyzer import attach_ai_review
    from leaklens.llm_reviewer import AIReview
    from leaklens.models import Finding, Severity
    df = pd.read_csv(DEMO / "loan_data.csv")
    res = analyze_project((DEMO / "1_leaky_loan_model.ipynb").read_bytes(), "leaky.ipynb", df)
    before = len(res.findings)
    dup1 = Finding("ai_x", "Leakage via late_payments_count feature", Severity.HIGH, "AI review", "x", "y",
                   cell=5, line=2, columns=["late_payments_count"], source="llm")
    dup2 = Finding("ai_y", "Leakage via customer_id as predictor", Severity.HIGH, "AI review", "x", "y",
                   cell=5, line=2, source="llm")
    new = Finding("ai_z", "Hyper-parameters tuned on the test set", Severity.HIGH, "AI review", "x", "y",
                  cell=10, line=1, source="llm")
    attach_ai_review(res, AIReview(ok=True, additional=[dup1, dup2, new]))
    assert len(res.findings) == before + 1 and res.findings[-1].title.startswith("Hyper")


# ----------------------------------------------------------------- model checks (insights)
@pytest.mark.skipif(not (DEMO / "loan_data.csv").exists(), reason="demo data not generated")
def test_insights_on_demo():
    df = pd.read_csv(DEMO / "loan_data.csv")
    res = analyze_project((DEMO / "1_leaky_loan_model.ipynb").read_bytes(), "leaky.ipynb", df)
    ins = res.insights
    assert 0 <= ins["health"]["score"] <= 100
    assert any("recovery_amount" in i["title"] for i in ins["health"]["issues"])
    assert 0.0 <= ins["drift"]["auc"] <= 1.0 and ins["drift"]["by"] == "`application_date`"
    assert [c["column"] for c in ins["fairness"]["columns"]] == ["age"]
    assert {"train", "test", "gap", "curve"} <= set(ins["overfitting"])
    assert ins["explain"]["features"][0]["feature"] == "credit_score"
    assert "## Model checks" in res.to_markdown()
    assert res.risk_score == 100          # model checks never change the leakage score


def test_data_health_detects_quality_problems():
    from leaklens.data_checks import run_data_checks
    from leaklens.insights import data_health
    rng = np.random.default_rng(0)
    n = 1000
    df = pd.DataFrame({"x": rng.normal(size=n), "const": 1,
                       "price_txt": [str(v) for v in rng.integers(1, 99, n)],
                       "y": (rng.uniform(size=n) < 0.05).astype(int)})
    df.loc[:30, "price_txt"] = "n/a"
    _, prof = run_data_checks(df, "y")
    titles = " | ".join(i["title"] for i in data_health(df, "y", prof)["issues"])
    assert "only one value" in titles and "numbers stored as text" in titles and "heavily imbalanced" in titles


def test_drift_detects_changing_data():
    from leaklens.data_checks import run_data_checks
    from leaklens.insights import drift_check
    rng = np.random.default_rng(1)
    n = 2000
    dates = pd.date_range("2022-01-01", periods=n, freq="D")
    df = pd.DataFrame({"date": dates.strftime("%Y-%m-%d"), "x": np.r_[rng.normal(0, 1, 1600), rng.normal(3, 1, 400)],
                       "z": rng.normal(size=n), "y": rng.integers(0, 2, n)})
    _, prof = run_data_checks(df, "y")
    d = drift_check(df, "y", prof)
    assert d["auc"] > 0.9 and d["level"] == "strong" and d["top"][0]["column"] == "x"


# ----------------------------------------------------------------- fixed notebook, links, chat
def test_fixed_code_becomes_valid_notebook():
    import json
    import nbformat
    from leaklens.notebook_export import code_to_ipynb
    code = ("import pandas as pd\n\n# ---------\n# Fix 1: drop duplicates\n# ---------\ndf = pd.read_csv('d.csv')\n"
            "df = df.drop_duplicates()\n\n\n# Fix 2: split first\nX_train, X_test = 1, 2\n")
    nb = nbformat.reads(code_to_ipynb(code, "t").decode(), as_version=4)
    nbformat.validate(nb)
    code_cells = [c for c in nb.cells if c.cell_type == "code"]
    assert len(code_cells) >= 3 and "drop_duplicates" in "".join(c.source for c in code_cells)


def test_fetch_only_allows_known_hosts(monkeypatch):
    from leaklens import fetch as F
    for bad in ("http://169.254.169.254/latest", "https://example.com/a.csv", "file:///etc/passwd"):
        with pytest.raises(F.FetchError):
            F.fetch(bad, "dataset")
    seen = {}

    class R:
        def iter_content(self, n):
            yield b"a,b\n1,2\n"

    monkeypatch.setattr(F, "_get", lambda url, auth=None: seen.setdefault("url", url) and R())
    name, data = F.fetch("https://github.com/u/r/blob/main/data/x.csv", "dataset")
    assert seen["url"] == "https://raw.githubusercontent.com/u/r/main/data/x.csv" and name == "x.csv"
    with pytest.raises(F.FetchError):
        F.fetch("https://www.kaggle.com/code/someone/nb", "notebook", "", "")


def test_chat_reply(monkeypatch):
    from leaklens import llm_reviewer
    monkeypatch.setattr(llm_reviewer, "_chat_call", lambda *a, **k: "  Fix the scaler first.  ")
    ok, text = llm_reviewer.chat_reply("Groq (free tier)", "key", "m", "context",
                                       [{"role": "user", "content": "What first?"}])
    assert ok and text == "Fix the scaler first."
    ok, text = llm_reviewer.chat_reply("Groq (free tier)", "", "m", "context", [])
    assert not ok and "API key" in text


# ----------------------------------------------------------------- survey gaps: group split + near-duplicates
SAMPLES = Path(__file__).resolve().parents[1] / "test_samples"


@pytest.mark.skipif(not (SAMPLES / "01_hospital_readmission").exists(), reason="test samples missing")
def test_group_leak_is_pinned_to_the_split_line():
    d = SAMPLES / "01_hospital_readmission"
    df = pd.read_csv(d / "readmission.csv")
    res = analyze_project((d / "readmission_model.ipynb").read_bytes(), "r.ipynb", df)
    g = next(f for f in res.findings if f.check_id == "group_leakage")
    assert g.category == "Code + data" and (g.cell, g.line) == (5, 1)
    assert "patient_id" in g.title and "train_test_split" in g.evidence
    assert "GroupShuffleSplit" in g.fix_code


def test_group_split_cost_without_dates():
    from leaklens.data_checks import group_split_cost, run_data_checks
    rng = np.random.default_rng(3)
    users = rng.integers(0, 150, 3000)
    effect = rng.normal(0, 2.5, 150)
    traits = rng.normal(0, 1, (150, 3))
    df = pd.DataFrame({"user_id": users, "a": traits[users, 0] + rng.normal(0, .05, 3000),
                       "b": traits[users, 1] + rng.normal(0, .05, 3000), "c": rng.normal(size=3000)})
    df["y"] = (effect[users] + df["c"] + rng.normal(0, 1, 3000) > 0).astype(int)
    _, prof = run_data_checks(df, "y")
    assert prof.group_column == "user_id"
    cost = group_split_cost(df, "y", prof, [])
    assert cost["shared"] > 0.9 and cost["random"] - cost["grouped"] > 0.05   # the model recognises users


@pytest.mark.skipif(not (SAMPLES / "07_sensor_near_duplicates").exists(), reason="test samples missing")
def test_near_duplicates_found_and_rescored():
    d = SAMPLES / "07_sensor_near_duplicates"
    df = pd.read_csv(d / "sensor_readings.csv")
    res = analyze_project((d / "machine_failure_model.ipynb").read_bytes(), "m.ipynb", df)
    nd = next(f for f in res.findings if f.check_id == "near_duplicates")
    assert nd.severity.value == "High" and "near-identical twin" in nd.title
    m = res.impact["main_metric"]
    assert res.impact["naive"][m] - res.impact["clean"][m] > 0.05


def test_no_near_duplicate_false_alarms_on_clean_data():
    from leaklens.data_checks import near_duplicate_check, run_data_checks
    df = _toy(3000).drop(columns=["leak"])
    df["z1"], df["z2"] = np.random.default_rng(5).normal(size=(2, 3000))
    _, prof = run_data_checks(df, "y")
    finding, stats = near_duplicate_check(df, "y", prof, [])
    assert finding is None and stats["share"] < 0.02
