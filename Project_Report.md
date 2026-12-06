# LeakLens: An AI-Assisted Data Leakage Detector for Machine-Learning Notebooks

**Term Project: Option 2 (AI-Based Data Science Tool)**

---

## 1. Abstract

Data leakage happens when information that will not be available at prediction time, or information from the
test set, is used while training a machine-learning model. The model then reports an excellent score that it cannot
reproduce on real data. LeakLens is a web tool that takes a Jupyter notebook and its dataset and
(1) statically analyses the code for leakage patterns, (2) statistically analyses the dataset for leaky columns,
duplicates and group overlap, (3) measures how much the leakage inflates the score by training a model with and without
the leaks, and (4) optionally uses a Large Language Model (LLM) to confirm findings, find additional leaks, explain them in
plain language and rewrite the code correctly. On the included demo, a notebook that claims **100% accuracy** is shown to
contain 10 leakage problems; the honest accuracy is about **73%**.

## 2. Problem Statement

Data leakage is one of the most common and most damaging mistakes in applied machine learning:

* A survey by Kapoor & Narayanan (2023) found leakage in **294 published papers across 17 scientific fields**, and once
  the leakage was corrected, complex ML models no longer beat simple older models.
* Yang et al. (2022) statically analysed public notebooks and found leakage to be **widespread** in data-science code,
  including tutorials and popular Kaggle notebooks.

Leakage is hard to spot by eye because the code runs without errors and the score looks *better*, not worse. Students
and junior data scientists especially do not notice it, and reviewers rarely have time to read every line.

**Goal:** build a tool that automatically finds leakage in a notebook *and* its data, shows how much it matters, and
explains how to fix it in language a beginner understands.

## 3. Existing Tools and the Gap

| Tool / approach | What it does | What is missing |
|---|---|---|
| Static analysers from research (Yang et al., ASE 2022; Subotić et al., NBLyzer) | Data-flow analysis of notebook code to detect pre-processing and overlap leakage | Code only: they cannot see a leaky **column** in the data; no measurement of impact; technical output |
| LeakageDetector VS Code extension (AlOmar et al., 2025) | Brings static leakage detection and quick fixes into VS Code | Code only; needs a developer setup; no data checks |
| Data-validation libraries (e.g. Deepchecks) | Data checks such as train/test sample mix and feature-label correlation | Data only: do not read the notebook, so they miss "scaler fitted before split", target encoding, fit on test |
| Manual code review / ChatGPT | Can spot leaks if the reviewer knows what to look for | Not systematic, does not look at the data or measure the effect, can hallucinate |

**Gap filled by LeakLens:** a single, beginner-friendly tool that combines **code analysis + data analysis +
impact measurement + LLM explanation and repair**. It also cross-checks code against data: a leaky column that the
notebook already drops is reported as "already handled" instead of being a false alarm.

## 4. Proposed Solution / Methodology

### 4.1 Architecture

```
 notebook (.ipynb/.py) ─► Notebook parser ─► Code checks (AST event timeline + 10 rules) ─┐
                                                                                           ├─► Analyzer ─► Risk score
 dataset (.csv/.xlsx) ──► Data checks (8 statistical tests) ─► Impact test ───────────────┘       │        Report
                                                                                                  ▼
                                                          LLM reviewer (Groq / OpenAI / Claude / Gemini)
                                                          confirm · find more · explain · rewrite code
```

### 4.2 Code analysis (no code is executed)

Each cell is parsed into a Python **Abstract Syntax Tree**. The analyser records an ordered timeline of events:
transformer created, `fit`/`fit_transform` called, data split, cross-validation, metric computed, `fillna` with a
statistic, `groupby` on the target, and so on. The first point where training data exists (a `train_test_split`,
a cross-validation call or the first variable named `*train*`) is the **split boundary**. Rules then check the
timeline:

| Rule | Leak detected | Severity |
|---|---|---|
| R1 | Scaler / imputer / encoder / PCA fitted before the split (or on the full `X` after it) | High |
| R2 | Feature selection (SelectKBest, RFE, mutual information ...) before the split | High |
| R3 | SMOTE / random over-sampling before the split | High |
| R4 | `fit` / `fit_transform` on test or validation data | High |
| R5 | Target column not removed from `X` | High |
| R6 | Target (mean) encoding using all rows | High |
| R7 | `fillna(mean/median)` or manual scaling on all rows | Medium |
| R8 | Shuffled split or K-Fold when the data has dates | Medium |
| R9 | Model scored only on training data | Medium |
| R10 | No hold-out set at all | Medium |

The target column is detected automatically from statements such as `y = df['default']`, including constants
(`TARGET = 'default'`) and tuple assignments.

### 4.3 Data analysis (8 checks)

1. **Single-feature power test:** for every column, a depth-4 decision tree is trained on *that column only*
   with 3-fold cross-validation. ROC AUC ≥ 0.97 (or R² ≥ 0.95) means "almost a copy of the target" (High);
   ≥ 0.90 means "suspiciously strong" (Medium).
2. **Missingness leak:** ROC AUC of the indicator "is this value missing?" against the target.
3. **Duplicate rows:** counted, plus a simulated 80/20 split to report the % of test rows with an exact twin in train.
4. **Group leakage:** columns such as `customer_id` with repeated values; reports the % of test rows whose entity is
   also in train.
5. **ID columns** and **date columns** are detected from names, uniqueness and formats.
6. **Suspicious names** (e.g. *recovery*, *late*, *refund*, *closed*) are flagged at Low severity.
7. **Target name inside a feature name** (e.g. `price_per_sqft` when predicting `price`): catches leaks that only
   work in combination with other columns and are invisible to the single-feature test (Medium).
8. **Too good to be true:** if a standard model on the raw data reaches ROC AUC ≥ 0.99 (or R² ≥ 0.97) and nothing
   else explains it, permutation importance lists the columns the model relies on (Medium).

### 4.4 Impact test

The same Histogram Gradient Boosting model is trained twice:

* **Leaky setup:** all columns, duplicates kept, random split (what a careless notebook does).
* **Clean setup:** leaky and ID columns removed, duplicates removed, and a time-based split (if there is a date
  column) or group split (if there is an entity column).

The difference between the two scores is the part of the reported performance that comes from leakage.

### 4.5 AI reviewer (LLM)

The numbered notebook, a dataset summary (types, missing %, examples, single-feature scores) and the rule findings
are sent to an LLM with a structured prompt. The model returns JSON with: a verdict for every rule finding
(*confirmed / false positive / uncertain*), **additional** leaks the rules cannot express (look-ahead rolling features,
tuning on the test set, concatenating train and test before preprocessing ...), a plain-English summary and a fully
corrected script. Findings rejected by the AI are removed from the risk score but still shown. The tool works fully
**offline without an API key**; the AI layer is an enhancement. Four providers are supported through plain HTTPS,
including Groq's free tier.

### 4.6 Risk score

Each active finding adds 30 (High), 12 (Medium) or 4 (Low) points, capped at 100.
0 = no leakage found, 1–9 = low, 10–39 = some risk, 40+ = high risk.

## 5. Implementation

| Part | Technology |
|---|---|
| User interface | Streamlit (upload, target selection, gauge, tabs, downloads), Plotly charts |
| Code analysis | Python `ast` module |
| Data analysis and impact test | pandas, NumPy, scikit-learn |
| AI reviewer | Groq / OpenAI / Anthropic / Gemini REST APIs via `requests` |
| Reports | Markdown and styled HTML export |
| Testing | pytest (unit tests for every rule + end-to-end demo test + mocked AI test) |

Main features of the app: upload `.ipynb`/`.py` and CSV/Excel/Parquet/JSON; automatic target detection; risk
gauge with High/Medium/Low counts; findings with plain explanations, evidence and corrected code; notebook view
with problem lines marked; feature-strength chart; impact chart; AI-corrected code download; HTML and Markdown
report download; one-click demo.

## 6. Evaluation

### 6.1 Demo case study (synthetic loan-default data, 4,280 rows)

The dataset contains planted leaks: `late_payments_count` and `recovery_amount` are only known *after* a default,
7% of rows are duplicated, customers have several loans, and default rates change over time.

| | Leaky notebook | Fixed notebook |
|---|---|---|
| Accuracy reported by the notebook | **1.000** | **0.726** (baseline 0.678) |
| ROC AUC reported by the notebook | 1.000 | 0.776 |
| LeakLens risk score | **100 / 100** (7 High, 3 Medium) | **0 / 100** |
| Dataset traps already handled by the notebook | 1 | 6 |
| Impact test (leaky → clean accuracy) | 1.000 → 0.733 | same dataset |

All 10 problems in the leaky notebook were found: scaler before split, feature selection before split, target
encoding on all rows, two post-outcome columns, missingness leak, duplicates, full-data `fillna`, random split on
dated data and customer overlap. The fixed notebook produced **no false alarms**.

### 6.2 Automated tests

The test suite covers every code rule with positive and negative examples (for example, the safe Kaggle pattern of
separate `train.csv`/`test.csv` files must **not** be flagged, and `shuffle=False` must silence the time-split rule),
the data checks on toy data (including a regression case where `price_per_sqft` leaks `price`: R² falls from
0.993 to 0.606 once it is removed, and the same data without that column gets a risk score of 0), the full demo,
and the AI response parser with a mocked LLM. All 17 tests pass.

## 7. Limitations

* Static analysis follows common coding patterns; heavily wrapped or unusual code may be missed (the AI reviewer
  reduces this).
* A very strong feature is not always a leak; LeakLens flags it for a human decision.
* The impact test uses a standard model and split, not the user's exact pipeline.
* The AI reviewer can make mistakes, so its output is labelled and its corrected code should be reviewed.

## 8. Future Work

* Run the user's notebook in a sandbox to re-compute their exact score after automatic fixes.
* Detect look-ahead in time-series features (`shift`, `rolling`) using data-flow analysis.
* A VS Code / JupyterLab extension that warns while the user is typing.
* Support for deep-learning pipelines (PyTorch / TensorFlow data loaders).

## 9. How to Run

**Live app:** https://leaklens-ttds.streamlit.app  
**Source code:** https://github.com/MaheenFatima039/leaklens

```bash
pip install -r requirements.txt
streamlit run app.py        # or double-click run_app.bat on Windows
```

Click **Leaky sample**, then **Run leakage audit**. To enable the AI reviewer, paste a (free) Groq API key under **AI settings**.

## 10. References

1. Kapoor, S., & Narayanan, A. (2023). Leakage and the reproducibility crisis in machine-learning-based science. *Patterns*, 4(9), 100804. https://doi.org/10.1016/j.patter.2023.100804
2. Yang, C., Brower-Sinning, R. A., Lewis, G. A., & Kästner, C. (2022). Data Leakage in Notebooks: Static Detection and Better Processes. *Proc. 37th IEEE/ACM ASE*. arXiv:2209.03345
3. Subotić, P., Bojanić, U., & Stojić, M. (2022). Statically Detecting Data Leakages in Data Science Code. *SOAP 2022*, Microsoft Research.
4. AlOmar, E. A., et al. (2025). LeakageDetector: An open source data leakage analysis tool in machine learning pipelines.
5. Kaufman, S., Rosset, S., Perlich, C., & Stitelman, O. (2012). Leakage in data mining: Formulation, detection, and avoidance. *ACM TKDD*, 6(4).
6. scikit-learn documentation: "Common pitfalls and recommended practices: Data leakage".
