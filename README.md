# 🔍 LeakLens: AI Data Leakage Detector

**LeakLens finds the hidden mistakes that make a machine-learning model look better than it really is.**

**Live app:** https://leaklens-ttds.streamlit.app

You upload a Jupyter notebook and its dataset. LeakLens:

1. **Reads the code** and finds leakage mistakes (scaling before the split, fitting on test data, target encoding on all rows, ...).
2. **Checks the data** for columns that give away the answer, duplicate rows, the same customer in train and test, and more.
3. **Measures the damage** by training the same model with and without the leaks (the *impact test*), so you can see how much of the score is fake.
4. **Explains everything in simple words** and gives corrected code for every problem.
5. **(Optional) AI reviewer:** an LLM double-checks every finding, looks for leaks the rules cannot see, and rewrites the notebook correctly.

### New in v1.1: model checks and AI tools

| Tab | What it tells you |
|---|---|
| **Data health** | A 0-100 score for missing values, constant columns, numbers stored as text, extreme outliers and class imbalance |
| **Drift** | Adversarial validation: a model tries to tell the oldest 80% of rows from the newest 20%. If it can, the future looks different from the past |
| **Fairness** | Finds sensitive columns (gender, age, race, religion, marital status ...) and compares the model's prediction rate and accuracy per group, using the four-fifths rule |
| **Model check** | Training vs test score of a regularised reference model (overfitting), a learning curve (would more data help?) and SHAP explanations of what drives the predictions |
| **Ask AI** | Chat with the AI about your audit: "Which leak should I fix first?", "Write the corrected pipeline" |
| **Fixed code** | Download the AI-corrected notebook as a ready-to-run **.ipynb** (or .py) |
| **Load from a link** | Audit a notebook and dataset straight from GitHub, or from Kaggle with a Kaggle API key |

### New in v1.2: the two biggest gaps in existing leakage tools

A survey of 14 existing detectors (static analysers, IDE plugins, Deepchecks, cleanlab, DataRobot, H2O, SageMaker ...) found that
**none checks for group leakage**, and **none reads the code and the data together and measures the cost of a leak**.
LeakLens now does both:

| Check | What it does |
|---|---|
| **Group split check (code + data)** | When the data has a column like `patient_id` or `customer_id` and the notebook splits rows at random, LeakLens points to the exact split line, measures the score with a random split vs a group split, and gives `GroupShuffleSplit` / `GroupKFold` code |
| **Near-duplicates across the split** | After exact duplicates are removed, finds test rows that are almost identical to a training row (re-logged readings, copied records), then re-scores the model on test rows without a twin to show the honest number |

Fairness, overfitting and SHAP all run on the **leak-free** model from the impact test, so they describe an honest model. They never change the leakage risk score.

> Demo: the included "leaky" notebook reports **100% accuracy**. LeakLens finds 10 problems and shows the honest accuracy is about **73%**.

---

## What is data leakage?

It is like a student who gets the exam questions the night before: a perfect score that means nothing.
In ML, leakage happens when information the model should **not** have (test data, or facts known only *after* the outcome) sneaks into training.
The notebook shows great accuracy, but the model fails on real data.

## What LeakLens checks

| # | Check | Type | Severity |
|---|-------|------|----------|
| 1 | Scaler / imputer / encoder / PCA fitted before the train-test split | Code | High |
| 2 | Feature selection (SelectKBest, RFE, ...) using all rows | Code | High |
| 3 | SMOTE / over-sampling before the split | Code | High |
| 4 | `fit` / `fit_transform` called on the test set | Code | High |
| 5 | Target column left inside `X` | Code | High |
| 6 | Target (mean) encoding computed on the full dataset | Code | High |
| 7 | Missing values filled with full-data mean/median; manual scaling on all rows | Code | Medium |
| 8 | Random split / K-Fold on time-ordered data | Code | Medium |
| 9 | Model evaluated only on its training data / no hold-out set | Code | Medium |
| 10 | A column that almost perfectly predicts the target on its own | Data | High / Medium |
| 11 | "Is this value missing?" reveals the target | Data | High / Medium |
| 12 | Duplicate rows (with % of test rows that have a twin in train) | Data | High / Medium |
| 13 | Same customer / patient / user in train and test (group leakage) | Data | Medium |
| 14 | Row-ID columns used as features | Data | Low |
| 15 | Column names that suggest "recorded after the outcome" | Data | Low |
| 15b | Random split that ignores a group column, pinned to the split line with its score cost | Code + data | Medium |
| 15c | Near-duplicate rows across train and test, with an honest re-score | Data | High / Medium |
| 16 | Feature name contains the target's name (e.g. `price_per_sqft` for `price`) | Data | Medium |
| 17 | A standard model is "too good to be true" (permutation importance shows what it relies on) | Data | Medium |
| + | Anything else the AI reviewer finds (look-ahead features, tuning on test, ...) | AI | any |

Data problems that the notebook already handles (for example, it drops the leaky column or removes duplicates first) are shown separately as **"already handled"**, so they don't count against the notebook.

## How it works

```
 notebook.ipynb ──► notebook_parser ──► code_checks (AST timeline + rules) ─┐
                                                                            ├─► analyzer ─► risk score, report
 dataset.csv ─────► data_checks (single-feature tests, duplicates, groups) ─┤        │
                    impact_test (leaky vs clean model) ─────────────────────┘        ▼
                                                                    llm_reviewer (optional AI review)
```

* **Code checks** never run your notebook. They parse it into a Python syntax tree, record events in order
  (*scaler fitted*, *data split*, *metric computed* ...) and apply rules to that timeline.
* **Data checks** train a tiny decision tree on **each column alone** with cross-validation. A single column
  with ROC AUC ≈ 1.0 is almost always a leak.
* **Impact test** trains a gradient-boosting model twice: *leaky setup* (all columns, duplicates, random split)
  vs *clean setup* (leaks removed, duplicates removed, time-based or group split). The gap is the fake part of the score.
* **AI reviewer** sends the numbered notebook, a dataset summary and the rule findings to an LLM (Groq, OpenAI,
  Claude or Gemini). It confirms or rejects each finding, adds new ones, writes a plain-language summary and a corrected script.
  Everything except the AI review works offline without any API key.

## Run it on your computer (Windows)

**Easiest:** double-click `run_app.bat`. It installs the requirements and opens the app in your browser.

**Or manually:**

```bash
cd "E:\TTDS Project"
pip install -r requirements.txt
streamlit run app.py
```

Then click **Leaky sample** and **Run leakage audit**, or upload your own notebook and CSV.

### Turn on the AI reviewer and chat (optional)

1. Get a free API key from <https://console.groq.com> (or use an OpenAI / Anthropic / Gemini key).
2. Paste it under **AI settings** (top right of the app), **or** copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml` and put the key there.

### Load notebooks from Kaggle (optional)

GitHub links work without any setup. For Kaggle links, add your Kaggle username and API key under **AI settings**,
or add `KAGGLE_USERNAME` and `KAGGLE_KEY` to `.streamlit/secrets.toml` (Kaggle > Settings > API > Create New Token).

## Deploy online (free)

1. Push this folder to a GitHub repository (`secrets.toml` is git-ignored, so your key stays private).
2. Go to <https://share.streamlit.io>, choose the repo and `app.py`, and click **Deploy**.
3. In the app's **Settings → Secrets**, add `GROQ_API_KEY = "..."`.

The key stays on the server and is never shown in the app. Visitors get the AI review automatically and can
optionally paste their own key under **AI settings**. Without any key, all rule-based checks still work.

## Project structure

```
TTDS Project/
├── app.py                       Streamlit user interface
├── gauge.py                     animated speed-test style result dial
├── leaklens/
│   ├── notebook_parser.py       reads .ipynb / .py into code cells
│   ├── code_checks.py           AST-based leakage rules for code
│   ├── data_checks.py           dataset checks + impact test
│   ├── llm_reviewer.py          AI reviewer (Groq / OpenAI / Claude / Gemini)
│   ├── analyzer.py              runs everything, risk score, HTML/Markdown report
│   ├── insights.py              data health, drift, fairness, overfitting, SHAP
│   ├── fetch.py                 safe loading from GitHub / Kaggle links
│   ├── notebook_export.py       AI-corrected code -> .ipynb
│   └── models.py                Finding and Severity classes
├── demo/
│   ├── loan_data.csv            synthetic loan data with planted leaks
│   ├── 1_leaky_loan_model.ipynb notebook with 100% (fake) accuracy
│   ├── 2_fixed_loan_model.ipynb same task done correctly (~73%)
│   ├── make_demo_data.py        regenerates the CSV
│   └── build_demo_notebooks.py  regenerates and runs both notebooks
├── tests/test_leaklens.py       automated tests (python -m pytest -q)
├── Project_Report.md            term-project report
├── requirements.txt
└── run_app.bat                  one-click start on Windows
```

## Run the tests

```bash
python -m pytest -q
```

## Limitations

* Code checks are static: unusual coding styles (custom wrapper functions, variables named very differently) can be missed. The AI reviewer covers many of these cases.
* "Suspiciously strong" columns are flagged for a human to judge. A genuinely powerful feature can be legitimate.
* Large datasets are sampled to 20,000 rows for the data checks to keep the app fast.
