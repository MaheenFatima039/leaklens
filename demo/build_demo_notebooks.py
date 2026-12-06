"""Builds (and executes) the two demo notebooks:

  1_leaky_loan_model.ipynb  - typical student notebook with 'amazing' accuracy (full of leakage)
  2_fixed_loan_model.ipynb  - the same task done correctly (honest accuracy)

Run from this folder:  python build_demo_notebooks.py
"""

from pathlib import Path

import nbformat
from nbclient import NotebookClient

HERE = Path(__file__).parent
md = nbformat.v4.new_markdown_cell
code = nbformat.v4.new_code_cell

leaky = nbformat.v4.new_notebook()
leaky.cells = [
    md("# Loan Default Prediction\nPredict whether a loan will default using customer and loan information."),
    code("import pandas as pd\nimport numpy as np\n"
         "from sklearn.preprocessing import StandardScaler\n"
         "from sklearn.feature_selection import SelectKBest, f_classif\n"
         "from sklearn.model_selection import train_test_split\n"
         "from sklearn.ensemble import RandomForestClassifier\n"
         "from sklearn.metrics import accuracy_score, roc_auc_score"),
    code("df = pd.read_csv('loan_data.csv', parse_dates=['application_date'])\nprint(df.shape)\ndf.head()"),
    md("## Data cleaning"),
    code("# fill missing values\n"
         "df['employment_years'] = df['employment_years'].fillna(df['employment_years'].mean())\n"
         "df['recovery_amount'] = df['recovery_amount'].fillna(0)"),
    md("## Feature engineering"),
    code("# average default rate of each city\n"
         "df['city_default_rate'] = df.groupby('city')['default'].transform('mean')"),
    code("y = df['default']\n"
         "X = df.drop(columns=['default', 'loan_id', 'application_date'])\n"
         "X = pd.get_dummies(X, columns=['home_ownership', 'loan_purpose', 'city'])\n"
         "print(X.shape)"),
    code("scaler = StandardScaler()\nX_scaled = scaler.fit_transform(X)"),
    code("selector = SelectKBest(f_classif, k=15)\nX_selected = selector.fit_transform(X_scaled, y)"),
    md("## Train / test split and model"),
    code("X_train, X_test, y_train, y_test = train_test_split(\n"
         "    X_selected, y, test_size=0.2, random_state=42)\n\n"
         "model = RandomForestClassifier(n_estimators=300, random_state=42)\n"
         "model.fit(X_train, y_train)"),
    code("pred = model.predict(X_test)\n"
         "print('Test accuracy:', round(accuracy_score(y_test, pred), 4))\n"
         "print('Test ROC AUC :', round(roc_auc_score(y_test, model.predict_proba(X_test)[:, 1]), 4))"),
    md("**Amazing result!** The model predicts loan defaults almost perfectly. 🎉"),
]

fixed = nbformat.v4.new_notebook()
fixed.cells = [
    md("# Loan Default Prediction (leakage fixed)\n"
       "Same task as the leaky notebook, corrected using the LeakLens report:\n\n"
       "1. Duplicates removed **before** splitting\n"
       "2. Post-outcome columns removed (`late_payments_count`, `recovery_amount`)\n"
       "3. ID columns removed\n"
       "4. **Time-based split**: train on older loans, test on newer loans\n"
       "5. All preprocessing (imputing, scaling, encoding) inside a **Pipeline**, fitted on training data only\n"
       "6. City target-encoding replaced by one-hot encoding inside the Pipeline"),
    code("import pandas as pd\nimport numpy as np\n"
         "from sklearn.compose import ColumnTransformer\n"
         "from sklearn.pipeline import Pipeline\n"
         "from sklearn.impute import SimpleImputer\n"
         "from sklearn.preprocessing import StandardScaler, OneHotEncoder\n"
         "from sklearn.ensemble import RandomForestClassifier\n"
         "from sklearn.metrics import accuracy_score, roc_auc_score"),
    code("df = pd.read_csv('loan_data.csv', parse_dates=['application_date'])\n"
         "df = df.drop_duplicates()                       # FIX 1\n"
         "print(df.shape)"),
    code("TARGET = 'default'\n"
         "LEAKY = ['late_payments_count', 'recovery_amount']   # FIX 2: known only after default\n"
         "IDS = ['loan_id', 'customer_id']                     # FIX 3\n\n"
         "df = df.sort_values('application_date')               # FIX 4: split by time\n"
         "cut = int(len(df) * 0.8)\n"
         "train, test = df.iloc[:cut], df.iloc[cut:]\n"
         "print('train:', train.application_date.min().date(), '->', train.application_date.max().date())\n"
         "print('test :', test.application_date.min().date(), '->', test.application_date.max().date())\n\n"
         "drop = [TARGET, 'application_date'] + LEAKY + IDS\n"
         "X_train, y_train = train.drop(columns=drop), train[TARGET]\n"
         "X_test, y_test = test.drop(columns=drop), test[TARGET]"),
    code("num_cols = X_train.select_dtypes('number').columns.tolist()\n"
         "cat_cols = X_train.select_dtypes(exclude='number').columns.tolist()\n\n"
         "preprocess = ColumnTransformer([                      # FIX 5\n"
         "    ('num', Pipeline([('impute', SimpleImputer(strategy='median')),\n"
         "                      ('scale', StandardScaler())]), num_cols),\n"
         "    ('cat', OneHotEncoder(handle_unknown='ignore'), cat_cols),\n"
         "])\n\n"
         "model = Pipeline([\n"
         "    ('prep', preprocess),\n"
         "    ('rf', RandomForestClassifier(n_estimators=300, min_samples_leaf=5, random_state=42)),\n"
         "])\n"
         "model.fit(X_train, y_train)"),
    code("pred = model.predict(X_test)\n"
         "print('Baseline (always predict no default):', round(1 - y_test.mean(), 4))\n"
         "print('Test accuracy:', round(accuracy_score(y_test, pred), 4))\n"
         "print('Test ROC AUC :', round(roc_auc_score(y_test, model.predict_proba(X_test)[:, 1]), 4))"),
    md("This is the **honest** performance on future loans the model has never seen. "
       "Lower than the leaky notebook, but it is the number that would hold up in real use."),
]

for nb, name in [(leaky, "1_leaky_loan_model.ipynb"), (fixed, "2_fixed_loan_model.ipynb")]:
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    NotebookClient(nb, timeout=300, kernel_name="python3", resources={"metadata": {"path": str(HERE)}}).execute()
    nbformat.write(nb, HERE / name)
    print("wrote", name)
