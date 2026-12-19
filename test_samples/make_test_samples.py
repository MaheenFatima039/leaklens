"""Builds 6 test projects for LeakLens (5 with planted leakage + 1 clean control).

Each folder gets a CSV dataset and a notebook that makes typical mistakes.
Run from this folder:   python make_test_samples.py
(Needs pandas, numpy, scikit-learn, nbformat, nbclient, ipykernel.)
"""

from pathlib import Path

import nbformat
import numpy as np
import pandas as pd
from nbclient import NotebookClient

HERE = Path(__file__).parent
md, code = nbformat.v4.new_markdown_cell, nbformat.v4.new_code_cell


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def save(folder: str, csv_name: str, df: pd.DataFrame, cells: list, nb_name: str, execute=True):
    d = HERE / folder
    d.mkdir(exist_ok=True)
    df.to_csv(d / csv_name, index=False)
    nb = nbformat.v4.new_notebook()
    nb.cells = cells
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    if execute:
        NotebookClient(nb, timeout=600, kernel_name="python3", resources={"metadata": {"path": str(d)}}).execute()
    nbformat.write(nb, d / nb_name)
    print(f"{folder}: {len(df):,} rows -> {csv_name}, {nb_name}")


# =============================================================================
# 1. Hospital readmission (classification)
# =============================================================================
def hospital():
    rng = np.random.default_rng(11)
    n, n_pat = 3500, 2200
    pid = rng.integers(500000, 500000 + n_pat, n)
    frail = {p: rng.normal(0, 0.7) for p in np.unique(pid)}
    date = pd.to_datetime("2022-01-01") + pd.to_timedelta(rng.integers(0, 3 * 365, n), unit="D")
    age = rng.integers(25, 92, n)
    n_diag = rng.integers(1, 16, n)
    n_med = rng.integers(1, 40, n)
    los = rng.integers(1, 15, n)
    prior = rng.poisson(0.8, n)
    hba1c = np.round(rng.normal(7.2, 1.4, n), 1)
    insurance = rng.choice(["Private", "Government", "Self-pay"], n, p=[0.5, 0.4, 0.1])
    discharge = rng.choice(["Home", "Nursing facility", "Rehab"], n, p=[0.7, 0.2, 0.1])
    logit = (-2.6 + 0.025 * (age - 60) + 0.09 * n_diag + 0.35 * prior + 0.06 * los
             + 0.4 * (discharge == "Nursing facility") + 0.2 * (hba1c - 7.2)
             + np.array([frail[p] for p in pid]))
    y = (rng.uniform(size=n) < sigmoid(logit)).astype(int)
    df = pd.DataFrame({
        "admission_id": [f"ADM{70000 + i}" for i in range(n)], "patient_id": pid,
        "admit_date": date.strftime("%Y-%m-%d"), "age": age,
        "gender": rng.choice(["F", "M"], n), "num_diagnoses": n_diag, "num_medications": n_med,
        "length_of_stay": los, "prior_admissions": prior, "hba1c": hba1c, "insurance": insurance,
        "discharge_to": discharge,
        # LEAK: counted during the 30 days AFTER discharge (readmitted patients have many visits)
        "followup_visits_30d": np.where(y == 1, rng.poisson(3, n) + 1, rng.poisson(0.3, n)),
        # LEAK: only exists if the patient was readmitted
        "readmission_cost": np.where(y == 1, np.round(rng.uniform(2000, 30000, n), -1), np.nan),
        "readmitted_30d": y,
    })
    df.loc[rng.choice(n, 250, replace=False), "hba1c"] = np.nan
    cells = [
        md("# Predicting 30-day hospital readmission"),
        code("import pandas as pd\nfrom sklearn.model_selection import train_test_split\n"
             "from sklearn.ensemble import RandomForestClassifier\nfrom sklearn.metrics import accuracy_score, roc_auc_score"),
        code("df = pd.read_csv('readmission.csv', parse_dates=['admit_date'])\ndf.head()"),
        code("df['hba1c'] = df['hba1c'].fillna(df['hba1c'].median())\n"
             "df['readmission_cost'] = df['readmission_cost'].fillna(0)"),
        code("y = df['readmitted_30d']\n"
             "X = df.drop(columns=['admission_id', 'admit_date'])     # forgot to drop the target!\n"
             "X = pd.get_dummies(X, columns=['gender', 'insurance', 'discharge_to'])"),
        code("X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)\n"
             "model = RandomForestClassifier(n_estimators=200, random_state=0)\nmodel.fit(X_train, y_train)\n"
             "print('Accuracy:', accuracy_score(y_test, model.predict(X_test)))\n"
             "print('ROC AUC :', roc_auc_score(y_test, model.predict_proba(X_test)[:, 1]))"),
    ]
    save("01_hospital_readmission", "readmission.csv", df, cells, "readmission_model.ipynb")


# =============================================================================
# 2. House prices (regression)
# =============================================================================
def houses():
    rng = np.random.default_rng(22)
    n = 2500
    hood = rng.choice(["Gulberg", "DHA", "Johar Town", "Model Town", "Bahria", "Iqbal Town"], n)
    hood_eff = {"Gulberg": 60000, "DHA": 120000, "Johar Town": 20000, "Model Town": 50000,
                "Bahria": 40000, "Iqbal Town": 0}
    sqft = np.round(rng.normal(1800, 500, n).clip(500, 5000))
    beds = rng.integers(1, 7, n)
    baths = np.clip(beds - rng.integers(0, 2, n), 1, None)
    year = rng.integers(1965, 2024, n)
    garage = rng.integers(0, 3, n)
    cond = rng.integers(1, 6, n)
    price = (40000 + 95 * sqft + 9000 * beds + 7000 * baths + 900 * (year - 1965) + 12000 * garage
             + 8000 * cond + np.array([hood_eff[h] for h in hood]) + rng.normal(0, 45000, n)).round(-2)
    df = pd.DataFrame({
        "house_id": np.arange(1, n + 1), "neighborhood": hood, "sqft": sqft, "bedrooms": beds,
        "bathrooms": baths, "year_built": year, "garage_spaces": garage, "condition": cond,
        "lot_size": np.round(sqft * rng.uniform(1.2, 3.0, n)),
        # LEAK: tax value is assessed AFTER the sale, from the sale price
        "tax_assessed_value": (price * 0.92 + rng.normal(0, 4000, n)).round(-2),
        # LEAK: calculated from the target
        "price_per_sqft": (price / sqft).round(2),
        "price": price,
    })
    df = pd.concat([df, df.sample(frac=0.06, random_state=1)]).sample(frac=1, random_state=2).reset_index(drop=True)
    cells = [
        md("# House price prediction"),
        code("import pandas as pd\nfrom sklearn.preprocessing import MinMaxScaler\n"
             "from sklearn.model_selection import train_test_split\nfrom sklearn.ensemble import RandomForestRegressor\n"
             "from sklearn.metrics import r2_score"),
        code("df = pd.read_csv('house_prices.csv')\n"
             "df['neighborhood_avg_price'] = df.groupby('neighborhood')['price'].transform('mean')\n"
             "df = pd.get_dummies(df, columns=['neighborhood'])"),
        code("y = df['price']\nX = df.drop(columns=['price', 'house_id'])\n"
             "scaler = MinMaxScaler()\nX = scaler.fit_transform(X)"),
        code("X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=1)\n"
             "model = RandomForestRegressor(n_estimators=200, random_state=1)\nmodel.fit(X_train, y_train)\n"
             "print('R2:', r2_score(y_test, model.predict(X_test)))"),
    ]
    save("02_house_prices", "house_prices.csv", df, cells, "house_price_model.ipynb")


# =============================================================================
# 3. Telecom customer churn (classification)
# =============================================================================
def churn():
    rng = np.random.default_rng(33)
    n = 4000
    tenure = rng.integers(1, 73, n)
    monthly = np.round(rng.uniform(18, 120, n), 2)
    contract = rng.choice(["Month-to-month", "One year", "Two year"], n, p=[0.55, 0.25, 0.2])
    calls = rng.poisson(1.5, n)
    internet = rng.choice(["Fiber", "DSL", "None"], n, p=[0.45, 0.4, 0.15])
    payment = rng.choice(["Card", "Bank transfer", "Cash", "Easypaisa"], n)
    logit = (-1.4 - 0.035 * tenure + 0.012 * (monthly - 65) + 0.35 * calls
             + 1.0 * (contract == "Month-to-month") - 0.8 * (contract == "Two year") + 0.35 * (internet == "Fiber"))
    y = (rng.uniform(size=n) < sigmoid(logit)).astype(int)
    status = np.where(y == 1, rng.choice(["closed", "suspended"], n, p=[0.93, 0.07]),
                      rng.choice(["active", "suspended"], n, p=[0.97, 0.03]))
    reasons = rng.choice(["Price", "Network quality", "Moved", "Competitor offer", "Support"], n)
    signup = pd.to_datetime("2024-12-01") - pd.to_timedelta(tenure * 30, unit="D")
    df = pd.DataFrame({
        "customer_id": [f"CUST-{i:05d}" for i in range(n)], "signup_date": signup.strftime("%Y-%m-%d"),
        "tenure_months": tenure, "monthly_charges": monthly,
        "total_charges": np.round(monthly * tenure * rng.uniform(0.95, 1.05, n), 2),
        "contract": contract, "payment_method": payment, "internet_service": internet,
        "support_calls": calls,
        # LEAK: status is updated when the customer leaves
        "account_status": status,
        # LEAK: only filled in for customers who left
        "cancellation_reason": np.where(y == 1, reasons, None),
        "churned": y,
    })
    df.loc[rng.choice(n, 200, replace=False), "total_charges"] = np.nan
    cells = [
        md("# Customer churn prediction"),
        code("import pandas as pd\nfrom sklearn.impute import SimpleImputer\n"
             "from sklearn.feature_selection import SelectKBest, f_classif\n"
             "from sklearn.model_selection import train_test_split\nfrom sklearn.linear_model import LogisticRegression\n"
             "from sklearn.metrics import accuracy_score"),
        code("df = pd.read_csv('telecom_churn.csv')\n"
             "df['cancellation_reason'] = df['cancellation_reason'].fillna('none')\n"
             "X = pd.get_dummies(df.drop(columns=['customer_id', 'signup_date', 'churned']), dtype=float)\n"
             "y = df['churned']"),
        code("imputer = SimpleImputer(strategy='mean')\nX_imp = imputer.fit_transform(X)\n\n"
             "selector = SelectKBest(f_classif, k=10)\nX_best = selector.fit_transform(X_imp, y)"),
        code("X_train, X_test, y_train, y_test = train_test_split(X_best, y, test_size=0.25, random_state=7)\n"
             "model = LogisticRegression(max_iter=2000)\nmodel.fit(X_train, y_train)\n"
             "print('Accuracy:', accuracy_score(y_train, model.predict(X_train)))"),
    ]
    save("03_customer_churn", "telecom_churn.csv", df, cells, "churn_model.ipynb")


# =============================================================================
# 4. Store sales forecasting (time series regression)
# =============================================================================
def sales():
    rng = np.random.default_rng(44)
    stores = [f"S{i:02d}" for i in range(1, 11)]
    dates = pd.date_range("2023-01-01", "2024-12-31", freq="D")
    rows = []
    for s in stores:
        base = rng.uniform(800, 2500)
        level = 0.0
        for d in dates:
            level = 0.9 * level + rng.normal(0, 60)
            promo = int(rng.uniform() < 0.15)
            holiday = int(d.month == 12 and d.day > 20 or rng.uniform() < 0.02)
            temp = 22 + 12 * np.sin((d.dayofyear - 100) / 365 * 2 * np.pi) + rng.normal(0, 3)
            sales_v = (base + level + 250 * promo + 300 * holiday + (180 if d.dayofweek >= 5 else 0)
                       + 0.05 * base * (d.year - 2023) + rng.normal(0, 120))
            rows.append((d, s, d.dayofweek, promo, holiday, round(temp, 1), round(max(sales_v, 0), 2)))
    df = pd.DataFrame(rows, columns=["date", "store_id", "day_of_week", "promo", "holiday", "temperature", "sales"])
    # LEAK: total of the WHOLE month, only known after the month ends (includes future days)
    df["month_total_sales"] = df.groupby(["store_id", df["date"].dt.to_period("M")])["sales"].transform("sum").round(2)
    # LEAK: tomorrow's sales accidentally shifted the wrong way
    df["sales_next_day"] = df.groupby("store_id")["sales"].shift(-1)
    df["date"] = df["date"].dt.strftime("%Y-%m-%d")
    cells = [
        md("# Daily store sales forecasting"),
        code("import pandas as pd\nfrom sklearn.preprocessing import StandardScaler\n"
             "from sklearn.model_selection import train_test_split, KFold, cross_val_score\n"
             "from sklearn.ensemble import RandomForestRegressor\nfrom sklearn.metrics import r2_score"),
        code("df = pd.read_csv('store_sales.csv', parse_dates=['date'])\n"
             "df['sales_rolling_7'] = df.groupby('store_id')['sales'].transform(lambda s: s.rolling(7, center=True, min_periods=1).mean())\n"
             "df['sales_next_day'] = df['sales_next_day'].fillna(df['sales_next_day'].mean())\n"
             "df['store'] = df['store_id'].str[1:].astype(int)"),
        code("y = df['sales']\n"
             "X = df.drop(columns=['sales', 'date', 'store_id'])\n"
             "scaler = StandardScaler()\nX = scaler.fit_transform(X)"),
        code("cv = KFold(n_splits=5, shuffle=True, random_state=0)\n"
             "print('CV R2:', cross_val_score(RandomForestRegressor(n_estimators=100, random_state=0), X, y, cv=cv, scoring='r2').mean())\n\n"
             "X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)\n"
             "model = RandomForestRegressor(n_estimators=100, random_state=0).fit(X_train, y_train)\n"
             "print('Test R2:', r2_score(y_test, model.predict(X_test)))"),
    ]
    save("04_store_sales_forecast", "store_sales.csv", df, cells, "sales_forecast.ipynb")


# =============================================================================
# 5. Credit card fraud (imbalanced classification)
# =============================================================================
def fraud():
    rng = np.random.default_rng(55)
    n, n_cards = 6000, 1500
    card = rng.integers(4000, 4000 + n_cards, n)
    ts = pd.to_datetime("2024-01-01") + pd.to_timedelta(rng.integers(0, 365 * 24 * 60, n), unit="min")
    amount = np.round(rng.lognormal(3.6, 1.1, n), 2)
    online = rng.integers(0, 2, n)
    dist = np.round(rng.exponential(12, n), 1)
    hour = ts.hour
    mcc = rng.choice(["grocery", "fuel", "electronics", "travel", "restaurants", "online_gaming"], n)
    logit = (-4.6 + 0.45 * np.log1p(amount) / 2 + 0.9 * online + 0.03 * dist + 0.7 * ((hour < 5) | (hour > 23))
             + 0.8 * np.isin(mcc, ["electronics", "online_gaming"]))
    y = (rng.uniform(size=n) < sigmoid(logit)).astype(int)
    df = pd.DataFrame({
        "transaction_id": [f"T{900000 + i}" for i in range(n)], "card_id": card,
        "timestamp": ts.strftime("%Y-%m-%d %H:%M"), "amount": amount, "merchant_category": mcc,
        "hour": hour, "online": online, "distance_from_home_km": dist,
        "card_present": 1 - online,
        # LEAK: a chargeback is filed days later, usually because the transaction WAS fraud
        "chargeback_filed": np.where(y == 1, (rng.uniform(size=n) < 0.9).astype(int),
                                     (rng.uniform(size=n) < 0.005).astype(int)),
        # LEAK: a "risk score" that the fraud team produced after labelling the data
        "risk_score_v2": np.round(np.clip(0.75 * y + rng.normal(0.15, 0.08, n), 0, 1), 3),
        "is_fraud": y,
    })
    df = pd.concat([df, df.sample(frac=0.05, random_state=3)]).sample(frac=1, random_state=4).reset_index(drop=True)
    cells = [
        md("# Credit card fraud detection"),
        code("import pandas as pd\nfrom sklearn.utils import resample\nfrom sklearn.preprocessing import RobustScaler\n"
             "from sklearn.model_selection import train_test_split\nfrom sklearn.ensemble import GradientBoostingClassifier\n"
             "from sklearn.metrics import classification_report, roc_auc_score"),
        code("df = pd.read_csv('card_transactions.csv')\n"
             "df = pd.get_dummies(df.drop(columns=['transaction_id', 'timestamp']), columns=['merchant_category'], dtype=float)\n"
             "# balance the classes by copying fraud rows\n"
             "fraud = df[df['is_fraud'] == 1]\nnormal = df[df['is_fraud'] == 0]\n"
             "fraud_up = resample(fraud, replace=True, n_samples=len(normal), random_state=0)\n"
             "df = pd.concat([normal, fraud_up])"),
        code("y = df['is_fraud']\nX = df.drop(columns=['is_fraud'])\n"
             "X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)\n\n"
             "scaler = RobustScaler()\nX_train = scaler.fit_transform(X_train)\nX_test = scaler.transform(X_test)"),
        code("model = GradientBoostingClassifier(random_state=0).fit(X_train, y_train)\n"
             "print(classification_report(y_test, model.predict(X_test)))\n"
             "print('ROC AUC:', roc_auc_score(y_test, model.predict_proba(X_test)[:, 1]))"),
    ]
    save("05_credit_card_fraud", "card_transactions.csv", df, cells, "fraud_model.ipynb")


# =============================================================================
# 6. Student performance (CLEAN control: no leakage)
# =============================================================================
def students():
    rng = np.random.default_rng(66)
    n = 2000
    hours = np.round(rng.gamma(3, 2.2, n), 1)
    attend = np.round(rng.uniform(50, 100, n), 1)
    gpa = np.round(rng.normal(2.9, 0.5, n).clip(1, 4), 2)
    sleep = np.round(rng.normal(6.8, 1.1, n), 1)
    parent = rng.choice(["Matric", "Intermediate", "Bachelor", "Master"], n)
    internet = rng.choice(["Yes", "No"], n, p=[0.75, 0.25])
    extra = rng.integers(0, 2, n)
    logit = -9 + 0.18 * hours + 0.05 * attend + 1.1 * gpa + 0.2 * (sleep - 7) + 0.3 * (internet == "Yes")
    y = (rng.uniform(size=n) < sigmoid(logit)).astype(int)
    df = pd.DataFrame({"study_hours_per_week": hours, "attendance_pct": attend, "previous_gpa": gpa,
                       "sleep_hours": sleep, "parent_education": parent, "internet_access": internet,
                       "extracurricular": extra, "passed": y})
    df.loc[rng.choice(n, 80, replace=False), "sleep_hours"] = np.nan
    cells = [
        md("# Student pass/fail prediction (done correctly)"),
        code("import pandas as pd\nfrom sklearn.model_selection import train_test_split\n"
             "from sklearn.pipeline import Pipeline\nfrom sklearn.compose import ColumnTransformer\n"
             "from sklearn.impute import SimpleImputer\nfrom sklearn.preprocessing import StandardScaler, OneHotEncoder\n"
             "from sklearn.linear_model import LogisticRegression\nfrom sklearn.metrics import accuracy_score"),
        code("df = pd.read_csv('student_performance.csv')\ny = df['passed']\nX = df.drop(columns=['passed'])\n"
             "X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0, stratify=y)"),
        code("num = X.select_dtypes('number').columns\ncat = X.select_dtypes(exclude='number').columns\n"
             "prep = ColumnTransformer([\n"
             "    ('num', Pipeline([('imp', SimpleImputer(strategy='median')), ('sc', StandardScaler())]), num),\n"
             "    ('cat', OneHotEncoder(handle_unknown='ignore'), cat)])\n"
             "model = Pipeline([('prep', prep), ('clf', LogisticRegression(max_iter=1000))])\n"
             "model.fit(X_train, y_train)\nprint('Test accuracy:', accuracy_score(y_test, model.predict(X_test)))"),
    ]
    save("06_clean_student_performance", "student_performance.csv", df, cells, "student_model.ipynb")


# =============================================================================
# 7. Machine failure from sensors (near-duplicate leakage)
# =============================================================================
def sensors():
    rng = np.random.default_rng(77)
    n = 3000
    temp = rng.normal(70, 8, n)
    vib = rng.gamma(2.0, 1.5, n)
    pres = rng.normal(101, 4, n)
    rpm = rng.normal(1500, 200, n)
    hum = rng.uniform(20, 80, n)
    volt = rng.normal(230, 6, n)
    current = rng.normal(12, 2, n)
    hours = rng.uniform(0, 20000, n)
    mtype = rng.choice(["pump", "compressor", "fan"], n)
    logit = (-3.0 + 0.08 * (temp - 70) + 0.35 * (vib - 3) + 0.00012 * (hours - 10000) + 0.004 * (rpm - 1500)
             + 0.5 * (mtype == "compressor") + rng.normal(0, 1.6, n))
    y = (logit > 0).astype(int)
    df = pd.DataFrame({"temperature_c": temp.round(2), "vibration_mm_s": vib.round(3), "pressure_kpa": pres.round(2),
                       "rpm": rpm.round(1), "humidity_pct": hum.round(1), "voltage_v": volt.round(2),
                       "current_a": current.round(3), "operating_hours": hours.round(0), "machine_type": mtype,
                       "failure_within_7d": y})
    # LEAK: a second gateway re-logs 40% of readings with tiny rounding / clock differences
    dup = df.sample(frac=0.4, random_state=5).copy()
    for c, eps in [("temperature_c", 0.05), ("vibration_mm_s", 0.004), ("pressure_kpa", 0.05), ("rpm", 2.0),
                   ("humidity_pct", 0.2), ("voltage_v", 0.05), ("current_a", 0.01), ("operating_hours", 1)]:
        dup[c] = (dup[c] + rng.uniform(-eps, eps, len(dup))).round(3)
    df = pd.concat([df, dup]).sample(frac=1, random_state=6).reset_index(drop=True)
    cells = [
        md("# Predicting machine failure from sensor readings\nAll preprocessing is in a Pipeline and exact duplicates are removed."),
        code("import pandas as pd\nfrom sklearn.model_selection import train_test_split\n"
             "from sklearn.compose import ColumnTransformer\nfrom sklearn.pipeline import Pipeline\n"
             "from sklearn.preprocessing import StandardScaler, OneHotEncoder\n"
             "from sklearn.ensemble import RandomForestClassifier\nfrom sklearn.metrics import accuracy_score, roc_auc_score"),
        code("df = pd.read_csv('sensor_readings.csv')\ndf = df.drop_duplicates()        # exact copies removed\n"
             "y = df['failure_within_7d']\nX = df.drop(columns=['failure_within_7d'])\nprint(X.shape)"),
        code("X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=1, stratify=y)\n"
             "num = X.select_dtypes('number').columns\n"
             "prep = ColumnTransformer([('num', StandardScaler(), num), ('cat', OneHotEncoder(), ['machine_type'])])\n"
             "model = Pipeline([('prep', prep), ('rf', RandomForestClassifier(n_estimators=300, random_state=1))])\n"
             "model.fit(X_train, y_train)\n"
             "print('Accuracy:', accuracy_score(y_test, model.predict(X_test)))\n"
             "print('ROC AUC :', roc_auc_score(y_test, model.predict_proba(X_test)[:, 1]))"),
    ]
    save("07_sensor_near_duplicates", "sensor_readings.csv", df, cells, "machine_failure_model.ipynb")


if __name__ == "__main__":
    import sys
    builders = {"hospital": hospital, "houses": houses, "churn": churn, "sales": sales,
                "fraud": fraud, "students": students, "sensors": sensors}
    for name in (sys.argv[1:] or builders):
        builders[name]()
