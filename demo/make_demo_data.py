"""Generate the synthetic loan-default dataset used in the LeakLens demo.

The data is realistic but contains planted leakage on purpose:
  * late_payments_count  - recorded AFTER the loan defaulted (post-outcome feature)
  * recovery_amount      - only filled in for loans that defaulted (missingness leak)
  * duplicate rows       - ~7% of rows appear twice
  * customer_id          - many customers have several loans (group leakage)
  * application_date     - default rates drift over time (random split is optimistic)

Run:  python make_demo_data.py   ->  writes loan_data.csv next to this file
"""

from pathlib import Path

import numpy as np
import pandas as pd

rng = np.random.default_rng(7)
N = 4000
N_CUSTOMERS = 2300

customer_ids = rng.integers(10000, 10000 + N_CUSTOMERS, N)
cust_effect = {c: rng.normal(0, 0.6) for c in np.unique(customer_ids)}   # hidden personal risk

dates = pd.to_datetime("2021-01-01") + pd.to_timedelta(rng.integers(0, 4 * 365, N), unit="D")
age = rng.integers(21, 66, N)
income = np.round(rng.lognormal(10.9, 0.45, N), -2)
loan_amount = np.round(np.clip(income * rng.uniform(0.1, 0.9, N), 1000, None), -2)
credit_score = np.clip(rng.normal(670, 70, N), 380, 850).round()
employment_years = np.clip(rng.gamma(2.0, 3.0, N), 0, 40).round(1)
dti = np.clip(rng.normal(0.32, 0.12, N), 0.02, 0.95).round(3)
open_acc = rng.poisson(6, N)
home = rng.choice(["RENT", "MORTGAGE", "OWN"], N, p=[0.45, 0.4, 0.15])
purpose = rng.choice(["debt_consolidation", "home_improvement", "car", "business", "education", "medical"],
                     N, p=[0.38, 0.18, 0.16, 0.12, 0.08, 0.08])
city = rng.choice(["Lahore", "Karachi", "Islamabad", "Faisalabad", "Multan", "Peshawar", "Quetta"], N)

years_since_start = (dates - dates.min()).days / 365
logit = (-2.1
         - 0.018 * (credit_score - 670)
         + 4.5 * (dti - 0.32)
         + 0.9 * (loan_amount / income - 0.5)
         - 0.04 * (employment_years - 6)
         + 0.25 * (purpose == "business") + 0.2 * (home == "RENT")
         + 0.28 * years_since_start                         # risk rises over time
         + np.array([cust_effect[c] for c in customer_ids]))
p = 1 / (1 + np.exp(-logit))
default = (rng.uniform(size=N) < p).astype(int)

# ---- leaky, post-outcome information -------------------------------------
late_payments = np.where(default == 1, rng.poisson(4, N) + 1, rng.poisson(0.25, N))
recovery = np.where(default == 1, np.round(loan_amount * rng.uniform(0.05, 0.6, N), -1), np.nan)

df = pd.DataFrame({
    "loan_id": [f"L{100000 + i}" for i in range(N)],
    "customer_id": customer_ids,
    "application_date": dates.strftime("%Y-%m-%d"),
    "age": age,
    "annual_income": income,
    "loan_amount": loan_amount,
    "credit_score": credit_score.astype(int),
    "employment_years": employment_years,
    "debt_to_income": dti,
    "num_open_accounts": open_acc,
    "home_ownership": home,
    "loan_purpose": purpose,
    "city": city,
    "late_payments_count": late_payments,
    "recovery_amount": recovery,
    "default": default,
})
df.loc[rng.choice(N, int(N * 0.05), replace=False), "employment_years"] = np.nan

# ---- duplicate ~7% of the rows (e.g. a double data export) ----------------
dupes = df.sample(frac=0.07, random_state=1)
df = pd.concat([df, dupes]).sample(frac=1, random_state=2).reset_index(drop=True)

out = Path(__file__).with_name("loan_data.csv")
df.to_csv(out, index=False)
print(f"Wrote {out} with {len(df):,} rows; default rate = {df['default'].mean():.1%}")
