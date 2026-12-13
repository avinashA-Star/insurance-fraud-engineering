"""
Insurance Fraud Engineering: a simple base project.
Goal: detect suspicious insurance claims using feature engineering + machine learning.

Install:  pip install pandas numpy scikit-learn
Run:      python insurance_fraud_detection.py              (uses sample data)
          python insurance_fraud_detection.py claims.csv   (uses your data)
"""
import sys

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

NUMERIC = ["age", "annual_premium", "claim_amount", "days_since_policy_start",
           "previous_claims", "police_report", "witnesses", "report_delay_days"]
CATEGORICAL = ["claim_type"]
ENGINEERED = ["claim_to_premium", "new_policy", "late_report", "no_evidence"]


# 1. Data
def make_sample_data(n=5000, seed=42):
    """Create artificial claims. Replace with real data when available."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "age": rng.integers(18, 75, n),
        "annual_premium": rng.uniform(5000, 50000, n).round(),
        "claim_amount": rng.gamma(2, 40000, n).round(),
        "days_since_policy_start": rng.integers(1, 1500, n),
        "previous_claims": rng.poisson(0.6, n),
        "police_report": rng.integers(0, 2, n),
        "witnesses": rng.integers(0, 4, n),
        "report_delay_days": rng.exponential(5, n).astype(int),
        "claim_type": rng.choice(["vehicle", "health", "property"], n),
    })
    # Simulated fraud pattern
    score = (-4.0
             + 1.5 * (df.claim_amount > 120000)
             + 1.5 * (df.days_since_policy_start < 90)
             + 0.6 * df.previous_claims
             + 1.0 * (df.police_report == 0)
             + 0.8 * (df.witnesses == 0)
             + 1.2 * (df.report_delay_days > 10))
    df["is_fraud"] = rng.binomial(1, 1 / (1 + np.exp(-score)))
    return df


# 2. Feature engineering
def add_features(df):
    df = df.copy()
    df["claim_to_premium"] = df.claim_amount / df.annual_premium.clip(lower=1)
    df["new_policy"] = (df.days_since_policy_start < 90).astype(int)
    df["late_report"] = (df.report_delay_days > 10).astype(int)
    df["no_evidence"] = ((df.police_report == 0) & (df.witnesses == 0)).astype(int)
    return df


# 3. Model
def build_model():
    prep = ColumnTransformer(
        [("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL)],
        remainder="passthrough",
    )
    forest = RandomForestClassifier(
        n_estimators=200, min_samples_leaf=10,
        class_weight="balanced", random_state=42,
    )
    return Pipeline([("prep", prep), ("model", forest)])


def main():
    df = pd.read_csv(sys.argv[1]) if len(sys.argv) > 1 else make_sample_data()
    df = add_features(df)
    features = NUMERIC + CATEGORICAL + ENGINEERED

    X_train, X_test, y_train, y_test = train_test_split(
        df[features], df["is_fraud"],
        test_size=0.25, stratify=df["is_fraud"], random_state=42,
    )
    model = build_model().fit(X_train, y_train)

    # 4. Evaluation
    probability = model.predict_proba(X_test)[:, 1]
    prediction = (probability >= 0.5).astype(int)
    print(f"Fraud rate: {df.is_fraud.mean():.1%}")
    print(f"ROC-AUC:    {roc_auc_score(y_test, probability):.3f}")
    print("Confusion matrix:\n", confusion_matrix(y_test, prediction))
    print(classification_report(y_test, prediction, target_names=["genuine", "fraud"]))

    # 5. Score a new claim
    claim = pd.DataFrame([{
        "age": 30, "annual_premium": 12000, "claim_amount": 250000,
        "days_since_policy_start": 20, "previous_claims": 3, "police_report": 0,
        "witnesses": 0, "report_delay_days": 25, "claim_type": "vehicle",
    }])
    risk = model.predict_proba(add_features(claim)[features])[0, 1]
    print(f"New claim fraud risk score: {risk:.0%}")
    print("Decision:", "Send for investigation" if risk >= 0.5 else "Process normally")


if __name__ == "__main__":
    main()
