# Insurance Fraud Engineering

Detects suspicious insurance claims using feature engineering and a Random Forest.

## Run
    pip install -r requirements.txt
    python insurance_fraud_detection.py              # sample data
    python insurance_fraud_detection.py claims.csv   # your data

## CSV columns
age, annual_premium, claim_amount, days_since_policy_start, previous_claims,
police_report (0/1), witnesses, report_delay_days,
claim_type (vehicle/health/property), is_fraud (0/1)

The sample data is artificial, so its results do not reflect real-world performance.
