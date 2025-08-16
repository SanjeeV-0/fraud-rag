# models/tabular/inference.py
import lightgbm as lgb
import pandas as pd

# Path to trained model
MODEL_PATH = "models/tabular/fraud_lgb.txt"

# Features used during training
FEATURES = [
    "amount", "geo_risk", "velocity", "acct_age", "merchant_risk",
    "acct_id", "merchant", "device_id", "geo",
    "hour", "day", "month", "weekday"
]

CATEGORICAL_FEATURES = ["geo_risk", "merchant_risk", "acct_id", "merchant", "device_id", "geo"]

def preprocess(df):
    # Generate timestamp features if not present
    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        df["hour"] = df["timestamp"].dt.hour
        df["day"] = df["timestamp"].dt.day
        df["month"] = df["timestamp"].dt.month
        df["weekday"] = df["timestamp"].dt.weekday
        df = df.drop(columns=["timestamp"])
    
    # Ensure all features exist in df, fill missing with 0 or default
    for f in FEATURES:
        if f not in df.columns:
            df[f] = 0  # numeric default
    X = df[FEATURES].copy()

    # Convert categorical columns to category dtype
    for col in CATEGORICAL_FEATURES:
        X[col] = X[col].astype("category")
    
    return X

def score_transactions(df):
    # Load the trained LightGBM model
    model = lgb.Booster(model_file=MODEL_PATH)
    X = preprocess(df)
    return model.predict(X)

if __name__ == "__main__":
    df = pd.read_parquet("data/transactions.parquet")
    df["fraud_score"] = score_transactions(df)
    print(df.head())
