# models/tabular/train.py
import lightgbm as lgb
import pandas as pd
from sklearn.model_selection import train_test_split

# Load the synthetic transactions
df = pd.read_parquet("data/transactions.parquet")

# Separate features and target
FEATURES = [
    "amount", "geo_risk", "velocity", "acct_age", "merchant_risk",
    "acct_id", "merchant", "device_id", "geo",
    "hour", "day", "month", "weekday"
]

# Convert categorical columns to category
CATEGORICAL_FEATURES = ["geo_risk", "merchant_risk", "acct_id", "merchant", "device_id", "geo"]

# Convert timestamp into numeric features
df["timestamp"] = pd.to_datetime(df["timestamp"])
df["hour"] = df["timestamp"].dt.hour
df["day"] = df["timestamp"].dt.day
df["month"] = df["timestamp"].dt.month
df["weekday"] = df["timestamp"].dt.weekday

# Features and target
X = df[FEATURES]
y = df["label"]

for col in CATEGORICAL_FEATURES:
    X[col] = X[col].astype("category")

# Train/test split
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

# Convert to LightGBM dataset
dtrain = lgb.Dataset(X_train, label=y_train, categorical_feature=CATEGORICAL_FEATURES)
dvalid = lgb.Dataset(X_val, label=y_val, categorical_feature=CATEGORICAL_FEATURES)

# Model parameters
params = {
    "objective": "binary",
    "metric": "binary_logloss",
    "boosting_type": "gbdt",
    "learning_rate": 0.05,
    "num_leaves": 31,
    "verbose": -1
}

# Train with early stopping via callbacks
callbacks = [
    lgb.early_stopping(stopping_rounds=30),
    lgb.log_evaluation(period=10)
]

model = lgb.train(
    params,
    dtrain,
    valid_sets=[dvalid],
    num_boost_round=200,
    callbacks=callbacks
)

# Save model
model.save_model("models/tabular/fraud_lgb.txt")
print("✅ Model trained and saved!")
