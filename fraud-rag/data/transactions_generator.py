# data/transaction_generator.py
import pandas as pd
import numpy as np
from faker import Faker
from datetime import datetime, timedelta
import random
import os

fake = Faker()
np.random.seed(42)
random.seed(42)

# Output path
os.makedirs("data", exist_ok=True)

n_customers = 200
n_tx = 5000

customers = [fake.uuid4() for _ in range(n_customers)]
devices = [fake.uuid4() for _ in range(50)]
merchants = [fake.company() for _ in range(100)]

data = []
for _ in range(n_tx):
    acct = random.choice(customers)
    amt = round(np.random.exponential(80), 2)
    ts = datetime.now() - timedelta(days=np.random.randint(0, 60), hours=np.random.randint(0, 24))
    merch = random.choice(merchants)
    dev = random.choice(devices)
    geo = fake.country_code()
    
    # Extra engineered features
    geo_risk = random.choice(["low", "medium", "high"])
    velocity = round(np.random.exponential(1), 2)  # e.g., tx per day
    acct_age = np.random.randint(1, 365*5)  # account age in days
    merchant_risk = random.choice(["low", "medium", "high"])
    
    label = np.random.choice([0, 1], p=[0.97, 0.03])  # ~3% fraud
    data.append([fake.uuid4(), acct, merch, dev, geo, amt, ts, geo_risk, velocity, acct_age, merchant_risk, label])

df = pd.DataFrame(data, columns=[
    "tx_id", "acct_id", "merchant", "device_id", "geo", "amount",
    "timestamp", "geo_risk", "velocity", "acct_age", "merchant_risk", "label"
])

df.to_parquet("data/transactions.parquet", index=False)
print("Synthetic transactions saved to data/transactions.parquet")
