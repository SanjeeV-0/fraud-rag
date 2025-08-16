import pandas as pd
import shap
import lightgbm as lgb

def sql_tool(query):
    # Fake SQL output for demo
    return "\n[SQL] Matched transactions: 7 in last 24h, total spend $8,300."

def shap_tool(tx_id):
    # Fake SHAP output for demo
    return f"[EXPLAIN] Top contributing features for transaction {tx_id}: amount (+0.45), geo risk (+0.32), velocity (+0.25)."
