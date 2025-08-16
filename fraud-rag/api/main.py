# fraud-rag/api/main.py
from fastapi import FastAPI
import pandas as pd
from models.tabular.inference import score_transactions
from models.rag.ask_service import ask_rag

app = FastAPI(title="Fraud Detection RAG API")

@app.get("/score")
def score():
    try:
        # Load synthetic transaction data
        df = pd.read_parquet("data/transactions.parquet")
        
        # Get fraud scores
        df["fraud_score"] = score_transactions(df)
        
        # Return top 10 records as JSON
        return df.head(10).to_dict(orient="records")
    
    except FileNotFoundError:
        return {"error": "Transaction file not found."}
    except Exception as e:
        return {"error": str(e)}

@app.get("/ask")
def ask(q: str):
    try:
        answer = ask_rag(q)
        return {"question": q, "answer": answer}
    except Exception as e:
        return {"error": str(e)}
