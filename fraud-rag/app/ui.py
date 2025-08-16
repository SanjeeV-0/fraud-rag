import streamlit as st
import pandas as pd
import requests

st.set_page_config(page_title="💳 Financial Fraud RAG Demo", layout="wide")
st.title("💳 Financial Fraud RAG Demo")

tab1, tab2 = st.tabs(["🔍 Alerts", "💬 RAG Assistant"])

with tab1:
    st.subheader("Top Fraud Alerts")
    try:
        # Load local transaction data
        df = pd.read_parquet("data/transactions.parquet")

        # Fetch fraud scores from FastAPI
        response = requests.get("http://127.0.0.1:8000/score")
        if response.status_code == 200:
            scores = response.json()
            score_df = pd.DataFrame(scores)
            st.dataframe(score_df)
        else:
            st.error(f"Error fetching scores: {response.json().get('error', response.text)}")

    except FileNotFoundError:
        st.error("Transaction file not found at data/transactions.parquet")
    except Exception as e:
        st.error(f"An unexpected error occurred: {e}")

with tab2:
    st.subheader("Ask the Fraud Assistant")
    q = st.text_input("Enter your question")
    if st.button("Ask"):
        if q.strip() == "":
            st.warning("Please enter a question.")
        else:
            try:
                response = requests.get("http://127.0.0.1:8000/ask", params={"q": q})
                if response.status_code == 200:
                    ans = response.json()
                    st.write(ans.get("answer", "No answer returned"))
                else:
                    st.error(f"Error from API: {response.json().get('error', response.text)}")
            except Exception as e:
                st.error(f"Failed to connect to API: {e}")
