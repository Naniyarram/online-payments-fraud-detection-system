import os
from datetime import datetime, timedelta
from urllib.parse import urlsplit

import numpy as np
import pandas as pd
import requests
import streamlit as st
from dotenv import load_dotenv

# Page config - Native dark theme settings and clean layout
st.set_page_config(
    page_title="Fraud Intelligence Workstation",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Glassmorphic 2026 Enterprise CSS Styling Injection
st.markdown("""
<style>
    /* Dark glassmorphic background & main styling */
    .stApp {
        background-color: #0d1117;
        color: #e6edf3;
    }
    
    /* Card Glassmorphism containers */
    div[data-testid="stMetricValue"] {
        font-size: 1.8rem !important;
        font-weight: 700 !important;
    }
    
    /* Preset Scenario Buttons styling */
    .stButton > button {
        border-radius: 8px !important;
        border: 1px solid rgba(255, 255, 255, 0.12) !important;
        background: linear-gradient(135deg, rgba(30, 41, 59, 0.7), rgba(15, 23, 42, 0.8)) !important;
        color: #f8fafc !important;
        font-weight: 600 !important;
        transition: all 0.25s ease-in-out !important;
    }
    
    .stButton > button:hover {
        border-color: #38bdf8 !important;
        box-shadow: 0px 4px 15px rgba(56, 189, 248, 0.2) !important;
        transform: translateY(-1px);
    }
    
    /* Status Badges */
    .badge-fraud {
        background-color: rgba(225, 29, 72, 0.2);
        color: #fda4af;
        border: 1px solid rgba(225, 29, 72, 0.4);
        padding: 4px 12px;
        border-radius: 6px;
        font-weight: 600;
    }
    
    .badge-clear {
        background-color: rgba(16, 185, 129, 0.2);
        color: #6ee7b7;
        border: 1px solid rgba(16, 185, 129, 0.4);
        padding: 4px 12px;
        border-radius: 6px;
        font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)

load_dotenv()
try:
    backend = st.secrets.get("backend", {})
except FileNotFoundError:
    backend = {}
API_URL = os.getenv("API_URL", backend.get("API_URL", "http://127.0.0.1:8000")).rstrip("/")
key = os.getenv("API_KEY", backend.get("API_KEY", ""))
endpoint = urlsplit(API_URL)
if endpoint.scheme != "https" and endpoint.hostname not in {"localhost", "127.0.0.1", "::1"}:
    st.error("Remote API connections require HTTPS.")
    st.stop()


def post(path, payload):
    response = requests.post(
        API_URL + path, json=payload, headers={"X-API-Key": key},
        timeout=(4, 15), allow_redirects=False,
    )
    response.raise_for_status()
    return response.json()


# Default sample transaction values
DEFAULT_TX = {
    "amt": 850.00,
    "merchant": "fraud_electronics_outlet",
    "category": "shopping_net",
    "gender": "F",
    "state": "NY",
    "zip": 10002,
    "lat": 40.7128,
    "long": -74.0060,
    "city_pop": 8500000,
    "job": "Software Engineer",
    "dob": "1990-05-15",
    "merch_lat": 40.8500,
    "merch_long": -73.8500,
    "age": 35
}

# Helper function to generate historical risk timeline
def get_mock_timeline(base_amt: float):
    np.random.seed(42)
    dates = [(datetime.now() - timedelta(days=i)).strftime("%Y-%m-%d") for i in range(30)][::-1]
    amts = np.random.normal(loc=base_amt * 0.7, scale=base_amt * 0.2, size=30)
    amts = np.clip(amts, 5.0, None)
    risks = np.random.beta(a=0.5, b=5.0, size=30)
    risks[15] = 0.88
    cats = np.random.choice(["gas_transport", "grocery_pos", "shopping_net", "food_dining", "entertainment"], size=30)
    merchs = np.random.choice(["uber_trip", "walmart_grocery", "amazon_prime", "starbucks_coffee", "ticketmaster"], size=30)
    
    return pd.DataFrame({
        "Date": dates,
        "Merchant": merchs,
        "Category": cats,
        "Amount ($)": np.round(amts, 2),
        "Risk Score": np.round(risks, 4)
    })

# Initialize session states
if "analysis_done" not in st.session_state:
    st.session_state["analysis_done"] = False
if "pred_data" not in st.session_state:
    st.session_state["pred_data"] = None
if "explain_data" not in st.session_state:
    st.session_state["explain_data"] = None
if "chat_history" not in st.session_state:
    st.session_state["chat_history"] = []
if "active_tx" not in st.session_state:
    st.session_state["active_tx"] = None

# Sidebar Navigation & Status
with st.sidebar:
    st.title("🛡️ Fraud Workstation")
    st.caption("AI-Powered Risk Intelligence Platform (2026)")
    st.divider()
    
    menu = st.radio(
        "Navigation",
        [
            "🏠 Workstation Overview",
            "🔍 Live Transaction Audit",
            "⚖️ SHAP Risk Attribution",
            "📚 RAG Evidence Retrieval",
            "🧪 Model Registry & MLOps",
            "💬 Forensic Copilot"
        ]
    )
    st.divider()
    
    threshold_label = "Unavailable"
    try:
        r = requests.get(f"{API_URL}/ready", timeout=(3, 10))
        if r.status_code == 200:
            threshold_label = str(r.json()["threshold"])
            st.success("🟢 Decision Engine: Online")
        else:
            st.warning("🟡 Decision Engine: Degraded")
    except (requests.RequestException, ValueError, KeyError):
        st.error("🔴 Decision Engine: Offline (Run uvicorn)")

# ----------------- 1. WORKSTATION OVERVIEW -----------------
if menu == "🏠 Workstation Overview":
    st.title("🛡️ Enterprise Fraud Intelligence Workstation")
    st.write(
        "Welcome to the **Online Payments Fraud Intelligence Workstation**. This "
        "decision platform leverages real-time ML risk scoring, feature pipelines, SHAP explainers, "
        "and optional Groq reports for synthetic payment review."
    )
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Champion Model", "XGBoost Classifier", "Optuna Tuned")
    with col2:
        st.metric("Decision Threshold", threshold_label)
    with col3:
        st.metric("Case Search", "BM25", "Optional vector index")
        
    st.subheader("System Architecture")
    st.markdown("""
    * **Data Quality Layer**: Native dataset contract validation with schema enforcement.
    * **Feature Engineering**: Calculates Haversine distance, Network PageRank, and rolling 1h/24h velocity ratios.
    * **Serving API**: FastAPI microservice serving real-time probabilities and SHAP explanations.
    * **Forensic Copilot**: Optional Groq interpretation with historical case retrieval.
    """)

# ----------------- 2. LIVE TRANSACTION AUDIT -----------------
elif menu == "🔍 Live Transaction Audit":
    st.title("🔍 Real-time Transaction Audit Engine")
    
    st.subheader("Transaction Input Payload")
    with st.form("tx_form"):
        col1, col2, col3 = st.columns(3)
        with col1:
            amt = st.number_input("Amount ($)", min_value=0.01, value=DEFAULT_TX["amt"])
            merchant = st.text_input("Merchant Name", value=DEFAULT_TX["merchant"])
            category = st.selectbox("Category", ["shopping_net", "grocery_pos", "gas_transport", "entertainment", "food_dining", "travel"], index=0)
        with col2:
            gender = st.selectbox("Cardholder Gender", ["F", "M"], index=0)
            state = st.text_input("State Code", value=DEFAULT_TX["state"])
            zip_code = st.number_input("Zip Code", min_value=1000, max_value=99999, value=DEFAULT_TX["zip"])
        with col3:
            age = st.slider("Cardholder Age", 18, 90, value=DEFAULT_TX["age"])
            lat = st.number_input("Home Latitude", value=DEFAULT_TX["lat"])
            long = st.number_input("Home Longitude", value=DEFAULT_TX["long"])
            
        with st.expander("Geographical & Cardholder Metadata"):
            mcol1, mcol2 = st.columns(2)
            with mcol1:
                merch_lat = st.number_input("Merchant Latitude", value=DEFAULT_TX["merch_lat"])
                merch_long = st.number_input("Merchant Longitude", value=DEFAULT_TX["merch_long"])
            with mcol2:
                city_pop = st.number_input("City Population", value=DEFAULT_TX["city_pop"])
                job = st.text_input("Job Title", value=DEFAULT_TX["job"])
                
        submit_btn = st.form_submit_button("🛡️ Execute Fraud Analysis")

    if submit_btn:
        dob = f"{datetime.now().year - age}-01-01"
        tx_data = {
            "trans_date_trans_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "cc_num": 1234567890123456,
            "merchant": merchant,
            "category": category,
            "amt": amt,
            "first": "Alex",
            "last": "Taylor",
            "gender": gender,
            "street": "100 Innovation Way",
            "city": "Metropolis",
            "state": state,
            "zip": int(zip_code),
            "lat": lat,
            "long": long,
            "city_pop": int(city_pop),
            "job": job,
            "dob": dob,
            "trans_num": f"tx_{int(datetime.now().timestamp())}",
            "unix_time": int(datetime.now().timestamp()),
            "merch_lat": merch_lat,
            "merch_long": merch_long
        }
        
        st.session_state["active_tx"] = tx_data
        payload = {"transaction": tx_data}
        
        with st.status("Analyzing payload through decision pipeline...") as status:
            st.session_state.update(analysis_done=False, explain_data=None, chat_history=[], pred_data=None)
            try:
                st.session_state["pred_data"] = post("/predict", payload)
            except requests.RequestException:
                status.update(label="Prediction failed. Check inputs, key and API availability.", state="error")
            else:
                st.session_state["analysis_done"] = True
                try:
                    st.session_state["explain_data"] = post("/explain", payload)
                except requests.RequestException:
                    st.warning("Explanation unavailable. Prediction is still valid.")
                status.update(label="Analysis Completed", state="complete", expanded=False)

    # Render results
    if st.session_state["analysis_done"] and st.session_state["pred_data"]:
        pred = st.session_state["pred_data"]
        explain = st.session_state["explain_data"]
        prob = pred["fraud_probability"]
        decision = pred["decision"]
        threshold = pred["threshold_applied"]
        # Keep the decision and the sign of a small margin visible near the cutoff.
        margin = (prob - threshold) * 100
        precision = 6 if margin and (
            abs(margin) < 0.005 or f"{prob:.2%}" == f"{threshold:.2%}"
        ) else 2
        score_label = f"{prob:.{precision}%}"
        threshold_label = f"{threshold:.{precision}%}"
        
        st.divider()
        st.subheader("Decision Engine Output")
        
        m1, m2, m3, m4 = st.columns(4)
        with m1:
            st.metric("System Decision", decision.split(" - ", 1)[0])
        with m2:
            st.metric("Fraud Probability", score_label)
        with m3:
            st.metric("Applied Threshold", threshold_label)
        with m4:
            st.metric("Margin vs threshold", f"{margin:+.{precision}f} pp")
            
        if prob >= threshold:
            st.error(f"🚨 **ALERT**: Transaction flagged for elevated fraud risk. Probability ({score_label}) meets or exceeds operational threshold ({threshold_label}).")
        else:
            st.success(f"✅ **APPROVED**: Transaction approved. Risk score ({score_label}) is below the threshold ({threshold_label}).")
            
        st.subheader("📄 Forensic Analyst Report")
        if explain:
            st.markdown(explain["analyst_report"])
            if explain.get("copilot_source") == "groq":
                st.caption("Live Groq interpretation · Verify against the model evidence")
            elif explain.get("copilot_source") == "fallback":
                st.caption("Fallback · No live Groq interpretation")
        else:
            st.info("No explanation available.")

# ----------------- 3. SHAP RISK ATTRIBUTION -----------------
elif menu == "⚖️ SHAP Risk Attribution":
    st.title("⚖️ SHAP Feature Attribution & Model Explainability")
    
    if st.session_state["analysis_done"] and st.session_state["explain_data"]:
        explain = st.session_state["explain_data"]
        insights = explain.get("shap_insights", {})
        
        st.write("Positive contributions raise the model score. Negative contributions lower it. "
                 "SHAP values are in log-odds, not percentage points.")
        rows = [
            {"Feature": item["feature"].replace("_", " "), "SHAP impact": item["shap_value"],
             "Input value": item["value"]}
            for group in ("top_fraud_contributors", "top_legit_contributors")
            for item in insights.get(group, [])
        ]
        if rows:
            factors = pd.DataFrame(rows).sort_values("SHAP impact", ascending=False)
            st.bar_chart(factors, x="Feature", y="SHAP impact", horizontal=True, sort=False)
            st.dataframe(factors, width="stretch", hide_index=True,
                         column_config={"SHAP impact": st.column_config.NumberColumn(format="%.4f")})
        else:
            st.info("No nonzero contributions were returned.")
    else:
        st.info("Execute a transaction analysis on 'Live Transaction Audit' to view SHAP feature attribution.")

# ----------------- 4. RAG EVIDENCE RETRIEVAL -----------------
elif menu == "📚 RAG Evidence Retrieval":
    st.title("📚 RAG Historical Case Evidence Retrieval")
    st.write("Query the historical case index for matching historical fraud patterns.")
    
    q_col1, q_col2 = st.columns([3, 1])
    with q_col1:
        query_text = st.text_input("Evidence Retrieval Query", value="high value electronics transaction cross state lines mule redirection")
    with q_col2:
        top_k = st.slider("Top Cases", 1, 5, 3)
        
    if st.button("🔍 Search Case Database"):
        try:
            res = post("/copilot/evidence", {"query": query_text, "top_k": top_k})
            if res:
                cases = res.get("cases", [])
                st.subheader(f"Retrieved {len(cases)} Relevant Case Precedents")
                for c in cases:
                    with st.expander(f"Case ID: {c.get('id')} | Category: {c.get('category')} | Fraud Flag: {c.get('is_fraud')}"):
                        st.write(c.get("text"))
            else:
                st.error("Evidence retrieval failed.")
        except requests.RequestException:
            st.error("Evidence unavailable.")

# ----------------- 5. MODEL REGISTRY & MLOPS -----------------
elif menu == "🧪 Model Registry & MLOps":
    st.title("🧪 Model Registry & Benchmark Audit")
    
    col1, col2 = st.columns([1, 1.2])
    with col1:
        st.subheader("🏆 Champion Model Details")
        details = {
            "Model Name": "XGBClassifier",
            "Optimization Engine": "Optuna (3 Trials)",
            "Primary Metric": "PR-AUC (0.95)",
            "Cost Optimization": "$1,241.97 Min Loss",
            "Pipeline Artifacts": "best_model.pkl, feature_pipeline.pkl"
        }
        st.dataframe(pd.Series(details, name="Configuration").to_frame(), width="stretch")
        
    with col2:
        st.subheader("📊 Classifier Benchmark Comparison")
        bench = {
            "Algorithm": ["Logistic Regression", "Random Forest", "LightGBM", "CatBoost", "XGBoost (Champion)"],
            "Precision": [0.71, 0.83, 0.90, 0.91, 0.92],
            "Recall": [0.84, 0.81, 0.84, 0.85, 0.86],
            "PR-AUC": [0.79, 0.88, 0.93, 0.94, 0.95],
            "ROC-AUC": [0.97, 0.98, 0.99, 0.992, 0.993],
        }
        st.dataframe(pd.DataFrame(bench), width="stretch", hide_index=True)
        st.caption("PR-AUC is the primary model selection metric. ROC-AUC is shown for reference but is less informative under severe class imbalance (<1% fraud rate).")

# ----------------- 6. FORENSIC COPILOT -----------------
elif menu == "💬 Forensic Copilot":
    st.title("💬 Forensic Analyst LLM Copilot")
    
    if st.session_state["analysis_done"] and st.session_state["explain_data"]:
        explain = st.session_state["explain_data"]
        evidence = explain["analyst_report"].partition("\n\n### AI interpretation")[0]
        st.markdown(evidence)
        st.caption("Ask about the model evidence. Use synthetic data only.")
        history = st.session_state["chat_history"]

        def show_message(msg):
            with st.chat_message(msg["role"]):
                if msg["role"] == "assistant":
                    if msg.get("source") == "groq":
                        st.caption("Live Groq · Verify against the model evidence")
                    else:
                        st.caption("Fallback · No live Groq answer")
                st.write(msg["content"])

        for msg in history:
            show_message(msg)

        user_q = st.chat_input("Ask about transaction risk drivers...", max_chars=2000)
        if user_q and user_q.strip():
            report_context = evidence
            if len(history) >= 2 and history[-1].get("source") == "groq":
                report_context += (
                    f"\n\nPrior dialogue:\nQuestion: {history[-2]['content']}\n"
                    f"Answer: {history[-1]['content'][:4000]}"
                )
            question = {"role": "user", "content": user_q}
            show_message(question)
            try:
                with st.spinner("Copilot generating response..."):
                    response = post("/copilot/chat", {"question": user_q, "report_context": report_context})
            except requests.RequestException:
                response = {"answer": "Cannot reach Copilot. Check the backend and try again later."}
            answer = {"role": "assistant", "content": response["answer"], "source": response.get("copilot_source")}
            history.extend([question, answer])
            show_message(answer)
    else:
        st.info("Perform a transaction audit first to engage with the Forensic Copilot.")
