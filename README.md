# Online payments fraud detection

Streamlit provides an analyst workstation for synthetic credit card transactions. FastAPI scores each transaction with the bundled XGBoost classifier. The API flags probabilities at or above **0.35** by default. The project previously reported **0.95 PR-AUC** on held-out data. This repository lacks the training CSVs needed to reproduce that metric.

```mermaid
flowchart LR
    UI[Streamlit server] -->|HTTPS and X-API-Key| ACA[Azure Container Apps ingress]
    ACA --> API[FastAPI validation]
    API --> P[38-feature pipeline] --> M[XGBoost]
    M --> D[Probability and decision]
    M --> S[Optional SHAP]
    S --> G[Optional Groq report]
    R[BM25 and optional dense search] --> G
    GH[GitHub Actions] -->|OIDC and tested image| ACR[Private registry]
    ACR -->|Image digest| ACA
```

## Run locally

Use Python 3.11, Linux amd64 and Docker with BuildKit. Run from the checkout root. Keep the dashboard private and use synthetic data. The sample key below lives only in the current shell.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-test.txt
python -m pip check
python -m pytest tests/
docker build -t fraud:local .
bash scripts/smoke.sh
export API_KEY="$(python -c 'import secrets; print(secrets.token_hex(32))')"
export API_URL=http://127.0.0.1:8000
docker run --rm -d --name fraud-api -p 127.0.0.1:8000:8080 -e API_KEY fraud:local
streamlit run app.py --server.address 127.0.0.1 --server.port 8502
```

Choose **Live Transaction Audit** and submit the sample. Stop Streamlit with Ctrl+C and run `docker stop fraud-api`. Compose users can substitute `docker compose up -d --build` and `docker compose down`. On networks with a private CA, add `--secret id=ca,src=/etc/ssl/certs/ca-certificates.crt` to the Docker build using the trusted host bundle. It is mounted only for pip.

For native development, run `PORT=8000 python start.py` with the same key in a separate shell. This binds all interfaces. Alternatively use `python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000 --no-access-log` for loopback development. The latter allows keyless development when no key is configured. Never expose that mode.

## API contract

Public GET probes are `/health` for liveness and `/ready` for loaded artifacts, hashes, feature count and threshold. Missing or incompatible artifacts return 503 on readiness and scoring. Supply JSON and the server-side `X-API-Key` header for POST requests.

| Route | Input | Result |
|---|---|---|
| /predict | [Sample transaction](tests/transaction.json) | ID, probability, decision and threshold |
| /explain | Same transaction | Probability, local SHAP drivers and optional report |
| /copilot/evidence | query and optional top_k from 1 to 10 | Ranked sample cases |
| /copilot/chat | question and report_context | Answer or offline message |

SHAP contributions and their sum with the base value are in model margin units. The probability comes from predict_proba. Treat generated text as unverified. A single-row request has no live rolling transaction history.

## Dependencies and training

Use `requirements-api.txt` for the CPU inference environment, `requirements-ui.txt` for a separate Streamlit host and `requirements-test.txt` for both plus tests. Regenerate the API lock from `requirements-api.in` with uv on Python 3.11 and repeat the smoke test after dependency changes.

Install `requirements.txt` in a separate environment for optional training, local MLflow tracking and ChromaDB with sentence transformers. Keep that environment separate because xgboost and xgboost-cpu provide the same module. Dense retrieval requires ENABLE_DENSE=true, writable local storage and access to all-MiniLM-L6-v2. The container uses BM25 only. Running `run.py` requires fraudTrain.csv and fraudTest.csv and overwrites both model files. Back up artifacts before intentional retraining.

See [deployment and verification](deploy/README.md) for configuration, evidence and limitations.
