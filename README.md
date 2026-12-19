# Online Payments Fraud Detection Intelligence Platform

Score a simulated card payment with XGBoost, inspect its SHAP contributions, and ask a Groq-powered Copilot about the evidence.

[Live demo](https://online-payments-fraud-detection-system.streamlit.app/) · [GitHub repository](https://github.com/Naniyarram/online-payments-fraud-detection-system) · [Verified Azure release](https://github.com/Naniyarram/online-payments-fraud-detection-system/actions/runs/50345194184)

**Try it** — Streamlit may prompt you to sign in. Open **Live Transaction Audit**, keep the synthetic example, and select **Execute Fraud Analysis**. Compare the score with the threshold, then open **SHAP Risk Attribution**.

## Project overview

When fraud accounts for less than 1% of payments, approving every transaction yields over 99% accuracy while missing every fraud case. The platform scores each payment and shows analysts which features pushed the score toward or away from an alert. Scoring works even when Groq is offline.

## Key features

- **Risk scoring** — XGBoost uses 38 features, including transaction time, geographic distance and PageRank scores for customers and merchants. Scores at or above **0.35** trigger an alert by default.
- **Analyst dashboard** — Streamlit shows the decision, distance from the threshold and strongest SHAP drivers in each direction.
- **Investigation API** — FastAPI validates transactions, retrieves example cases and serves optional Copilot reports and follow-up answers.

## Architecture

```mermaid
flowchart TB
    UI["Streamlit Community Cloud"] -->|HTTPS + X-API-Key| API["FastAPI on Azure Container Apps"]
    API -->|Score and explain| ML["XGBoost + Tree SHAP"]
    API -->|Model evidence| CP["Copilot + BM25 examples"]
    CP <-->|Optional inference| G["Groq API"]
    CI["GitHub Actions"] -->|Tested image| ACR["Azure Container Registry"]
    ACR -->|Managed identity pull| API
    CI -.->|Deploy by digest via OIDC| API
```

## Technology stack

| Purpose | Tools |
| --- | --- |
| Feature engineering and training | Python 3.11, pandas, NetworkX, XGBoost, scikit-learn, MLflow |
| Explanation and retrieval | SHAP, BM25, Groq SDK |
| Serving and interface | FastAPI, Pydantic, Uvicorn, Streamlit |
| Verification and release | pytest, Docker, GitHub Actions, Azure Container Registry and Container Apps |

## Model performance

Project records describe roughly **1.3 million simulated training transactions** with **under 1% fraud**. The [training CLI](run.py) defaults to smaller stratified samples of 15,000 training and 4,500 test rows. It trains a class-weighted XGBoost classifier and compares it with LightGBM, CatBoost and Random Forest.

| XGBoost results | ROC-AUC | PR-AUC | Recall |
| --- | ---: | ---: | ---: |
| Archived project report | 99.2% | 0.95 | 86% |
| [Dashboard benchmark](app.py) | 99.3% | 0.95 | 86% |

The repository omits the source CSVs and MLflow runs, so the original split and recall cutoff for these historical results remain unverified.

[Evaluation](src/models/evaluate.py) computes ROC-AUC and average precision (reported as PR-AUC) across thresholds. It calculates recall at **0.50**. Recall at the [API default](src/api/routers.py) of **0.35** has yet to be verified.

## Explainability and GenAI

**Model evidence.** [Tree SHAP](src/models/explain.py) returns up to five positive and five negative drivers. The base value plus **all** contributions equals the model margin in log-odds. These values cannot be read as percentage-point changes in probability because the effect depends on the starting score.

**AI interpretation.** The [Copilot](src/genai/copilot.py) asks Groq’s `openai/gpt-oss-20b` to interpret the evidence. Retrieved cases are examples only. Checks reject some unsupported numbers, feature names and claims of certainty. Failed or rejected completions return `copilot_source: "fallback"`. Generated text cannot change the decision and still needs human review.

## Deployment and CI/CD

[Fraud API](.github/workflows/ci.yml) checks dependencies, runs tests, builds the non-root [Docker image](Dockerfile) and smoke-tests it on qualifying pushes and pull requests.

Only a manual run of this workflow on `main` triggers the Azure release using OIDC. The [release script](scripts/release.sh) publishes that same image as `fraud-api:<commit-sha>` and deploys it by digest. Container Apps pulls with managed identity and routes traffic to port `8080`. The [release checks](deploy/README.md) verify revision health, traffic and both HTTP probes.

## API reference

| Method and path | Input | Result |
| --- | --- | --- |
| `GET /` | None | Service status |
| `GET /health` | None | Process liveness |
| `GET /ready` | None | Artifact hashes, feature count and threshold, or 503 |
| `POST /predict` | [Transaction JSON](tests/transaction.json) | Probability and decision |
| `POST /explain` | Same transaction | SHAP drivers, report and source |
| `POST /copilot/evidence` | `query`, optional `top_k` (1–10) | Ranked example cases |
| `POST /copilot/chat` | `question`, `report_context` | Answer and source |

<details>
<summary>Example request and response using the bundled model</summary>

After [local setup](#local-setup), send the sample from the same Bash session. Authenticated POSTs use JSON and the `X-API-Key` header.

```bash
printf 'X-API-Key: %s\n' "$API_KEY" | curl -fsS "$API_URL/predict" \
  -H @- -H 'Content-Type: application/json' --data-binary @tests/transaction.json
```

```json
{
  "transaction_id": "tx_abc123",
  "fraud_probability": 0.007373614702373743,
  "decision": "APPROVE",
  "threshold_applied": 0.35
}
```

</details>

## Local setup

Use Linux x86-64, Bash, Git, curl and Python 3.11 with `venv`. The repository includes both fitted artifacts. Use synthetic inputs only.

```bash
git clone https://github.com/Naniyarram/online-payments-fraud-detection-system.git
cd online-payments-fraud-detection-system
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-test.txt
python -m pip check

export API_URL=http://127.0.0.1:8765 ENABLE_DENSE=false
export API_KEY="$(python -c 'import secrets; print(secrets.token_hex(32))')"
python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8765 &
api_pid=$!
curl -fsS --retry 20 --retry-connrefused --retry-delay 1 "$API_URL/ready"
python -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501 --server.headless true &
ui_pid=$!
```

Open [localhost:8501](http://127.0.0.1:8501). Stop both processes with `kill "$ui_pid" "$api_pid"`. The generated `API_KEY` is shared by the two local servers. For optional live inference, supply `GROQ_API_KEY` only to FastAPI through a secret manager. See [configuration names](.env.example).

<details>
<summary>Runtime options, training and dense retrieval</summary>

[Docker Compose](docker-compose.yml) publishes the API on loopback port 8000. The [production launcher](start.py) binds to `0.0.0.0:8080` by default. Keep the dashboard private and use a strong shared key. The [CPU API lock](requirements-api.txt) is generated from [requirements-api.in](requirements-api.in) with uv. Use [requirements-ui.txt](requirements-ui.txt) for a standalone Streamlit host.

Use [requirements.txt](requirements.txt) in a separate environment to avoid mixing XGBoost packages. Training requires `fraudTrain.csv` and `fraudTest.csv` at the root. Back up both artifacts before running `run.py`, which overwrites them. Optional dense retrieval needs ChromaDB, writable storage, `all-MiniLM-L6-v2` and `ENABLE_DENSE=true`. The API image uses BM25.

</details>

## Project structure

| Path | Responsibility |
| --- | --- |
| [app.py](app.py) · [src/api](src/api) | Dashboard, request validation and scoring routes |
| [src/data](src/data) · [src/features](src/features) | Ingestion, data checks and feature construction |
| [src/models](src/models) · [models](models) | Training, evaluation, explanations and fitted artifacts |
| [src/genai](src/genai) | Case retrieval and Copilot safeguards |
| [tests](tests) · [scripts](scripts) · [deploy](deploy) | Regression tests, smoke checks and release configuration |

## Testing

**30 tests passed** with **94% statement coverage** across the measured `src` modules on Python 3.11. Tests cover real-model scoring, authentication, SHAP, mocked Groq responses and dashboard session isolation.

```bash
python -m pytest --cov=src --cov-report=term tests/
```

<details>
<summary>Docker smoke test for the packaged API and Streamlit client (requires BuildKit)</summary>

```bash
docker build -t fraud:readme .
bash scripts/smoke.sh fraud:readme
```

If pip needs a private CA, add `--secret id=ca,src=/etc/ssl/certs/ca-certificates.crt` before the build context `.` using a trusted host bundle.

</details>

## Limitations and next steps

- Single-payment requests have no prior transaction history for rolling features. Compare online scores with chronological batch predictions.
- Training reuses the test sample for tuning and evaluation. Reserve an untouched time-based holdout and publish precision, recall and alert volume at 0.35 alongside the model version.
