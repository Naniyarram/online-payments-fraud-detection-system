# Deployment and verification

## Repository map and change audit

| Paths | Purpose |
|---|---|
| README.md, deploy/README.md | Correct architecture, reproducible setup and release instructions |
| start.py, Dockerfile, .dockerignore, docker-compose.yml | Single API process, non-root image, explicit build context, consistent ports. The ignore file moved from src/api. |
| requirements-api.in, requirements-api.txt, requirements-ui.txt, requirements-test.txt, requirements.txt | CPU runtime lock, dashboard and CI dependencies, separate training environment |
| .env.example, .gitignore | Configuration names and local secret exclusions |
| app.py, verify_llm.py | Authenticated client requests, dashboard fallback, readiness and threshold display |
| src/api/main.py, health.py, routers.py, schemas.py under src/api | Request protection, probe metadata, real model scoring and response contracts |
| src/data/schemas.py, src/features/build_features.py, src/models/explain.py | Input bounds, pandas weekday compatibility and SHAP margin in place of a placeholder row count |
| src/genai/copilot.py, src/genai/db.py | Shared decision threshold, timeouts, sanitized logging and lexical fallback |
| tests/test_api.py, tests/transaction.json, scripts/smoke.py, scripts/smoke.sh | Real-model regression, negative tests, Docker and dashboard verification |
| .github/workflows/ci.yml, scripts/release.sh, deploy/template.json | Test gates, approved OIDC release and revision settings |

Unchanged areas include models/, run.py, training and evaluation code, data ingestion, graph features, src/utils/logger.py and tests/test_features.py. The supplied model and pipeline remain byte-for-byte unchanged.

## Configuration

| Setting | Scope and default |
|---|---|
| API_KEY | Shared random secret of at least 32 characters for the production API and Streamlit server. Use a secret manager. |
| API_URL | Streamlit only. Defaults to http://127.0.0.1:8000. Use the HTTPS app URL remotely. Streamlit can read API_URL and API_KEY from its backend secrets section when environment variables are absent. |
| PORT | API listens on 0.0.0.0, default 8080. Compose publishes loopback port 8000. |
| APP_ENV | Production in the container and launcher. Never override with development in a public environment. |
| RATE_LIMIT | Positive integer, 60 authenticated POSTs per rolling minute per process. Each dashboard audit consumes two. |
| FRAUD_THRESHOLD | Inclusive probability threshold, default 0.35. Validate any change on held-out data. |
| CORS_ORIGINS | Empty by default. Optional comma-separated exact trusted browser origins. The Streamlit server needs no CORS permission. |
| GROQ_MODEL | Optional backend model override. Defaults to `openai/gpt-oss-20b`. Restart the backend after changing it. |
| GROQ_API_KEY | Optional backend secret. Enables Groq reports and chat. SDK timeout 8 seconds with retries disabled. |
| ENABLE_DENSE | False in Docker. Optional full environment defaults to true. |

Use .env only for local development. The Azure revision template owns the entire container list, probes, environment and scaling. Add reviewed non-secret overrides there before release. Keep API keys out of Git, image layers, workflow variables and browser code.

## Azure release procedure

1. Obtain approval for Azure spending and deployment. Use a dedicated existing Consumption Container App and existing private Azure Container Registry in the same region where possible. This workflow creates neither. Configure one container named `api`, single revision mode, an app managed identity with pull access to the registry and an identity-based registry connection. Use a dedicated app because release replaces its revision template.
2. In Container Apps settings configure external HTTP ingress, target port 8080, transport auto and **Allow insecure connections off**. Azure terminates HTTPS. Store the shared key as `api-key` and optionally the Groq key as `groq-api-key` in Container Apps secrets. The workflow checks ingress, registry identity and required secret before pushing. It references secrets by name.
3. Protect main and the GitHub **production** environment with main-only deployments and required reviewers. Federate an Entra application with issuer `https://token.actions.githubusercontent.com`, audience `api://AzureADTokenExchange` and subject `repo:Naniyarram/online-payments-fraud-detection-system:environment:production`. Scope registry read and image push to the target registry and Container App read/write to the dedicated app. Grant no subscription-wide contributor access.
4. Set production environment variables AZURE_CLIENT_ID, AZURE_TENANT_ID, AZURE_SUBSCRIPTION_ID, AZURE_CONTAINER_APP_ID (full resource ID) and ACR_NAME (registry name). Configure the trusted Streamlit host separately with requirements-ui.txt, API_URL and matching API_KEY. Restrict dashboard access to authorized analysts.
5. After review and merge, manually dispatch **Fraud API** on main. CI tests and builds once. The release job uses the tested image artifact, Azure OIDC and a commit SHA tag. It deploys by digest with a unique revision suffix and waits for the expected latest ready revision and HTTPS readiness. Ordinary pushes and PRs cannot deploy. Verify a synthetic audit from the dashboard after release.
6. Use Azure Monitor Container Apps metrics for requests, replicas, CPU and memory. Inspect console JSON logs for route, status and duration. Use existing log destinations where available. Check HTTP 5xx and readiness failures after each release. For rollback, create a revision from the last healthy revision in the Azure portal, verify the prior digest, readiness and synthetic audit. Single revision mode shifts traffic on readiness. A failed post-release check requires operator review.

The initial profile uses 0.5 vCPU, 1 GiB, zero to two replicas and five concurrent HTTP requests per replica as a scaling target. Startup allows roughly two minutes. Cold starts can exceed client timeouts. Retry after readiness or budget for one warm replica. No extra database, vector service or MLflow server is required.

## Verification and risk register

The original five tests passed but used mock scoring without startup. The updated suite passed 10 tests with coverage collection. The Linux amd64 Docker smoke test ran as UID 10001 on a custom port, verified both probes, rejected anonymous prediction and exercised all six Streamlit views through AppTest. The sample scored approximately 0.00737361 and returned APPROVE. SHAP and lexical search worked offline. The log check found no matching errors or sample identifiers. The AppTest harness itself reported a bare-mode ScriptRunContext warning.

The final smoke run used about 287 MiB peak API RSS and 2.62 CPU seconds including startup. These measurements cover one local sequence, not sustained traffic or Azure quotas. The image was about 720 MiB uncompressed. The API lock passed dependency checks with XGBoost CPU 3.0.0 matching the embedded version. The installed 3.2.0 baseline warned on deserialization. Pipeline and model share 38 ordered features. Workflow lint and a simulated release with stubbed CLI responses passed locally. No hosted workflow, live Azure rollout, external model download, real Groq completion or training run was verified.

| Severity | Finding and disposition |
|---|---|
| BLOCKER | Resolved locally. Repeated startup blocks, wrong Compose target, unreadable non-root files and mock scores could mask failed startup. Live release still requires approved Azure configuration and verification. |
| HIGH | Resolved in the production path. Public writes lacked authentication, origins were unrestricted and errors or logs could disclose request contents. Added key checks, 64 KiB POST cap, strict validation, restricted origins and sanitized errors. |
| HIGH | Remaining. Pickles can execute code. Use only reviewed artifacts from trusted builds. SHA-256 metadata identifies versions and does not authenticate an untrusted artifact. Keep data synthetic. Shared keys provide no individual authorization, and optional Groq sends transaction attributes, report context or questions externally. No PCI or privacy certification is implied. |
| MEDIUM | Remaining. Per-process limits reset at restart and scale with replicas. A public Streamlit instance could relay authenticated requests. Restrict access, rotate credentials and load-test before wider use. Dense retrieval is excluded from the CPU image. |
| MEDIUM | Remaining. Training CSVs and exact original training environment are unavailable. Historical benchmarks, single-row velocity behavior and model drift require independent validation. No full dependency CVE scan or penetration test was performed. |
| LOW | Resolved. Replaced deprecated dataframe sizing and weekday access, removed the unsupported confidence formula and corrected the report threshold and SHAP margin. |
