import json
import secrets
from pathlib import Path
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from src.api import routers
from src.api.main import app


@pytest.fixture
def payload():
    return json.loads(Path(__file__).with_name("transaction.json").read_text())


@pytest.fixture(autouse=True)
def settings(monkeypatch):
    for name in ("API_KEY", "GROQ_API_KEY", "FRAUD_THRESHOLD", "RATE_LIMIT"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("APP_ENV", "development")
    monkeypatch.setenv("ENABLE_DENSE", "false")


def test_health_endpoint():
    response = TestClient(app).get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert data["service"] == "Enterprise Fraud Intelligence API"
    assert "version" in data
    assert "timestamp" in data


def test_ready_endpoint_returns_503_without_model(monkeypatch, tmp_path, payload):
    monkeypatch.setattr(routers, "MODEL_DIR", tmp_path)
    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
        assert client.get("/ready").status_code == 503
        assert client.post("/predict", json=payload).status_code == 503


def test_predict_endpoint(payload):
    with TestClient(app) as client:
        ready = client.get("/ready").json()
        assert ready["features"] == 38
        assert ready["model_version"] == "c5c94294a204"
        response = client.post("/predict", json=payload)
        assert response.status_code == 200
        data = response.json()
        assert data["transaction_id"] == "tx_abc123"
        assert data["fraud_probability"] == pytest.approx(0.00737361, abs=1e-6)
        assert data["decision"] == "APPROVE"
        assert data["threshold_applied"] == 0.35
        report = client.post("/explain", json=payload).json()
        assert report["fraud_probability"] == data["fraud_probability"]
        assert report["shap_insights"]["top_legit_contributors"]
        assert "offline" in report["analyst_report"]


def test_optional_failures(payload, monkeypatch):
    monkeypatch.setenv("FRAUD_THRESHOLD", "0.001")
    with TestClient(app) as client:
        fake = Mock()
        fake.chat.completions.create.side_effect = TimeoutError("private")
        monkeypatch.setattr(routers.COPILOT, "client", fake)
        assert (
            "unavailable"
            in client.post("/explain", json=payload).json()["analyst_report"]
        )
        assert (
            "ALERT - RISK HIGH"
            in fake.chat.completions.create.call_args.kwargs["messages"][1]["content"]
        )
        chat = client.post(
            "/copilot/chat", json={"question": "why", "report_context": "test"}
        )
        assert "unavailable" in chat.json()["answer"]
        monkeypatch.setattr(routers.RETRIEVER, "dense", True)
        monkeypatch.setattr(
            routers.RETRIEVER, "_get_collection", Mock(side_effect=TimeoutError)
        )
        assert (
            len(
                client.post("/copilot/evidence", json={"query": "card"}).json()["cases"]
            )
            == 3
        )
        monkeypatch.setattr(routers, "EXPLAINER", None)
        assert client.post("/explain", json=payload).status_code == 503
        assert (
            client.post("/predict", json=payload).json()["decision"].startswith("ALERT")
        )


def test_access(monkeypatch, payload):
    monkeypatch.setenv("APP_ENV", "production")
    with pytest.raises(RuntimeError, match="API_KEY"), TestClient(app):
        pass
    key = secrets.token_hex(32)
    monkeypatch.setenv("API_KEY", key)
    monkeypatch.setenv("RATE_LIMIT", "1")
    with TestClient(app) as client:
        assert client.post("/predict", json=payload).status_code == 401
        client.headers["X-API-Key"] = key
        assert client.post("/predict", json=payload).status_code == 200
        assert client.post("/predict", json=payload).status_code == 429
        assert client.get("/ready").status_code == 200


def test_validation(payload):
    with TestClient(app) as client:
        assert client.post("/predict", content=b"x" * 65537).status_code == 413
        assert client.post("/predict", content="plain").status_code == 415
        for field, value in [
            ("amt", -1),
            ("dob", "private"),
            ("lat", 100),
            ("extra", 1),
        ]:
            tx = dict(payload["transaction"], **{field: value})
            response = client.post("/predict", json={"transaction": tx})
            assert response.status_code == 422
            assert "private" not in response.text and "123456789" not in response.text
        assert (
            client.post(
                "/copilot/evidence", json={"query": "test", "top_k": 100}
            ).status_code
            == 422
        )
        assert (
            "access-control-allow-origin"
            not in client.get(
                "/health", headers={"Origin": "https://unknown.example"}
            ).headers
        )


def test_invalid_threshold(monkeypatch):
    monkeypatch.setenv("FRAUD_THRESHOLD", "nan")
    with pytest.raises(ValueError, match="FRAUD_THRESHOLD"), TestClient(app):
        pass


def test_errors_are_redacted(payload, monkeypatch, caplog):
    with TestClient(app) as client:
        monkeypatch.setattr(routers, "score", Mock(side_effect=RuntimeError("private")))
        response = client.post("/predict", json=payload)
        assert response.status_code == 500
        for token in ("private", "tx_abc123", "Alice"):
            assert token not in response.text + caplog.text
