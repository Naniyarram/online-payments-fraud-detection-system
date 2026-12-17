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
    for name in ("API_KEY", "GROQ_API_KEY", "GROQ_MODEL", "FRAUD_THRESHOLD", "RATE_LIMIT"):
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
        assert report["copilot_source"] == "fallback"
        chat = client.post(
            "/copilot/chat",
            json={"question": "Why?", "report_context": report["analyst_report"]},
        ).json()
        assert chat["copilot_source"] == "fallback"
        assert "offline" in chat["answer"]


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


@pytest.mark.parametrize(
    "outcome",
    [
        "success", "contradiction", "invented", "certainty", "invalid", "empty", "truncated",
        "401", "404", "429", "503", "timeout", "network", "unexpected",
    ],
)
def test_groq_transport(outcome, payload, monkeypatch, caplog):
    """Use the real SDK and an isolated HTTP transport. No outbound requests."""
    import httpx
    from groq import Groq

    from src.genai import copilot

    calls = []

    def respond(request):
        calls.append(json.loads(request.content))
        if outcome == "timeout":
            raise httpx.ReadTimeout("private")
        if outcome == "network":
            raise httpx.ConnectError("private")
        if outcome == "unexpected":
            raise RuntimeError("private")
        if outcome in ("401", "404", "429", "503"):
            return httpx.Response(int(outcome), json={"error": {"message": "private"}})
        if outcome == "invalid":
            return httpx.Response(200, json={"choices": []})
        text = (
            "ALERT at 99%"
            if outcome == "contradiction"
            else "Review the opposing SHAP contributions."
        )
        if outcome == "invented":
            text = "new_device raised the score."
        if outcome == "certainty":
            text = "The transaction is definitely fraudulent."
        if outcome == "empty":
            text = "   "
        if outcome == "success" and len(calls) == 2:
            text = "0.74\u202f% is below 35%. customer_pagerank (−0.8173) lowered the score."
        return httpx.Response(
            200,
            json={
                "id": "test",
                "created": 1,
                "model": calls[-1]["model"],
                "object": "chat.completion",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": text},
                        "finish_reason": "length" if outcome == "truncated" else "stop",
                    }
                ],
            },
        )

    monkeypatch.setenv("GROQ_API_KEY", secrets.token_hex(32))
    if outcome == "404":
        monkeypatch.setenv("GROQ_MODEL", "invalid-test-model")
    with httpx.Client(transport=httpx.MockTransport(respond)) as transport:
        monkeypatch.setattr(
            copilot, "Groq", lambda **kwargs: Groq(http_client=transport, **kwargs)
        )
        with TestClient(app) as client:
            prediction = client.post("/predict", json=payload).json()
            assert not calls
            data = client.post("/explain", json=payload).json()
            assert len(calls) == 1
            expected = "invalid-test-model" if outcome == "404" else "openai/gpt-oss-20b"
            assert calls[0]["model"] == expected
            assert data["fraud_probability"] == prediction["fraud_probability"]
            assert data["shap_insights"]["top_legit_contributors"]
            report = data["analyst_report"]
            assert "APPROVE" in report and "0.74%" in report
            assert "99%" not in report
            chat = client.post(
                "/copilot/chat",
                json={"question": "Why?", "report_context": report},
            ).json()
            assert len(calls) == 2
            assert calls[-1]["model"] == expected
            source = "groq" if outcome == "success" else "fallback"
            assert chat["copilot_source"] == data["copilot_source"] == source
            if outcome == "success":
                assert "customer_pagerank" in chat["answer"]
                assert "AI interpretation (verify before use)" in report
                assert "Review the opposing SHAP contributions." in report
            else:
                assert "unavailable" in report
                assert "unavailable" in chat["answer"]
            assert client.post("/predict", json=payload).json() == prediction
            observed = json.dumps(calls) + caplog.text + report + chat["answer"]
            for token in ("Alice", "123456789", "tx_abc123", "private"):
                assert token not in observed


def test_close_to_threshold():
    from src.genai.copilot import FraudCopilot

    copilot = FraudCopilot(Mock())
    report = copilot.generate_analyst_report({}, {}, 0.34996662)
    assert "APPROVE" in report.text
    assert "34.996662%" in report.text
    assert "ALERT" in copilot.generate_analyst_report({}, {}, 0.35).text


@pytest.mark.parametrize(
    "answer",
    [
        "merch_lat raised the probability by 0.3472 percentage points.",
        "Higher latitude values raise the fraud score.",
        "Higher pagerank values lower the fraud score.",
    ],
)
def test_unsupported_shap_interpretation(answer):
    from src.genai.copilot import _supported

    evidence = "merch_lat (+0.3472), customer_pagerank (-0.7894)"
    assert not _supported(answer, evidence)
    assert _supported("merch_lat raised this score by 0.3472 log-odds.", evidence)


def test_shap_units_and_ranking(payload):
    from math import exp

    with TestClient(app) as client:
        report = client.post("/explain", json=payload).json()
        insights = report["shap_insights"]
        margin = insights["prediction_value"]
        assert 1 / (1 + exp(-margin)) == pytest.approx(
            report["fraud_probability"], abs=1e-6
        )
        assert insights["top_fraud_contributors"][0]["feature"] == "cum_mean_24h"
        assert insights["top_legit_contributors"][0]["feature"] == "customer_pagerank"
