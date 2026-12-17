"""Presentation and session checks using synthetic API responses only."""

from pathlib import Path
from unittest.mock import Mock

import requests
from streamlit.testing.v1 import AppTest


def test_threshold_display_and_chat_reset(monkeypatch):
    ready = Mock(status_code=200)
    ready.json.return_value = {"threshold": 0.35}
    monkeypatch.setattr(requests, "get", Mock(return_value=ready))
    contexts = []
    reports = iter(["Transaction A", "Transaction B"])

    def post(url, json, **kwargs):
        if url.endswith("/predict"):
            data = {
                "decision": "APPROVE",
                "fraud_probability": 0.3499666154384613,
                "threshold_applied": 0.35,
            }
        elif url.endswith("/explain"):
            data = {"analyst_report": next(reports)}
        else:
            assert url.endswith("/copilot/chat")
            contexts.append(json["report_context"])
            data = {"answer": "Earlier answer", "copilot_source": "groq"}
        response = Mock()
        response.json.return_value = data
        return response

    monkeypatch.setattr(requests, "post", post)
    path = Path(__file__).resolve().parents[1] / "app.py"
    app = AppTest.from_file(str(path), default_timeout=15).run()
    audit, chat = app.radio[0].options[1], app.radio[0].options[-1]
    app.radio[0].set_value(audit).run()
    app.button[0].click().run()
    assert [m.value for m in app.metric] == [
        "APPROVE", "34.996662%", "35.000000%", "-0.003338 pp"
    ]
    assert any("34.996662%" in message.value for message in app.success)
    app.radio[0].set_value(chat).run()
    app.chat_input[0].set_value("First question").run()
    app.chat_input[0].set_value("Follow up").run()
    assert contexts[0] == "Transaction A"
    assert "First question" in contexts[1] and "Earlier answer" in contexts[1]
    app.radio[0].set_value(audit).run()
    app.number_input[0].set_value(2.0)
    app.button[0].click().run()
    app.radio[0].set_value(chat).run()
    assert not app.session_state["chat_history"]
    app.chat_input[0].set_value("New question").run()
    assert contexts[2] == "Transaction B"
    assert not app.exception
