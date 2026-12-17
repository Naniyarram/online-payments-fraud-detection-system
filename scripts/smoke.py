import json
import os
from pathlib import Path

import requests
from streamlit.testing.v1 import AppTest

url = os.environ["API_URL"]
payload = json.loads(Path("tests/transaction.json").read_text())
headers = {"X-API-Key": os.environ["API_KEY"]}
assert requests.get(url + "/health", timeout=10).json()["status"] == "healthy"
assert requests.get(url + "/ready", timeout=10).json()["features"] == 38
assert requests.post(url + "/predict", json=payload, timeout=10).status_code == 401
prediction = requests.post(
    url + "/predict", json=payload, headers=headers, timeout=10
).json()
assert abs(prediction["fraud_probability"] - 0.00737361) < 1e-6
app = AppTest.from_file(str(Path("app.py").resolve()), default_timeout=45).run()
assert not app.exception and any("Online" in s.value for s in app.success)
for i in range(1, 6):
    app.radio[0].set_value(app.radio[0].options[i]).run()
    if i in (1, 3):
        app.button[0].click().run()
    if i == 1:
        assert app.session_state["analysis_done"]
        report = app.session_state["explain_data"]
        assert (
            report["fraud_probability"]
            == app.session_state["pred_data"]["fraud_probability"]
        )
        assert report["shap_insights"]["top_legit_contributors"]
    if i == 3:
        assert any("Retrieved 3" in s.value for s in app.subheader)
    assert not app.exception
print("Authenticated model, dashboard, SHAP and case search passed")
