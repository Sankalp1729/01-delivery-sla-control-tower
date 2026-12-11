import pytest
from fastapi.testclient import TestClient
import pandas as pd
import io
import json

from tower import assistant
from tower.api import app
from tower.assistant import answer
from tower.pipeline import run


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    dest = tmp_path_factory.mktemp("finished")
    report = run("synthetic", dest / "raw", dest)
    return dest, report


def test_local_pipeline_and_api(monkeypatch, built):
    path, report = built
    monkeypatch.setenv("TOWER_DATA_DIR", str(path))
    monkeypatch.delenv("TOWER_OLLAMA_MODEL", raising=False)
    client = TestClient(app)
    assert client.get("/").status_code == 200
    assert "Delivery reliability" in client.get("/").text
    assert client.get("/health").json()["status"] == "ready"
    assert client.get("/api/report").json()["quality"]["unique_events"] == 4800
    sample = dict(item_count=2, seller_count=1, subtotal=175, freight=24, promise_days=9,
                  order_hour=15, order_weekday=2, state="SP")
    scored = client.post("/api/score", json=sample)
    assert scored.status_code == 200
    assert 0 <= scored.json()["risk_score"] <= 1
    assert client.post("/api/score", json={**sample, "seller_count": 3}).status_code == 422
    assert client.post("/api/assistant", json={"question": "replay and duplicate backfill"}).json()["source"] == "report.json#diagnostic_probe"
    assert report["quality"]["repeat_batch_was_noop"]
    run_id = (path / "CURRENT").read_text().strip()
    assert len(pd.read_parquet(path / "runs" / run_id / "order_mart.parquet")) == 1200


def test_unbuilt_api_reports_unavailable(monkeypatch, tmp_path):
    monkeypatch.setenv("TOWER_DATA_DIR", str(tmp_path))
    assert TestClient(app).get("/health").status_code == 503


def test_assistant_stays_within_known_evidence(monkeypatch, built):
    monkeypatch.delenv("TOWER_OLLAMA_MODEL", raising=False)
    _, report = built
    assert answer("Jupiter atmosphere", report)["source"] is None
    assert answer("average precision model holdout", report)["source"] == "report.json#risk"


def test_ollama_can_only_select_vetted_text(monkeypatch, built):
    _, report = built
    monkeypatch.setenv("TOWER_OLLAMA_MODEL", "local")

    class Client:
        angle = {"angle": "tradeoff"}

        def open(self, call, timeout):
            return io.BytesIO(json.dumps({"message": {"content": json.dumps(self.angle)}}).encode())

    client = Client()
    monkeypatch.setattr(assistant.request, "build_opener", lambda *args: client)
    assert answer("replay duplicate", report)["explanation"] == assistant.EXPLANATIONS["replay"]["tradeoff"]
    client.angle = {"angle": "tradeoff", "text": "Invented outcome"}
    assert answer("replay duplicate", report)["explanation"] is None
