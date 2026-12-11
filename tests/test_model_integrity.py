import joblib
from fastapi.testclient import TestClient

from tower.api import app
from tower.model_artifact import write_manifest


def test_scoring_rejects_modified_artifact_before_loading(tmp_path, monkeypatch):
    tag = "0" * 18
    run = tmp_path / "runs" / tag
    run.mkdir(parents=True)
    (tmp_path / "CURRENT").write_text(tag, encoding="utf-8")
    (run / "report.json").write_text("{}", encoding="utf-8")
    model_file = run / "model.joblib"
    joblib.dump({"fixture": True}, model_file)
    monkeypatch.setenv("TOWER_DATA_DIR", str(tmp_path))
    with TestClient(app) as client:
        assert client.get("/health").status_code == 503
        write_manifest(model_file)
        assert client.get("/health").status_code == 200
        model_file.write_bytes(b"modified bytes")
        order = {"item_count": 1, "seller_count": 1, "subtotal": 24, "freight": 4,
                 "promise_days": 7, "order_hour": 9, "order_weekday": 2, "state": "SP"}
        assert client.get("/health").status_code == 503
        assert client.post("/api/score", json=order).status_code == 503
