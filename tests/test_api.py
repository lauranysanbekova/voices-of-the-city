def test_health_ok(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and body["model_version"] == "vtest"


def test_predict_returns_valid_topic(client):
    r = client.post("/predict", json={"messages": [{"text": "wake me up alarm at seven please"},
                                                   {"text": "будет ли дождь погода завтра", "lang": "ru"}]})
    assert r.status_code == 200
    body = r.json()
    assert len(body["predictions"]) == 2
    p = body["predictions"][0]
    assert p["topic"] == "alarm"
    assert 0 <= p["confidence"] <= 1
    assert sum(t["p"] for t in p["top_k"]) <= 1 + 1e-6  # top-3 probabilities
    assert body["predictions"][1]["language"] == "ru"
    assert "disclaimer" in body


def test_predict_rejects_empty_text(client):
    assert client.post("/predict", json={"messages": [{"text": "   "}]}).status_code == 422


def test_predict_rejects_too_long_text(client):
    assert client.post("/predict", json={"messages": [{"text": "a" * 1001}]}).status_code == 422


def test_predict_rejects_unknown_language_and_empty_batch(client):
    assert client.post("/predict", json={"messages": [{"text": "hi", "lang": "xx"}]}).status_code == 422
    assert client.post("/predict", json={"messages": []}).status_code == 422


def test_health_503_without_model(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    monkeypatch.setenv("MODEL_DIR", str(tmp_path))
    from app.main import app

    with TestClient(app) as c:
        assert c.get("/health").status_code == 503
