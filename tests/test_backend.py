from fastapi.testclient import TestClient

from backend.app import app


def test_health_and_telemetry_flow():
    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["status"] == "healthy"

        log_resp = client.post(
            "/api/log-inference",
            json={
                "model_name": "MobileNetV2 (ImageNet)",
                "module": "classification",
                "top_label": "Golden Retriever",
                "confidence": 94.5,
                "inference_time_ms": 14.2,
                "fps": 60,
                "hardware_backend": "webgl",
            },
        )
        assert log_resp.status_code == 200
        assert log_resp.json()["status"] == "recorded"

        analytics = client.get("/api/analytics")
        assert analytics.status_code == 200
        data = analytics.json()
        assert data["total_inferences"] >= 1

        cleared = client.delete("/api/clear-logs")
        assert cleared.status_code == 200
        assert cleared.json()["status"] == "cleared"
