
import sys
from pathlib import Path

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "src")
)

import pytest
from fastapi.testclient import TestClient
from api import app


@pytest.fixture
def client():
    with TestClient(app) as test_client:
        yield test_client


def test_health(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_valid_prediction(client):
    response = client.post(
        "/predict",
        json={"text": "I was charged twice"}
    )

    assert response.status_code == 200

    data = response.json()

    assert "category" in data
    assert "priority" in data
    assert "category_confidence" in data
    assert "priority_confidence" in data

    assert 0 <= data["category_confidence"] <= 1
    assert 0 <= data["priority_confidence"] <= 1


def test_empty_text(client):
    response = client.post(
        "/predict",
        json={"text": ""}
    )

    assert response.status_code == 422


def test_missing_text(client):
    response = client.post(
        "/predict",
        json={}
    )

    assert response.status_code == 422


def test_batch_prediction(client):
    response = client.post(
        "/predict-batch",
        json={
            "tickets": [
                {"text": "I was charged twice"},
                {"text": "My application keeps crashing"}
            ]
        }
    )

    assert response.status_code == 200
    assert len(response.json()["predictions"]) == 2
