import pytest
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


# real rows from the test days, which the model never saw in training
@pytest.mark.parametrize("raw_pm25, bus, month, category", [
    (10.6, "1B", 5, "Good"),
    (20.2, "1B", 3, "Satisfactory"),
    (42.7, "6S", 4, "Moderate"),
    (59.1, "5L", 1, "Poor"),
    (124.8, "1B", 3, "Very Poor"),
])
def test_unseen_readings(raw_pm25, bus, month, category):
    response = client.post("/predict", json={"raw_pm25": raw_pm25, "bus": bus, "month": month})
    assert response.status_code == 200
    assert response.json()["category"] == category


@pytest.mark.parametrize("body", [
    {"raw_pm25": -5, "bus": "1B", "month": 1},       # negative PM2.5
    {"raw_pm25": 40, "bus": "9Z", "month": 1},       # unknown bus
    {"raw_pm25": 40, "bus": "1B", "month": 12},      # month without data
    {"raw_pm25": "high", "bus": "1B", "month": 1},   # not a number
    {"bus": "1B", "month": 1},                       # missing PM2.5
])
def test_invalid_input(body):
    assert client.post("/predict", json=body).status_code == 422
