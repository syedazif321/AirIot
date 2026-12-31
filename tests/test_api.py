from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_correct_input():
    # real rows from the test days, not used in training
    rows = [
        (10.6, "1B", 5, "Good"),
        (20.2, "1B", 3, "Satisfactory"),
        (42.7, "6S", 4, "Moderate"),
        (59.1, "5L", 1, "Poor"),
        (124.8, "1B", 3, "Very Poor"),
    ]
    for raw_pm25, bus, month, category in rows:
        response = client.post("/predict", json={"raw_pm25": raw_pm25, "bus": bus, "month": month})
        assert response.status_code == 200
        assert response.json()["category"] == category


def test_negative_pm25():
    response = client.post("/predict", json={"raw_pm25": -5, "bus": "1B", "month": 1})
    assert response.status_code == 422


def test_unknown_bus():
    response = client.post("/predict", json={"raw_pm25": 40, "bus": "9Z", "month": 1})
    assert response.status_code == 422


def test_wrong_month():
    response = client.post("/predict", json={"raw_pm25": 40, "bus": "1B", "month": 12})
    assert response.status_code == 422


def test_text_instead_of_number():
    response = client.post("/predict", json={"raw_pm25": "high", "bus": "1B", "month": 1})
    assert response.status_code == 422


def test_missing_pm25():
    response = client.post("/predict", json={"bus": "1B", "month": 1})
    assert response.status_code == 422
