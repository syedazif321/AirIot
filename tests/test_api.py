from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)

# a real row from the test days, not used in training
GOOD_INPUT = {
    "raw_pm25": 50.9, "raw_pm10": 141.2, "temperature": 25.23, "humidity": 45.76, "speed": 34.74,
    "latitude": 17.38234, "longitude": 78.558126, "hour": 7, "bus": "6S", "month": 2,
}


def send(**changes):
    return client.post("/predict", json={**GOOD_INPUT, **changes})


def test_moderate():
    response = send()
    assert response.status_code == 200
    assert response.json()["category"] == "Moderate"


def test_good():
    response = send(raw_pm25=11.1, raw_pm10=17.8, temperature=27.5, humidity=58.55, speed=0.04,
                    latitude=17.726368, longitude=78.253993, hour=7, bus="5L", month=5)
    assert response.json()["category"] == "Good"


def test_satisfactory():
    response = send(raw_pm25=27.4, raw_pm10=113.5, temperature=37.4, humidity=24.22, speed=34.8,
                    latitude=17.509789, longitude=78.447976, hour=17, bus="1B", month=3)
    assert response.json()["category"] == "Satisfactory"


def test_poor():
    response = send(raw_pm25=65.1, raw_pm10=229.6, temperature=26.22, humidity=43.19, speed=39.28,
                    latitude=17.462139, longitude=78.431283, hour=7, bus="1B", month=2)
    assert response.json()["category"] == "Poor"


def test_very_poor():
    response = send(raw_pm25=83.4, raw_pm10=152.4, temperature=23.05, humidity=58.16, speed=29.35,
                    latitude=17.407367, longitude=78.554166, hour=7, bus="6S", month=2)
    assert response.json()["category"] == "Very Poor"


def test_wrong_input():
    assert send(raw_pm25=-5).status_code == 422
    assert send(raw_pm25="high").status_code == 422
    assert send(temperature=-36).status_code == 422
    assert send(bus="9Z").status_code == 422
    assert send(month=12).status_code == 422


def test_missing_input():
    body = GOOD_INPUT.copy()
    del body["raw_pm25"]
    assert client.post("/predict", json=body).status_code == 422
