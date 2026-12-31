# API that predicts the PM2.5 category from a sensor reading
import logging
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

logging.basicConfig(level=logging.INFO)

model = joblib.load(Path(__file__).parent.parent / "models/final_model.joblib")
app = FastAPI(title="PM2.5 Category API")


# the limits follow the data used for training
class Reading(BaseModel):
    raw_pm25: float = Field(ge=0, le=500, examples=[50.9])
    raw_pm10: float = Field(ge=0, le=500, examples=[141.2])
    temperature: float = Field(ge=5, le=60, examples=[25.23])
    humidity: float = Field(ge=0, le=100, examples=[45.76])
    speed: float = Field(ge=0, le=100, examples=[34.74])
    latitude: float = Field(ge=17, le=18, examples=[17.38234])
    longitude: float = Field(ge=78, le=79, examples=[78.558126])
    hour: int = Field(ge=5, le=19, examples=[7])
    bus: Literal["1B", "1M", "5L", "6S"] = Field(examples=["6S"])
    month: int = Field(ge=1, le=7, examples=[2])


@app.get("/")
def home():
    return {"message": "API is running. Open /docs to try it."}


@app.post("/predict")
def predict(reading: Reading):
    data = pd.DataFrame({
        "RAW PM2.5": [reading.raw_pm25],
        "RAW PM10": [reading.raw_pm10],
        "Temperature(C)": [reading.temperature],
        "Humidity(%)": [reading.humidity],
        "Speed": [reading.speed],
        "Latitude": [reading.latitude],
        "Longitude": [reading.longitude],
        "Hour": [reading.hour],
        "Bus Route": [reading.bus],
        "Month": [reading.month],
    })
    try:
        category = model.predict(data)[0]
        confidence = model.predict_proba(data).max()
    except Exception as error:
        logging.error("Prediction failed: %s", error)
        raise HTTPException(status_code=500, detail="Prediction failed")

    logging.info("Input: %s, Prediction: %s", reading, category)
    return {"category": category, "confidence": round(float(confidence), 3)}
