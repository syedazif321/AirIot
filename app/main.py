"""API that predicts the PM2.5 category from a raw sensor reading."""
import logging
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("api")

MODEL_PATH = Path(__file__).parent.parent / "models" / "final_model.joblib"
model = joblib.load(MODEL_PATH)

app = FastAPI(
    title="PM2.5 Category API",
    description="Predicts the PM2.5 category from a raw low-cost sensor reading.",
)


class Reading(BaseModel):
    raw_pm25: float = Field(ge=0, le=500, description="Raw PM2.5 from the sensor", examples=[64.6])
    bus: Literal["1B", "1M", "5L", "6S"] = Field(description="Bus route", examples=["1B"])
    month: int = Field(ge=1, le=7, description="Month, 1 to 7 (the model has data for January to July)", examples=[1])


class Prediction(BaseModel):
    category: str
    confidence: float


@app.get("/")
def home():
    return {"message": "PM2.5 Category API is running. Open /docs to try it."}


@app.post("/predict", response_model=Prediction)
def predict(reading: Reading):
    data = pd.DataFrame([{
        "RAW PM2.5": reading.raw_pm25,
        "Bus Route": reading.bus,
        "Month": reading.month,
    }])
    try:
        probabilities = model.predict_proba(data)[0]
    except Exception:
        logger.exception("Prediction failed")
        raise HTTPException(status_code=500, detail="Prediction failed")

    best = probabilities.argmax()
    result = Prediction(category=model.classes_[best], confidence=round(float(probabilities[best]), 3))
    logger.info("%s -> %s", reading.model_dump(), result.category)
    return result
