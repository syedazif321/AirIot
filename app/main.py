# API that predicts the PM2.5 category from a raw sensor reading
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


class Reading(BaseModel):
    raw_pm25: float = Field(ge=0, le=500, examples=[64.6])
    bus: Literal["1B", "1M", "5L", "6S"]
    month: int = Field(ge=1, le=7, examples=[1])  # data is only for January to July


@app.get("/")
def home():
    return {"message": "API is running. Open /docs to try it."}


@app.post("/predict")
def predict(reading: Reading):
    data = pd.DataFrame({
        "RAW PM2.5": [reading.raw_pm25],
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
