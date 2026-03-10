from pathlib import Path
from typing import Dict

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field


app = FastAPI(title="ESG Risk Prediction API", version="1.0.0")

# Global objects loaded once when the application starts.
model = None
scaler = None


class ESGFeatures(BaseModel):
    # Economic indicators
    gdp: float = Field(..., description="Gross Domestic Product")
    population: float = Field(..., description="Population count")

    # Energy consumption indicators
    coal_consumption: float
    gas_consumption: float
    oil_consumption: float
    renewables_consumption: float
    solar_consumption: float
    wind_consumption: float
    hydro_consumption: float


RISK_LABELS: Dict[int, str] = {
    0: "Low Risk",
    1: "Medium Risk",
    2: "High Risk",
}


@app.on_event("startup")
def load_artifacts() -> None:
    """Load model artifacts once at startup using project-relative paths."""
    global model, scaler

    # backend/app.py -> project root -> Models/
    project_root = Path(__file__).resolve().parent.parent
    model_path = project_root / "Models" / "green_esg_model.pkl"
    scaler_path = project_root / "Models" / "scaler.pkl"

    try:
        model = joblib.load(model_path)
        scaler = joblib.load(scaler_path)
    except Exception as exc:
        raise RuntimeError(f"Failed to load model artifacts: {exc}") from exc


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request, exc: RequestValidationError):
    """Return a cleaner validation message for missing/invalid fields."""
    return JSONResponse(
        status_code=422,
        content={
            "message": "Invalid request body. Please provide all required numeric fields.",
            "details": exc.errors(),
        },
    )


@app.get("/")
def health_check():
    """Health endpoint to verify the API is running."""
    return {"message": "ESG Risk Prediction API is running"}


@app.post("/predict")
def predict_risk(payload: ESGFeatures):
    """Predict ESG sustainability risk level from validated input features."""
    if model is None or scaler is None:
        raise HTTPException(status_code=500, detail="Model artifacts are not loaded.")

    # Extract features in the exact order used during model training.
    feature_values = [
        payload.gdp,
        payload.population,
        payload.coal_consumption,
        payload.gas_consumption,
        payload.oil_consumption,
        payload.renewables_consumption,
        payload.solar_consumption,
        payload.wind_consumption,
        payload.hydro_consumption,
    ]

    # Convert to NumPy and reshape to a single-row sample: (1, -1).
    features_array = np.array(feature_values, dtype=float).reshape(1, -1)

    # Apply the saved scaler before making predictions.
    scaled_features = scaler.transform(features_array)

    # Get class prediction and convert it to a human-readable risk label.
    prediction = int(model.predict(scaled_features)[0])
    risk_level = RISK_LABELS.get(prediction, "Unknown Risk")

    return {"risk_level": risk_level}
