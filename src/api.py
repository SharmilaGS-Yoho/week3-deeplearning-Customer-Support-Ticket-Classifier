
from pathlib import Path
from contextlib import asynccontextmanager

import joblib
import numpy as np

from fastapi import FastAPI
from pydantic import BaseModel, Field

base_path = Path(__file__).resolve().parent.parent
model_path = base_path / "models"

models = {}

@asynccontextmanager
async def lifespan(app: FastAPI):
    models["category"] = joblib.load(
        model_path / "category_model.joblib"
    )
    models["priority"] = joblib.load(
        model_path / "priority_model.joblib"
    )
    yield
    models.clear()

app = FastAPI(
    title="Customer Support Ticket Classifier",
    description="Predict ticket category and priority",
    version="1.0.0",
    lifespan=lifespan
)

class TicketRequest(BaseModel):
    text: str = Field(min_length=1)

    @classmethod
    def validate_text(cls, value):
        return value

class BatchTicketRequest(BaseModel):
    tickets: list[TicketRequest] = Field(min_length=1, max_length=100)

@app.get("/health")
def health():
    return {"status": "healthy"}

@app.post("/predict")
def predict(request: TicketRequest):
    text = request.text.strip()

    if not text:
        from fastapi import HTTPException
        raise HTTPException(
            status_code=422,
            detail="Ticket text cannot be empty"
        )

    category_model = models["category"]
    priority_model = models["priority"]

    category = category_model.predict([text])[0]
    priority = priority_model.predict([text])[0]

    category_confidence = float(
        np.max(category_model.predict_proba([text]))
    )

    priority_confidence = float(
        np.max(priority_model.predict_proba([text]))
    )

    return {
        "category": str(category),
        "priority": str(priority),
        "confidence": round(
            (category_confidence + priority_confidence) / 2,
            4
        ),
        "category_confidence": round(category_confidence, 4),
        "priority_confidence": round(priority_confidence, 4)
    }

@app.post("/predict-batch")
def predict_batch(request: BatchTicketRequest):
    return {
        "predictions": [
            predict(ticket) for ticket in request.tickets
        ]
    }
