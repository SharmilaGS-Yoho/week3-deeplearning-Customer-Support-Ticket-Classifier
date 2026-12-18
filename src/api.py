
import joblib
import torch

from pathlib import Path
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)

# PROJECT PATHS
base_path = Path(__file__).resolve().parent.parent
model_path = base_path / "models"

# MODEL STORAGE
models = {}


# LOAD MODELS ONCE WHEN API STARTS
@asynccontextmanager
async def lifespan(app: FastAPI):

    # LOAD CATEGORY MODEL
    models["category"] = joblib.load(
        model_path / "category_model.joblib"
    )

    # LOAD PRIORITY TOKENIZER
    priority_path = model_path / "distilbert_priority"

    models["priority_tokenizer"] = AutoTokenizer.from_pretrained(
        priority_path
    )

    # LOAD PRIORITY MODEL
    models["priority"] = (
        AutoModelForSequenceClassification.from_pretrained(
            priority_path
        )
    )

    models["priority"].eval()

    models["device"] = torch.device("cpu")

    models["priority"].to(models["device"])

    yield

    models.clear()


# CREATE FASTAPI APPLICATION
app = FastAPI(
    title="Customer Support Ticket Classifier",
    description="Predict ticket category and priority",
    version="1.0.0",
    lifespan=lifespan
)


# REQUEST VALIDATION
class TicketRequest(BaseModel):
    text: str = Field(min_length=1)


class BatchTicketRequest(BaseModel):
    tickets: list[TicketRequest] = Field(
        min_length=1,
        max_length=100
    )


# PRIORITY PREDICTION FUNCTION
def predict_priority(text):

    tokenizer = models["priority_tokenizer"]
    model = models["priority"]
    device = models["device"]

    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=128
    )

    inputs = {
        key: value.to(device)
        for key, value in inputs.items()
    }

    with torch.no_grad():
        outputs = model(**inputs)

    probabilities = torch.softmax(
        outputs.logits,
        dim=-1
    )

    confidence, predicted_index = torch.max(
        probabilities,
        dim=-1
    )

    priority = model.config.id2label[
        predicted_index.item()
    ]

    return (
        priority,
        float(confidence.item())
    )


# HEALTH ENDPOINT
@app.get("/health")
def health():

    return {
        "status": "healthy",
        "models_loaded": bool(models)
    }


# SINGLE TICKET PREDICTION
@app.post("/predict")
def predict(request: TicketRequest):

    text = request.text.strip()

    if not text:
        raise HTTPException(
            status_code=422,
            detail="Ticket text cannot be empty"
        )

    # CATEGORY PREDICTION USING TF-IDF
    category_model = models["category"]

    category = category_model.predict([text])[0]

    category_confidence = max(
        category_model.predict_proba([text])[0]
    )

    # PRIORITY PREDICTION USING DISTILBERT
    priority, priority_confidence = predict_priority(text)

    return {
        "text": text,
        "category": str(category),
        "priority": str(priority),
        "category_confidence": round(
            float(category_confidence), 4
        ),
        "priority_confidence": round(
            priority_confidence, 4
        )
    }


# BATCH PREDICTION
@app.post("/predict-batch")
def predict_batch(request: BatchTicketRequest):

    return {
        "predictions": [
            predict(ticket)
            for ticket in request.tickets
        ]
    }
