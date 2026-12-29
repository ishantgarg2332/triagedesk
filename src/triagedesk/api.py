"""The API. Start it with:

    PYTHONPATH=src uvicorn triagedesk.api:app --reload
"""
from contextlib import asynccontextmanager

from triagedesk.config import ALIAS, CATEGORY_MODEL, TRACKING_URI  # first: sets MLflow options

import mlflow
import mlflow.sklearn
from fastapi import FastAPI, Request
from mlflow import MlflowClient
from pydantic import BaseModel, Field



class Ticket(BaseModel):
    text: str = Field(min_length=1, max_length=5000)


class Classification(BaseModel):
    category: str
    confidence: float
    model_version: str   # lets you trace any answer back to its training run


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load once at startup, not on every request. The API asks for "the
    # champion", not a file, so promoting a model needs a restart but no
    # code change.
    mlflow.set_tracking_uri(TRACKING_URI)
    version = MlflowClient().get_model_version_by_alias(CATEGORY_MODEL, ALIAS).version
    app.state.model = mlflow.sklearn.load_model(f"models:/{CATEGORY_MODEL}/{version}")
    app.state.version = str(version)
    yield


app = FastAPI(title="TriageDesk", lifespan=lifespan)


@app.get("/health")
def health(request: Request) -> dict:
    return {"status": "ok", "model_version": request.app.state.version}


@app.post("/classify")
def classify(ticket: Ticket, request: Request) -> Classification:
    model = request.app.state.model
    probabilities = model.predict_proba([ticket.text])[0]
    best = probabilities.argmax()
    return Classification(
        category=str(model.classes_[best]),
        confidence=round(float(probabilities[best]), 3),
        model_version=request.app.state.version,
    )
