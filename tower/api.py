import json
import os
import re
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field, model_validator
from threadpoolctl import threadpool_limits

from .assistant import answer
from .model_artifact import ModelIntegrityError, load_model, verified_bytes
from .risk import INPUT_COLUMNS

app = FastAPI(title="Delivery SLA Control Tower", version="1.0.0")


class Order(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    item_count: int = Field(ge=1, le=1000)
    seller_count: int = Field(ge=1, le=1000)
    subtotal: float = Field(ge=0, le=1_000_000)
    freight: float = Field(ge=0, le=1_000_000)
    promise_days: int = Field(ge=0, le=365)
    order_hour: int = Field(ge=0, le=23)
    order_weekday: int = Field(ge=0, le=6)
    state: str = Field(pattern=r"^[A-Z]{2}$")

    @model_validator(mode="after")
    def seller_count_is_possible(self):
        if self.seller_count > self.item_count:
            raise ValueError("seller_count cannot exceed item_count")
        return self


class Question(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    question: str = Field(min_length=3, max_length=250)


def active_run():
    folder = Path(os.getenv("TOWER_DATA_DIR", "runtime/synthetic")).resolve()
    try:
        tag = (folder / "CURRENT").read_text(encoding="utf-8").strip()
    except OSError as exc:
        raise HTTPException(503, "Build the warehouse before starting the dashboard.") from exc
    if not re.fullmatch(r"[a-f0-9]{18}", tag):
        raise HTTPException(503, "The warehouse manifest is invalid.")
    run = folder / "runs" / tag
    if not all((run / name).is_file() for name in ("report.json", "model.joblib")):
        raise HTTPException(503, "The active warehouse run is incomplete.")
    return run


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(Path(__file__).resolve().parent / "dashboard.html")


@app.get("/health")
def health():
    run = active_run()
    try:
        verified_bytes(run / "model.joblib")
    except ModelIntegrityError as error:
        raise HTTPException(503, "The active model failed integrity verification.") from error
    return {"status": "ready", "run": run.name}


@app.get("/api/report")
def report():
    run = active_run()
    return {"run": run.name, **json.loads((run / "report.json").read_text(encoding="utf-8"))}


@app.post("/api/score")
def score(order: Order):
    run = active_run()
    try:
        bundle = load_model(run / "model.joblib")
    except ModelIntegrityError as error:
        raise HTTPException(503, "The active model failed integrity verification.") from error
    features = pd.DataFrame([order.model_dump()], columns=INPUT_COLUMNS)
    with threadpool_limits(limits=3):
        risk = float(bundle["model"].predict_proba(features)[0, 1])
    return {"risk_score": risk, "threshold": bundle["threshold"], "review": risk >= bundle["threshold"],
            "model": bundle["name"], "run": run.name}


@app.post("/api/assistant")
def ask(question: Question):
    return answer(question.question, report())
