"""FastAPI service for the care copilot: health, refund-risk prediction, ticket triage and the care agent.

Run locally with a single worker (session memory lives in this process):
    python -m uvicorn app:app --host 127.0.0.1 --port 8000
"""

import datetime as dt
import logging
import threading
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Literal, Optional

from fastapi import FastAPI, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictFloat, StrictInt, field_validator

from src.agent import run_agent
from src.memory import Memory
from src.predict import CHAMPION_VERSION, RISK_THRESHOLD, _segment_lookup, _segmenter, load_model, predict_one
from src.rag import default_store
from src.text import classify_ticket, get_embedder, load_classifier
from src.tools import orders_table

logger = logging.getLogger("care_api")

CITIES = Literal["Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune", "Chennai", "Jaipur", "Lucknow", "Indore",
                 "Coimbatore"]
CITY_TIERS = Literal["Metro", "Tier-2"]
CUISINES = Literal["North Indian", "South Indian", "Biryani", "Fast Food", "Desserts", "Chinese"]
MEMBERSHIPS = Literal["Basic", "Silver", "Gold"]
PAYMENT_MODES = Literal["UPI", "Card", "Cash on Delivery", "Wallet"]
WEATHER = Literal["Clear", "Rain"]
SESSION_ID_PATTERN = r"^[A-Za-z0-9_-]{1,64}$"


class OrderRequest(BaseModel):
    """One cleaned order record as stored in data/processed/orders_clean.csv, without refund_requested."""

    model_config = ConfigDict(extra="forbid")

    order_id: Optional[str] = Field(None, pattern=r"^ORD\d{6}$")
    customer_id: str = Field(..., min_length=1, max_length=32)
    order_date: dt.date
    order_hour: StrictInt = Field(..., ge=0, le=23)
    city: CITIES
    city_tier: CITY_TIERS
    cuisine_category: CUISINES
    membership_level: MEMBERSHIPS
    payment_mode: PAYMENT_MODES
    weather: WEATHER
    items_count: StrictInt = Field(..., ge=1, le=50)
    order_value_inr: StrictFloat = Field(..., gt=0, le=100000, allow_inf_nan=False)
    delivery_distance_km: StrictFloat = Field(..., gt=0, le=100, allow_inf_nan=False)
    promised_eta_min: StrictInt = Field(..., gt=0, le=600)
    actual_delivery_min: StrictInt = Field(..., gt=0, le=1440)
    restaurant_rating: StrictFloat = Field(..., ge=1, le=5, allow_inf_nan=False)
    customer_age: StrictFloat = Field(..., ge=13, le=120, allow_inf_nan=False)
    customer_tenure_days: StrictInt = Field(..., ge=0, le=20000)
    orders_last_90d: StrictInt = Field(..., ge=0, le=1000)
    avg_order_value_inr: StrictFloat = Field(..., gt=0, le=100000, allow_inf_nan=False)
    is_high_value_order: StrictBool


class RiskResponse(BaseModel):
    risk_probability: StrictFloat = Field(..., ge=0, le=1)
    risk_threshold: float
    risk_flag: bool
    model_version: str


class TriageRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str = Field(..., max_length=2000)

    @field_validator("text")
    @classmethod
    def not_blank(cls, value):
        if not value.strip():
            raise ValueError("text must not be empty or whitespace")
        return value


class TriageResponse(BaseModel):
    category: str
    confidence: StrictFloat = Field(..., ge=0, le=1, description="Classifier softmax score; not a calibrated probability.")


class AskRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    message: str = Field(..., max_length=2000)
    session_id: str = Field(..., pattern=SESSION_ID_PATTERN)

    @field_validator("message")
    @classmethod
    def not_blank(cls, value):
        if not value.strip():
            raise ValueError("message must not be empty or whitespace")
        return value


class AskResponse(BaseModel):
    answer: str
    trace: List[Dict[str, Any]]
    session_id: str
    turn: int


class HealthResponse(BaseModel):
    status: str
    model_version: str
    detail: Optional[str] = None


class SessionStore:
    """In-process Memory objects keyed by session_id, with one lock per session."""

    def __init__(self):
        self._sessions = {}
        self._locks = {}
        self._guard = threading.Lock()

    def get(self, session_id):
        with self._guard:
            if session_id not in self._sessions:
                self._sessions[session_id] = Memory()
                self._locks[session_id] = threading.Lock()
            return self._sessions[session_id], self._locks[session_id]

    def __contains__(self, session_id):
        return session_id in self._sessions

    def __len__(self):
        return len(self._sessions)


ARTIFACT_LOADERS = {
    "refund_model": lambda: load_model(CHAMPION_VERSION),
    "segmenter": _segmenter,
    "segment_lookup": _segment_lookup,
    "orders": orders_table,
    "policy_store": default_store,
    "ticket_classifier": load_classifier,
    "embedder": get_embedder,
}


def check_artifacts():
    """Names of artifacts that fail to load; loaders are cached, so this is cheap after startup."""
    failed = []
    for name, loader in ARTIFACT_LOADERS.items():
        try:
            loader()
        except Exception:
            logger.exception("Artifact %s failed to load", name)
            failed.append(name)
    return failed


@asynccontextmanager
async def lifespan(application):
    application.state.startup_failures = check_artifacts()
    yield


app = FastAPI(title="Swiggy Care Copilot API", version="1.0.0", lifespan=lifespan,
              description="Local API over the synthetic care-copilot models. Predictions are advisory only.")
app.state.sessions = SessionStore()


def error_response(status, error, detail):
    return JSONResponse(status_code=status, content={"error": error, "detail": detail})


@app.exception_handler(RequestValidationError)
async def validation_handler(request: Request, exc: RequestValidationError):
    errors = exc.errors()
    if any(e.get("type") == "json_invalid" for e in errors):
        return error_response(400, "invalid_json", "Request body is not valid JSON.")
    details = [{"field": ".".join(str(p) for p in e.get("loc", []) if p != "body"), "message": e.get("msg"),
                "type": e.get("type")} for e in errors]
    return error_response(422, "validation_error", details)


@app.exception_handler(Exception)
async def unhandled_handler(request: Request, exc: Exception):
    logger.exception("Unhandled error on %s", request.url.path)
    return error_response(500, "internal_error", "The request could not be processed.")


def unavailable(failed):
    return error_response(503, "service_unavailable", f"Required artifacts are not available: {', '.join(failed)}")


@app.get("/health", response_model=HealthResponse, response_model_exclude_none=True)
def health():
    """Ready only when every model and data artifact loads."""
    failed = check_artifacts()
    if failed:
        return JSONResponse(status_code=503, content={"status": "unavailable", "model_version": CHAMPION_VERSION,
                                                      "detail": f"Artifacts not available: {', '.join(failed)}"})
    return {"status": "ok", "model_version": CHAMPION_VERSION}


@app.post("/predict-risk", response_model=RiskResponse)
def predict_risk(order: OrderRequest):
    """Refund-request probability from the champion pipeline (post-delivery features; advisory only)."""
    record = order.model_dump()
    record["order_date"] = order.order_date.isoformat()
    if record["order_id"] is None:
        record.pop("order_id")
    try:
        probability = predict_one(record)
    except (OSError, EOFError):
        return unavailable(["refund_model"])
    if not 0.0 <= probability <= 1.0:
        return error_response(500, "internal_error", "Model returned an out-of-range probability.")
    return {"risk_probability": probability, "risk_threshold": RISK_THRESHOLD,
            "risk_flag": probability >= RISK_THRESHOLD, "model_version": CHAMPION_VERSION}


@app.post("/triage", response_model=TriageResponse)
def triage(request: TriageRequest):
    """Ticket category from the selected Part C classifier; 'unknown' with confidence 0 for content-free text."""
    try:
        category, confidence = classify_ticket(request.text)
    except (OSError, EOFError):
        return unavailable(["ticket_classifier"])
    return {"category": category, "confidence": confidence}


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest):
    """Run the care agent with the session's memory; business refusals come back as normal answers."""
    session, lock = app.state.sessions.get(request.session_id)
    with lock:
        result = run_agent(request.message, session)
        turn = session.turn
    return {"answer": result["answer"], "trace": jsonable_encoder(result["trace"]),
            "session_id": request.session_id, "turn": turn}
