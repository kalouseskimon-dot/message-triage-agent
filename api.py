"""Run with a single worker: uvicorn api:app --workers 1  (locks and rate limits are per process)."""
import os
import threading
import time
import uuid
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

import config
import orders
from auth import issue_token, verify_token
from chatbot import TriageService
from logger import get_logger

logger = get_logger("triage_api")


@asynccontextmanager
async def lifespan(app: FastAPI):
    config.require("AUTH_SECRET")
    orders.check_backend()
    if not hasattr(app.state, "service"):
        app.state.service = TriageService()
    yield


app = FastAPI(title="Message Triage Agent API", version="1.0.0", lifespan=lifespan)

_locks = defaultdict(threading.Lock)
_hits = defaultdict(deque)
_guard = threading.Lock()


class ChatRequest(BaseModel):
    message: str = Field(max_length=config.MAX_MESSAGE_CHARS)
    thread_id: str | None = Field(default=None, pattern=r"^[A-Za-z0-9_-]{8,64}$")


class ChatResponse(BaseModel):
    reply: str
    escalated: bool
    ticket_id: int | None
    thread_id: str


def current_customer(authorization: str = Header(default="")) -> str:
    customer_id = verify_token(authorization.removeprefix("Bearer "))
    if not customer_id:
        raise HTTPException(401, "Invalid or expired token.")
    return customer_id


def rate_limit(customer_id: str) -> None:
    now = time.monotonic()
    with _guard:
        hits = _hits[customer_id]
        while hits and now - hits[0] > 60:
            hits.popleft()
        if len(hits) >= config.RATE_LIMIT_PER_MINUTE:
            raise HTTPException(429, "Too many messages. Please wait a minute.")
        hits.append(now)


@app.get("/health")
def health():
    return {"status": "ok"}


def demo_enabled() -> bool:
    # The demo page hands a login to any visitor, so it only works with fake orders.
    return (os.getenv("DEMO_PAGE") == "1" and os.getenv("ALLOW_DEMO_ORDERS") == "1"
            and not os.getenv("ORDERS_API_URL"))


@app.get("/")
def demo_page():
    if not demo_enabled():
        raise HTTPException(404)
    return FileResponse(Path(__file__).with_name("index.html"))

@app.get("/demo-token")
def demo_token():
    if not demo_enabled():
        raise HTTPException(404)
    return {"token": issue_token("demo-customer")}


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest, request: Request, customer_id: str = Depends(current_customer)):
    text = req.message.strip()
    if not text:
        raise HTTPException(400, "Message cannot be empty.")
    rate_limit(customer_id)
    thread_id = req.thread_id or str(uuid.uuid4())

    with _guard:
        lock = _locks[f"{customer_id}:{thread_id}"]
    try:
        with lock:
            result = request.app.state.service.chat(customer_id, thread_id, text)
    except Exception as exc:
        logger.error("Error handling /chat | %s", type(exc).__name__)
        raise HTTPException(500, "Internal error. Please try again.") from None
    return ChatResponse(thread_id=thread_id, **{k: result[k] for k in ("reply", "escalated", "ticket_id")})