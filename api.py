from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from chatbot import graph
from logger import get_logger
from fastapi.responses import RedirectResponse




logger = get_logger("triage_api")
app = FastAPI(title="Message Triage Agent API", version="0.1.0")

@app.get("/", include_in_schema=False)
def root() -> RedirectResponse:
    return RedirectResponse(url="/docs")


class ChatRequest(BaseModel):
    message: str
    escalated: bool = False


class ChatResponse(BaseModel):
    reply: str
    escalated: bool


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest) -> ChatResponse:
    text = req.message.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Message cannot be empty.")

    if req.escalated:
        return ChatResponse(
            reply="This conversation has already been escalated to a human specialist.",
            escalated=True,
        )

    try:
        logger.info("POST /chat received | escalated=%s | msg=%r", req.escalated, text[:120])
        result = graph.invoke({
            "messages": [("user", text)],
            "escalated": req.escalated,
        })
        last_msg = result["messages"][-1]
        reply_text = getattr(last_msg, "text", "") or str(last_msg.content)
        is_escalated = bool(result.get("escalated", False))
        logger.info("POST /chat completed | escalated=%s", is_escalated)
        return ChatResponse(reply=reply_text, escalated=is_escalated)
    except Exception as exc:
        logger.exception("Error handling /chat request: %s", exc)
        raise HTTPException(status_code=500, detail="Internal agent error.") from exc