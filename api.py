from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from chatbot import build_graph
from logger import get_logger

logger = get_logger("triage_api")
app = FastAPI(title="Message Triage Agent API", version="0.2.0")

graph = build_graph()


class ChatRequest(BaseModel):
    message: str
    thread_id: str = "default-thread"


class ChatResponse(BaseModel):
    reply: str
    escalated: bool
    thread_id: str


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest) -> ChatResponse:
    text = req.message.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Message cannot be empty.")

    config = {"configurable": {"thread_id": req.thread_id}}

    # Check if this thread was already escalated in an earlier turn
    current_state = graph.get_state(config)
    already_escalated = bool(current_state.values.get("escalated", False)) if current_state.values else False
    if already_escalated:
        return ChatResponse(
            reply="This conversation has already been escalated to a human specialist.",
            escalated=True,
            thread_id=req.thread_id,
        )

    try:
        result = graph.invoke({"messages": [("user", text)]}, config=config)
        last_msg = result["messages"][-1]
        reply_text = getattr(last_msg, "text", "") or str(last_msg.content)
        is_escalated = bool(result.get("escalated", False))
        return ChatResponse(
            reply=reply_text,
            escalated=is_escalated,
            thread_id=req.thread_id,
        )
    except Exception as exc:
        logger.exception("Error handling /chat request: %s", exc)
        raise HTTPException(status_code=500, detail="Internal agent error.") from exc