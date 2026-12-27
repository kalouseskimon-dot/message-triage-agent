import os
from pathlib import Path
from typing import Annotated, TypedDict

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_core.messages import SystemMessage
from langchain_core.tools import tool
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.checkpoint.memory import InMemorySaver

from logger import get_logger

load_dotenv()
logger = get_logger("triage_agent")

if not os.getenv("GOOGLE_API_KEY"):
    raise RuntimeError("Missing GOOGLE_API_KEY in .env or environment variables.")

DOC_PATH = Path(__file__).with_name("support_policy.md")

SYSTEM_PROMPT = """You are a customer support triage agent.

Available tools:
- `lookup_order_status`: Check shipping and payment status for a given order ID.
- `search_policy_docs`: Search internal policy docs for returns, refunds, and shipping delays.
- `handoff_to_human`: Escalate the conversation to a human specialist.

Escalation rules — call `handoff_to_human` immediately and do NOT guess if ANY of these apply:
1. The user explicitly asks for a human, live agent, support rep, or manager.
2. The user reports fraud, an unauthorized charge, a chargeback, legal threats, or severe hostility/threats.
3. The issue requires account/billing changes or exceptions outside your tools and policy docs.

When calling `handoff_to_human`, include a concise `reason` and a clear `summary` of the user's issue and order/policy context so far. After the tool runs, give a calm confirmation that a human specialist is taking over."""


def build_retriever():
    if not DOC_PATH.exists():
        raise FileNotFoundError(f"Missing document: {DOC_PATH}")

    raw_text = DOC_PATH.read_text(encoding="utf-8")
    docs = [Document(page_content=raw_text, metadata={"source": DOC_PATH.name})]

    splitter = RecursiveCharacterTextSplitter(chunk_size=400, chunk_overlap=80)
    chunks = splitter.split_documents(docs)

    embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-2-preview")
    vectorstore = InMemoryVectorStore.from_documents(chunks, embedding=embeddings)
    return vectorstore.as_retriever(search_kwargs={"k": 3})


retriever = build_retriever()


@tool
def lookup_order_status(order_id: str) -> str:
    """Look up the shipping and payment status of a customer order by its order ID (e.g., ORD-101)."""
    fake_orders = {
        "ORD-101": "Shipped via courier. Expected delivery: tomorrow.",
        "ORD-102": "Payment pending verification.",
        "ORD-103": "Delivered on December 8.",
    }
    return fake_orders.get(order_id.upper(), f"No order found with ID '{order_id}'.")


@tool
def search_policy_docs(query: str) -> str:
    """Search internal support policy documents for returns, refunds, and delayed/missing package rules."""
    matches = retriever.invoke(query)
    if not matches:
        return "No relevant policy sections found."
    return "\n\n---\n\n".join(doc.page_content for doc in matches)

def build_graph(checkpointer=None):
    return builder.compile(checkpointer=checkpointer or InMemorySaver())


@tool
def handoff_to_human(reason: str, summary: str) -> str:
    """Escalate the conversation to a human support agent when escalation rules trigger or self-service cannot resolve it."""
    logger.warning("HUMAN HANDOFF | reason=%s | summary=%s", reason, summary)
    return f"Handoff recorded ({reason}). A human agent will take over with this summary."


tools = [lookup_order_status, search_policy_docs, handoff_to_human]


class TriageState(TypedDict):
    messages: Annotated[list, add_messages]
    escalated: bool


llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash")
llm_with_tools = llm.bind_tools(tools)


def chatbot_node(state: TriageState) -> dict:
    last_msg = state["messages"][-1]
    preview = str(getattr(last_msg, "content", ""))[:120].replace("\n", " ")
    logger.info("chatbot_node invoked | msg_count=%d | last_preview=%r", len(state["messages"]), preview)

    prompted_messages = [SystemMessage(content=SYSTEM_PROMPT)] + list(state["messages"])
    reply = llm_with_tools.invoke(prompted_messages)
    return {"messages": [reply]}


def tools_node_with_escalation(state: TriageState) -> dict:
    executor = ToolNode(tools)
    tool_updates = executor.invoke(state)

    last_ai = None
    for msg in reversed(state["messages"]):
        if getattr(msg, "type", None) == "ai" and getattr(msg, "tool_calls", None):
            last_ai = msg
            break

    triggered_handoff = False
    if last_ai:
        for call in last_ai.tool_calls:
            logger.info("Tool called: %s | args=%s", call.get("name"), call.get("args"))
            if call.get("name") == "handoff_to_human":
                triggered_handoff = True

    result = dict(tool_updates)
    if triggered_handoff:
        result["escalated"] = True
        logger.warning("State escalated flag set to True")
    return result


def route_after_chatbot(state: TriageState) -> str:
    if state.get("escalated"):
        return END
    return tools_condition(state)


builder = StateGraph(TriageState)
builder.add_node("chatbot", chatbot_node)
builder.add_node("tools", tools_node_with_escalation)

builder.add_edge(START, "chatbot")
builder.add_conditional_edges("chatbot", route_after_chatbot)
builder.add_edge("tools", "chatbot")

graph = builder.compile()


def run_cli() -> None:
    conversation: list = []
    escalated = False
    logger.info("CLI session started")
    print("Triage Agent (Step 6: Logged) ready. Type 'exit' or 'quit' to stop.\n")

    while True:
        user_input = input("You: ").strip()
        if not user_input:
            continue
        if user_input.lower() in {"exit", "quit"}:
            logger.info("CLI session ended by user")
            break

        if escalated:
            print("Bot: This conversation has already been escalated to a human agent.\n")
            continue

        try:
            logger.info("Turn input: %r", user_input[:120])
            result = graph.invoke({
                "messages": conversation + [("user", user_input)],
                "escalated": escalated,
            })
            conversation = result["messages"]
            escalated = result.get("escalated", False)
            reply_text = conversation[-1].text
            logger.info("Turn reply (escalated=%s): %r", escalated, reply_text[:120])
            print(f"Bot: {reply_text}\n")
        except Exception as exc:
            logger.exception("Unhandled error during CLI turn: %s", exc)
            print("Bot: Something went wrong while processing your message.\n")


if __name__ == "__main__":
    run_cli()