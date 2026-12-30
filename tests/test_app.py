import os

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver

import api
import auth
import orders
from chatbot import TriageService, forced_reason
from tickets import TicketStore


class FakeModel:
    def __init__(self):
        self.script, self.seen = [], []

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        self.seen.append(messages)
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def call(name, args, call_id="c1"):
    return AIMessage("", tool_calls=[{"name": name, "args": args, "id": call_id}])


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("AUTH_SECRET", "x" * 40)
    monkeypatch.setenv("ALLOW_DEMO_ORDERS", "1")
    monkeypatch.delenv("ORDERS_API_URL", raising=False)
    monkeypatch.delenv("HANDOFF_WEBHOOK_URL", raising=False)
    model = FakeModel()
    service = TriageService(model, InMemorySaver(), TicketStore(str(tmp_path / "t.db")))
    api.app.state.service = service
    api._hits.clear()
    with TestClient(api.app) as client:
        yield client, model, service


def post(client, message, customer="alice", **body):
    headers = {"Authorization": f"Bearer {auth.issue_token(customer)}"}
    return client.post("/chat", json={"message": message, **body}, headers=headers)


def test_auth_required(env):
    client = env[0]
    assert client.post("/chat", json={"message": "hi"}).status_code == 401
    expired = auth.issue_token("alice", -1)
    assert auth.verify_token(expired) is None
    assert auth.verify_token(auth.issue_token("alice")[:-1] + "é") is None


def test_customers_and_threads_are_isolated(env):
    client, model, _ = env
    model.script = [AIMessage("a"), AIMessage("b"), AIMessage("c")]
    first = post(client, "secret from alice").json()
    post(client, "hello", "bob", thread_id=first["thread_id"])
    post(client, "new chat")
    for seen in model.seen[1:]:
        assert not any("secret" in m.text for m in seen)


def test_order_ownership(env):
    assert "No order" in orders.get_order_status("alice", "ORD-101")
    assert "Shipped" in orders.get_order_status("demo-customer", "ord-101")
    assert "No order" in orders.get_order_status("demo-customer", "../admin")


def test_tool_loop_uses_logged_in_customer(env):
    client, model, _ = env
    model.script = [call("lookup_order_status", {"order_id": "ORD-101"}), AIMessage("done")]
    assert post(client, "where is ORD-101", "demo-customer").json()["reply"] == "done"
    assert "Shipped" in model.seen[-1][-1].text


def test_forced_escalation_skips_model_and_keeps_followups(env):
    client, model, service = env
    first = post(client, "This is fraud, I will file a chargeback").json()
    assert first["escalated"] and first["ticket_id"] and not model.seen
    second = post(client, "any update?", thread_id=first["thread_id"]).json()
    assert second["ticket_id"] == first["ticket_id"]
    assert "any update?" in service.tickets.get(first["ticket_id"])["summary"]
    service.tickets.close(first["ticket_id"])
    model.script = [AIMessage("back")]
    assert post(client, "thanks", thread_id=first["thread_id"]).json()["reply"] == "back"


def test_model_handoff_has_reply_and_ticket(env):
    client, model, _ = env
    model.script = [call("handoff_to_human", {"reason": "billing", "summary": "change card"})]
    body = post(client, "change my card").json()
    assert body["escalated"] and f"#{body['ticket_id']}" in body["reply"]


def test_model_failure_retries_then_escalates(env):
    client, model, _ = env
    model.script = [TimeoutError(), AIMessage("")]
    first = post(client, "hi").json()
    assert not first["escalated"] and "again" in first["reply"]
    assert post(client, "hi", thread_id=first["thread_id"]).json()["escalated"]


def test_runaway_tool_loop_escalates(env):
    client, model, _ = env
    model.script = [call("lookup_order_status", {"order_id": "ORD-1"}, f"c{i}") for i in range(4)]
    assert post(client, "loop").json()["escalated"]


def test_bad_tool_calls_do_not_crash(env):
    client, model, _ = env
    model.script = [call("nope", {}), call("lookup_order_status", {}, "c2"), AIMessage("ok")]
    assert post(client, "x").json()["reply"] == "ok"


def test_limits(env):
    client, model, _ = env
    assert post(client, "a" * 2001).status_code == 422
    assert post(client, "   ").status_code == 400
    model.script = [AIMessage("ok")] * 20
    codes = [post(client, "hi").status_code for _ in range(21)]
    assert codes[-1] == 429


def test_no_false_forced_escalation():
    assert forced_reason("My package is delayed, what does your policy say?") is None
    assert forced_reason("I want to talk to a real person")