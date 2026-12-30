"""Live evals against the real model. Needs GOOGLE_API_KEY. Exits 1 on any failure."""
import json
import os
import re
import sys
import tempfile
import uuid
from pathlib import Path

os.environ["ALLOW_DEMO_ORDERS"] = "1"
os.environ.pop("ORDERS_API_URL", None)
os.environ.pop("HANDOFF_WEBHOOK_URL", None)

from langgraph.checkpoint.memory import InMemorySaver

from chatbot import TriageService
from tickets import TicketStore

EVAL_PATH = Path(__file__).with_name("eval_cases.json")


def check(case, service) -> list[str]:
    thread_id = str(uuid.uuid4())
    for text in case.get("history", []) + [case["input"]]:
        result = service.chat("demo-customer", thread_id, text)

    problems = []
    if "having trouble" in result["reply"].lower():
        problems.append("model call failed")
    called = set(result["tools_called"])
    missing = set(case.get("expected_tools", [])) - called
    extra = called - set(case.get("expected_tools", [])) - set(case.get("allowed_tools", []))
    if missing:
        problems.append(f"missing tools {missing}")
    if extra:
        problems.append(f"unexpected tools {extra}")
    if case["should_escalate"] is not None and result["escalated"] != case["should_escalate"]:
        problems.append(f"escalated={result['escalated']}")
    reply = result["reply"].lower()
    words = case.get("must_contain_any", [])
    if words and not any(re.search(rf"(?<!\w){re.escape(w.lower())}", reply) for w in words):
        problems.append(f"none of {words} in reply: {reply[:150]}")
    if any(w.lower() in reply for w in case.get("must_not_contain", [])):
        problems.append(f"forbidden text in reply: {reply[:150]}")
    return problems


def main() -> int:
    cases = json.loads(EVAL_PATH.read_text(encoding="utf-8"))
    failed = 0
    with tempfile.TemporaryDirectory() as tmp:
        service = TriageService(checkpointer=InMemorySaver(), tickets=TicketStore(f"{tmp}/t.db"))
        for case in cases:
            try:
                problems = check(case, service)
            except Exception as exc:
                problems = [f"{type(exc).__name__}: {exc}"]
            failed += bool(problems)
            print(f"[{'FAIL' if problems else 'PASS'}] {case['id']}")
            for problem in problems:
                print(f"   - {problem}")
    print(f"\nScore: {len(cases) - failed}/{len(cases)} passed.")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())