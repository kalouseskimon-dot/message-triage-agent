import json
from pathlib import Path

from chatbot import graph

EVAL_PATH = Path(__file__).with_name("eval_cases.json")


def extract_called_tools(messages: list) -> list[str]:
    called: list[str] = []
    for msg in messages:
        tool_calls = getattr(msg, "tool_calls", None) or []
        for call in tool_calls:
            name = call.get("name")
            if name:
                called.append(name)
    return called


def run_evaluation() -> None:
    cases = json.loads(EVAL_PATH.read_text(encoding="utf-8"))
    passed_count = 0

    print(f"Running {len(cases)} evaluation cases...\n")

    for case in cases:
        result = graph.invoke({
            "messages": [("user", case["input"])],
            "escalated": False,
        })

        messages = result["messages"]
        actual_tools = extract_called_tools(messages)
        actual_escalated = bool(result.get("escalated", False))
        final_text = (getattr(messages[-1], "text", "") or "").lower()

        missing_tools = [t for t in case["expected_tools"] if t not in actual_tools]
        escalation_ok = actual_escalated == case["should_escalate"]

        expected_words = [w.lower() for w in case.get("must_contain_any", [])]
        keyword_ok = True if not expected_words else any(w in final_text for w in expected_words)

        case_passed = (not missing_tools) and escalation_ok and keyword_ok
        if case_passed:
            passed_count += 1

        status = "PASS" if case_passed else "FAIL"
        print(f"[{status}] {case['id']} ({case['category']})")
        if not case_passed:
            if missing_tools:
                print(f"   - Missing expected tools: {missing_tools} (called: {actual_tools})")
            if not escalation_ok:
                print(f"   - Escalation mismatch: got {actual_escalated}, expected {case['should_escalate']}")
            if not keyword_ok:
                print(f"   - Missing any keyword from {case['must_contain_any']} in reply: {final_text[:180]}")

    print(f"\nScore: {passed_count}/{len(cases)} passed.")


if __name__ == "__main__":
    run_evaluation()