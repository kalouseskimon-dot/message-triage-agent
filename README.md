# Message triage agent

A customer support agent built with LangGraph and Gemini. It answers policy questions, looks up
orders and hands the conversation to a human when it should.

This is a learning project. Orders and policy are made up.

![Chat demo](triage-agent-screenshot.png)

## How it decides

```mermaid
flowchart TD
    M[Customer message] --> O{Open ticket?}
    O -->|yes| A[Add message to ticket]
    O -->|no| R{Asks for a human, reports fraud<br>or threatens legal action?}
    R -->|yes| E[Create handoff ticket]
    R -->|no| L[Gemini]
    L -->|needs order data| T[Order lookup] --> L
    L -->|cannot resolve, keeps failing<br>or loops on tools| E
    L -->|answer| D[Reply]
```

## Problems found and fixed

| Problem in the first version | Fix |
|---|---|
| Users without a thread ID shared one conversation | Signed tokens, with threads tied to the customer |
| Anyone could look up any order | Lookups are limited to the logged-in customer |
| A handoff only wrote a log line | Ticket queue stored in SQLite |
| Escalation relied only on the prompt | Code rules force it for clear cases (English only) |
| History was lost on restart | Conversations are saved in SQLite |
| Logs contained customer messages | Logs hold only IDs and error types |

## Run it

Create and activate a virtual environment, then:

    pip install -r requirements-dev.txt
    cp .env.example .env

In `.env`, set `GOOGLE_API_KEY`, `AUTH_SECRET` (32+ random characters) and `ALLOW_DEMO_ORDERS=1`,
and add `DEMO_PAGE=1`. Then:

    python -m uvicorn api:app

Open http://localhost:8000. Try `ORD-101`, a returns question, or ask for a human.

## Tests

    python -m pytest      # offline, no API key needed
    python run_evals.py   # 12 scenarios against the real model

## Handoff tickets

    python tickets.py list
    python tickets.py show <id>
    python tickets.py close <id>

## Limitations

- No real person is contacted unless `HANDOFF_WEBHOOK_URL` is set and someone watches the queue.
- Staff cannot reply inside the chat.
- Runs as a single server process.
- The demo page signs every visitor in as the same demo customer. Never use it with real data.

## Connecting real systems

Set `ORDERS_API_URL` to an endpoint implementing
`GET /customers/{customer_id}/orders/{order_id}` returning `{"status": "..."}`,
and have your website's server issue tokens with `auth.issue_token` after login.