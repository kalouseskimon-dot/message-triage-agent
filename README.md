# Message triage agent

## Run locally
    pip install -r requirements-dev.txt
    cp .env.example .env        # fill in GOOGLE_API_KEY, AUTH_SECRET; set ALLOW_DEMO_ORDERS=1
    python -m pytest            # offline tests, no API key needed
    python run_evals.py         # live model evals
    uvicorn api:app --workers 1
    curl localhost:8000/chat -H "Authorization: Bearer $(python auth.py demo-customer)" \
      -H 'Content-Type: application/json' -d '{"message":"Where is ORD-101?"}'

Send the returned `thread_id` with each follow-up message.

## Before going live
- Set `ORDERS_API_URL` to an endpoint implementing
  `GET /customers/{customer_id}/orders/{order_id}` -> `{"status": "..."}`.
- Have your website backend issue tokens with `auth.issue_token` after login. Never expose `AUTH_SECRET` to browsers.
- Assign someone to the queue (`python tickets.py list`) and set `HANDOFF_WEBHOOK_URL`.
- Serve over HTTPS, keep `data/` on a persistent, backed-up, access-restricted disk, and delete old data on a schedule.
- Check that your privacy notice covers sending customer messages to Google.