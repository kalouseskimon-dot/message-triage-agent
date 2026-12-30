"""Short-lived signed tokens. Your website backend issues one after the customer logs in.

    python auth.py demo-customer      # print a token for local testing
"""
import hashlib
import hmac
import re
import sys
import time

import config

CUSTOMER_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def _sign(payload: str) -> str:
    secret = config.require("AUTH_SECRET")
    if len(secret) < 32:
        raise RuntimeError("AUTH_SECRET must be at least 32 characters.")
    return hmac.new(secret.encode(), payload.encode(), hashlib.sha256).hexdigest()


def issue_token(customer_id: str, ttl_seconds: int = 3600) -> str:
    if not CUSTOMER_ID.match(customer_id):
        raise ValueError("Invalid customer id")
    payload = f"{customer_id}.{int(time.time()) + ttl_seconds}"
    return f"{payload}.{_sign(payload)}"


def verify_token(token: str):
    """Return the customer id, or None if the token is invalid or expired."""
    try:
        customer_id, expires, signature = token.split(".")
        valid = hmac.compare_digest(signature.encode(), _sign(f"{customer_id}.{expires}").encode())
        if valid and CUSTOMER_ID.match(customer_id) and int(expires) > time.time():
            return customer_id
    except ValueError:
        pass
    return None


if __name__ == "__main__":
    print(issue_token(sys.argv[1]))