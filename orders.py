"""Order lookup. customer_id always comes from the verified login, never from the model."""
import os
import re
from urllib.parse import quote

import httpx

ORDER_ID = re.compile(r"^ORD-\d{1,12}$")

DEMO_ORDERS = {  # order_id: (owner, status)
    "ORD-101": ("demo-customer", "Shipped via courier. Expected delivery: tomorrow."),
    "ORD-102": ("demo-customer", "Payment pending verification."),
    "ORD-103": ("demo-customer", "Delivered on December 8."),
}


def check_backend() -> None:
    if not os.getenv("ORDERS_API_URL") and os.getenv("ALLOW_DEMO_ORDERS") != "1":
        raise RuntimeError("Set ORDERS_API_URL, or ALLOW_DEMO_ORDERS=1 for local testing only.")


def get_order_status(customer_id: str, order_id: str) -> str:
    order_id = order_id.strip().upper()
    not_found = f"No order {order_id[:20]} found on this account."
    if not ORDER_ID.match(order_id):
        return not_found

    base = os.getenv("ORDERS_API_URL")
    if not base:
        check_backend()
        owner, status = DEMO_ORDERS.get(order_id, (None, None))
        return status if owner == customer_id else not_found

    # Expected API: GET /customers/{customer_id}/orders/{order_id} -> {"status": "..."}
    response = httpx.get(
        f"{base.rstrip('/')}/customers/{quote(customer_id, safe='')}/orders/{order_id}",
        headers={"Authorization": f"Bearer {os.getenv('ORDERS_API_TOKEN', '')}"},
        timeout=5,
    )
    if response.status_code == 404:
        return not_found
    response.raise_for_status()
    return str(response.json()["status"])