"""Durable human-handoff queue.

A thread is escalated exactly while it has an open ticket.

    python tickets.py list
    python tickets.py show <id>
    python tickets.py close <id>     # lets the bot answer that thread again
    python tickets.py notify         # resend failed notifications
"""
import os
import sqlite3
import sys
from contextlib import closing

import httpx

import config
from logger import get_logger

logger = get_logger("triage_tickets")


class TicketStore:
    def __init__(self, path=None):
        self.path = path or config.DATA_DIR / "tickets.db"
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        self._run("""CREATE TABLE IF NOT EXISTS tickets (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            thread_key TEXT NOT NULL, customer_id TEXT NOT NULL,
            reason TEXT NOT NULL, summary TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'open', notified INTEGER NOT NULL DEFAULT 0,
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)""")
        self._run("CREATE UNIQUE INDEX IF NOT EXISTS one_open_ticket "
                  "ON tickets(thread_key) WHERE status = 'open'")

    def _run(self, sql, args=()):
        with closing(sqlite3.connect(self.path, timeout=10)) as db, db:
            db.row_factory = sqlite3.Row
            return db.execute(sql, args).fetchall()

    def open_ticket_id(self, thread_key):
        rows = self._run("SELECT id FROM tickets WHERE thread_key=? AND status='open'", (thread_key,))
        return rows[0]["id"] if rows else None

    def create(self, thread_key, customer_id, reason, summary) -> int:
        self._run("INSERT OR IGNORE INTO tickets (thread_key, customer_id, reason, summary) "
                  "VALUES (?,?,?,?)", (thread_key, customer_id, reason[:200], summary[:4000]))
        ticket_id = self.open_ticket_id(thread_key)
        logger.warning("HANDOFF | ticket=%s", ticket_id)
        self.notify(ticket_id)
        return ticket_id

    def add_message(self, ticket_id, text):
        self._run("UPDATE tickets SET summary = summary || ? WHERE id=?",
                  (f"\nCustomer follow-up: {text}", ticket_id))

    def notify(self, ticket_id):
        """Ping the team (Slack-compatible webhook). The ticket is saved even if this fails."""
        url = os.getenv("HANDOFF_WEBHOOK_URL")
        if not url:
            return
        try:
            # No customer text leaves through the webhook.
            httpx.post(url, json={"text": f"New support handoff: ticket #{ticket_id}"},
                       timeout=5).raise_for_status()
            self._run("UPDATE tickets SET notified=1 WHERE id=?", (ticket_id,))
        except httpx.HTTPError as exc:
            logger.error("Notification failed | ticket=%s | %s", ticket_id, type(exc).__name__)

    def get(self, ticket_id):
        rows = self._run("SELECT * FROM tickets WHERE id=?", (ticket_id,))
        return dict(rows[0]) if rows else None

    def list_open(self):
        return [dict(r) for r in self._run("SELECT * FROM tickets WHERE status='open' ORDER BY id")]

    def close(self, ticket_id):
        self._run("UPDATE tickets SET status='closed' WHERE id=?", (ticket_id,))


def main(argv):
    store = TicketStore()
    match argv:
        case ["list"]:
            for t in store.list_open():
                print(f"#{t['id']}  {t['created_at']} UTC  {t['customer_id']}  {t['reason']}")
        case ["show", ticket_id]:
            print(store.get(ticket_id))
        case ["close", ticket_id]:
            store.close(ticket_id)
        case ["notify"]:
            for t in store.list_open():
                if not t["notified"]:
                    store.notify(t["id"])
        case _:
            print(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])