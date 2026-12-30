import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).parent
POLICY_PATH = BASE_DIR / "support_policy.md"

MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
DATA_DIR = Path(os.getenv("DATA_DIR", BASE_DIR / "data"))

MAX_MESSAGE_CHARS = 2000
HISTORY_TURNS = 10  # customer turns sent to the model
RATE_LIMIT_PER_MINUTE = int(os.getenv("RATE_LIMIT_PER_MINUTE", "20"))


def require(name: str) -> str:
    value = os.getenv(name)
    if not value:
        raise RuntimeError(f"Missing required environment variable: {name}")
    return value