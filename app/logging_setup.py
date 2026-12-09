"""
logging_setup.py - logging and simple monitoring.

Two kinds of output:
1. Normal log lines to the console and logs/app.log (for debugging).
2. One JSON line per question in logs/requests.jsonl (for monitoring):
   route taken, SQL used, number of sources, latency, refusals, errors.
   A JSON-lines file is easy to load into pandas, Power BI or Azure Monitor later.
"""

import json
import logging
from datetime import datetime, timezone

from app.config import LOG_DIR


def setup_logging() -> logging.Logger:
    """Configure logging once and return the app's logger."""
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("askpl")
    if logger.handlers:          # already configured (e.g. called twice)
        return logger
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    for handler in (logging.StreamHandler(), logging.FileHandler(LOG_DIR / "app.log")):
        handler.setFormatter(fmt)
        logger.addHandler(handler)
    return logger


def log_request(record: dict) -> None:
    """Append one question's summary to logs/requests.jsonl."""
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    record = {"timestamp": datetime.now(timezone.utc).isoformat(), **record}
    with open(LOG_DIR / "requests.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")
