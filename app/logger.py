import json
import os
from datetime import datetime
from typing import Dict

LOG_PATH = "app/logs/events.jsonl"

# Ensure log directory exists
os.makedirs("logs", exist_ok=True)


def save_event(event: Dict):
    """Append a single event to JSONL log."""
    with open(LOG_PATH, "a") as f:
        json.dump(event, f)
        f.write("\n")


def load_events(limit: int = 200):
    """Load last N events from JSONL."""
    if not os.path.exists(LOG_PATH):
        return []

    with open(LOG_PATH, "r") as f:
        lines = f.readlines()

    # Return last N
    return [json.loads(line) for line in lines[-limit:]]
