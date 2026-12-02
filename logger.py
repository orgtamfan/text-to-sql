"""
NFR Observability: thread-safe append-only JSONL logging of every stage
(setup, generation, validation, execution, final). One line per event, one
run_id groups all events for a single question -> answer flow.

Never logs API keys, passwords, or raw connection strings.
"""
from __future__ import annotations

import json
import os
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from typing import Any

_FILE_LOCKS: dict[str, threading.Lock] = {}
_META_LOCK = threading.Lock()


def _lock_for_path(path: str) -> threading.Lock:
    abs_path = os.path.abspath(path)
    with _META_LOCK:
        if abs_path not in _FILE_LOCKS:
            _FILE_LOCKS[abs_path] = threading.Lock()
        return _FILE_LOCKS[abs_path]


@dataclass
class LogEvent:
    run_id: str
    event_type: str  # "setup" | "generation" | "validation" | "execution" | "final"
    timestamp: float = field(default_factory=time.time)
    data: dict[str, Any] = field(default_factory=dict)


class RunLogger:
    def __init__(self, log_path: str):
        self.log_path = log_path
        os.makedirs(os.path.dirname(log_path) or ".", exist_ok=True)
        self._lock = _lock_for_path(log_path)

    def new_run_id(self) -> str:
        return str(uuid.uuid4())

    def log(self, run_id: str, event_type: str, **data: Any) -> None:
        event = LogEvent(run_id=run_id, event_type=event_type, data=data)
        line = json.dumps(asdict(event), default=str) + "\n"
        with self._lock:
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(line)

    def read_run(self, run_id: str) -> list[dict]:
        if not os.path.exists(self.log_path):
            return []
        events = []
        with self._lock:
            with open(self.log_path, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    ev = json.loads(line)
                    if ev["run_id"] == run_id:
                        events.append(ev)
        return sorted(events, key=lambda e: e["timestamp"])
