"""Журнал запросов в JSONL (раздел 7 ТЗ)."""
from __future__ import annotations

import datetime as dt
import json
import threading
from pathlib import Path

_lock = threading.Lock()


def write(path: Path, record: dict) -> None:
    record = {"ts": dt.datetime.now().isoformat(timespec="seconds"), **record}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, ensure_ascii=False, default=str)
    with _lock, open(path, "a", encoding="utf-8") as f:
        f.write(line + "\n")
