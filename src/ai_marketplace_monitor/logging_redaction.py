"""Redact credentials before log records reach any handler."""
from __future__ import annotations

import json
import logging
import os
import re
import threading
import traceback
from typing import Any
from urllib.parse import quote

_LOCK = threading.RLock()
_SECRETS: set[str] = set()
_SECRET_NAME = re.compile(r"(?:password|passwd|(?:api|user|access|private)[_-]?key|token|secret|credential)", re.I)
_PAIR = re.compile(r'''(?i)(["']?(?:password|passwd|(?:api|user|access|private)[_-]?key|token|secret|credential)["']?\s*[:=]\s*)("(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|[^\s,;)\]}]+)''')
_BEARER = re.compile(r"(?i)(\bBearer\s+)[A-Za-z0-9._~+/=-]+")
_KEY = re.compile(r"\b(?:sk-(?:proj-)?|svcpass_)[A-Za-z0-9_-]{8,}")


def register_secret(value: Any) -> None:
    if not isinstance(value, str) or len(value) < 4 or value.startswith("${"):
        return
    variants = {value, repr(value)[1:-1], json.dumps(value, ensure_ascii=True)[1:-1], quote(value, safe="")}
    with _LOCK:
        _SECRETS.update(v for v in variants if len(v) >= 4)


def register_config_secrets(value: Any) -> None:
    """Collect named credential values without logging or serializing the config."""
    seen: set[int] = set()
    def visit(obj: Any, name: str = "") -> None:
        if isinstance(obj, str):
            if _SECRET_NAME.search(name):
                register_secret(obj)
            return
        if obj is None or isinstance(obj, (int, float, bool, bytes)):
            return
        oid = id(obj)
        if oid in seen:
            return
        seen.add(oid)
        if isinstance(obj, dict):
            for key, child in obj.items():
                visit(child, str(key))
        elif isinstance(obj, (list, tuple, set)):
            for child in obj:
                visit(child, name)
        elif type(obj).__module__.startswith("ai_marketplace_monitor") and hasattr(obj, "__dict__"):
            for key, child in vars(obj).items():
                visit(child, key)
    visit(value)


def redact_log_text(value: str) -> str:
    for name, secret in os.environ.items():
        if _SECRET_NAME.search(name):
            register_secret(secret)
    with _LOCK:
        secrets = sorted(_SECRETS, key=len, reverse=True)
    for secret in secrets:
        value = value.replace(secret, "<REDACTED>")
    value = _BEARER.sub(r"\1<REDACTED>", value)
    value = _KEY.sub("<REDACTED>", value)
    return _PAIR.sub(r"\1<REDACTED>", value)


def redact_structured(value: Any) -> Any:
    if isinstance(value, str):
        return redact_log_text(value)
    if isinstance(value, dict):
        return {key: "<REDACTED>" if _SECRET_NAME.search(str(key)) else redact_structured(child) for key, child in value.items()}
    if isinstance(value, (tuple, list)):
        return [redact_structured(child) for child in value]
    return value


class SecretRedactionFilter(logging.Filter):
    """Render first, then redact including exception and stack text for all handlers."""
    def filter(self, record: logging.LogRecord) -> bool:
        try:
            message = record.getMessage()
        except Exception:
            message = "[Unformattable log message suppressed]"
        if record.exc_info:
            message += "\n" + "".join(traceback.format_exception(*record.exc_info))
            record.exc_info = None
        if record.exc_text:
            message += "\n" + record.exc_text
            record.exc_text = None
        if record.stack_info:
            message += "\n" + record.stack_info
            record.stack_info = None
        record.msg = redact_log_text(message)
        record.args = ()
        if hasattr(record, "aimm"):
            record.aimm = redact_structured(record.aimm)
        return True
