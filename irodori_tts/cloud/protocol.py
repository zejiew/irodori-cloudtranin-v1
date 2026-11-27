"""What the desktop, its worker and the cloud server agree on: wire format and failures.

Deliberately dependency-light (standard library only) so the window can import it to
validate settings without pulling in torch, PySide or a web framework.
"""

from __future__ import annotations

import json
import re
import uuid
from pathlib import Path
from typing import Any

# Bumped when a change makes an older peer misinterpret a request or a result.
PROTOCOL_VERSION = 1

# Header names. A bearer token keeps the API private; the request id makes a retried POST
# idempotent, so a dropped answer never starts a second run.
TOKEN_HEADER = "X-Irodori-Token"
REQUEST_ID_HEADER = "X-Irodori-Request"
CLIENT_HEADER = "X-Irodori-Client"

# Jobs a server can run.
KINDS = ("train", "generate", "batch", "preview")

# A terminal job state; nothing further happens to it.
FINAL_STATES = ("completed", "failed", "cancelled")

# A request id is a canonical UUID: it is the idempotency key of one job submission.
_UUID = re.compile(r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$")

DEFAULT_TIMEOUT = 30.0
DEFAULT_POLL = 2.0
# A finished run's weights (a LoRA adapter, a few tens of MB) download in one request.
DOWNLOAD_TIMEOUT = 600.0


class CloudError(Exception):
    """A cloud request that failed, with what to say about it."""

    def __init__(self, message, *, status: int | None = None, retryable: bool = False):
        super().__init__(str(message))
        self.message = message
        self.status = status
        # A network hiccup or a 5xx: the same request can be repeated as it is.
        self.retryable = retryable


def new_request_id() -> str:
    """A canonical UUID string: it is the idempotency key of one job submission."""
    return str(uuid.uuid4())


def valid_request_id(value) -> bool:
    return isinstance(value, str) and bool(_UUID.match(value))


def check_base_url(value) -> str:
    """The normalised server address, or CloudError naming what is wrong with it."""
    if not isinstance(value, str) or not value.strip():
        raise CloudError("the cloud server address is empty")
    value = value.strip().rstrip("/")
    if not re.match(r"^https?://", value, re.I):
        raise CloudError("the cloud server address must start with http:// or https://")
    if value.endswith("/api/v1"):
        value = value[: -len("/api/v1")]
    return value


def read_json(path: Path, default=None):
    if not Path(path).exists():
        return default
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def write_json(path: Path, value: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.partial")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)
