"""The client half of the cloud backend: jobs in, artifacts out.

Transport is the standard library only (``http.client``), so a worker whose packages
conflict with nothing can import this module, and the window can probe a server address
without importing a web stack.

The wire protocol is deliberately boring:

    GET  /api/v1/health                    version, kinds, device, readiness
    POST /api/v1/jobs                      multipart: kind + request (JSON) + files
    GET  /api/v1/jobs                      recent jobs of this token
    GET  /api/v1/jobs/{id}                 state, counters, message, artifacts
    GET  /api/v1/jobs/{id}/events?since=N  progress and log lines after sequence N
    POST /api/v1/jobs/{id}/cancel          ask for a safe stop
    GET  /api/v1/jobs/{id}/files/{name}    a finished artifact

A POST carries a request id (``X-Irodori-Request``) that the server remembers, so repeating
it after a dropped answer returns the job already started instead of a second one.
"""

from __future__ import annotations

import http.client
import json
import socket
import ssl
import time
import uuid
from collections.abc import Callable, Iterable
from pathlib import Path
from urllib.parse import quote, urlsplit

from .protocol import (
    CLIENT_HEADER,
    DEFAULT_POLL,
    DEFAULT_TIMEOUT,
    DOWNLOAD_TIMEOUT,
    PROTOCOL_VERSION,
    REQUEST_ID_HEADER,
    TOKEN_HEADER,
    CloudError,
    check_base_url,
    new_request_id,
    read_json,
)

CHUNK = 1024 * 256
UPLOAD_ATTEMPTS = 3
# Every job POST carries this part header per file; the server keys uploads by it.
NAME_HEADER = "X-Irodori-Name"
# The longest a single upload request may take before it counts as a stall.
MIN_UPLOAD_SECONDS = 120.0
UPLOAD_BYTES_PER_SECOND = 64 * 1024


def _clean_message(text, limit: int = 600) -> str:
    return " ".join(str(text or "").split())[:limit]


class CloudClient:
    """One cloud server, one token, one set of timeouts."""

    def __init__(
        self,
        base_url: str,
        token: str | None = None,
        *,
        timeout: float = DEFAULT_TIMEOUT,
        poll: float = DEFAULT_POLL,
        log: Callable[[str], None] | None = None,
    ):
        self.base = check_base_url(base_url)
        self.token = (token or "").strip()
        self.timeout = max(1.0, float(timeout))
        self.poll = max(0.25, float(poll))
        parts = urlsplit(self.base)
        if not parts.hostname:
            raise CloudError("the cloud server address names no host")
        self.scheme = (parts.scheme or "http").lower()
        self.host = parts.hostname
        self.port = parts.port or (443 if self.scheme == "https" else 80)
        # A server mounted under a path (behind a reverse proxy) keeps it in every URL.
        self.prefix = parts.path.rstrip("/")
        self.log = log or (lambda _message: None)

    # ----- transport -----

    def _connection(self, timeout: float):
        if self.scheme == "https":
            return http.client.HTTPSConnection(
                self.host, self.port, timeout=timeout, context=ssl.create_default_context()
            )
        return http.client.HTTPConnection(self.host, self.port, timeout=timeout)

    def _headers(self, extra: dict | None = None) -> dict:
        headers = {CLIENT_HEADER: f"irodori-desktop/{PROTOCOL_VERSION}"}
        if self.token:
            headers[TOKEN_HEADER] = self.token
        if extra:
            headers.update(extra)
        return headers

    def _path(self, path: str) -> str:
        return f"{self.prefix}/api/v1/{path.lstrip('/')}"

    def _request(self, method: str, path: str, *, body: bytes | None = None,
                 headers: dict | None = None, timeout: float | None = None):
        """(status, response headers, payload) for one request; transport fails as CloudError."""
        connection = self._connection(timeout or self.timeout)
        try:
            connection.request(method, self._path(path), body=body, headers=self._headers(headers))
            response = connection.getresponse()
            return response.status, dict(response.getheaders()), response.read()
        except (socket.timeout, TimeoutError) as exc:
            raise CloudError("the cloud server did not answer in time", retryable=True) from exc
        except (ConnectionError, OSError) as exc:
            raise CloudError(self._transport_reason(exc), retryable=True) from exc
        finally:
            connection.close()

    @staticmethod
    def _transport_reason(exc: BaseException) -> str:
        text = str(exc).lower()
        if "getaddrinfo" in text or "nodename" in text or "name or service" in text:
            return "the cloud server address cannot be resolved"
        if "refused" in text:
            return "the cloud server refused the connection (is it running?)"
        if "certificate" in text or "ssl" in text:
            return "the cloud server's certificate is not trusted"
        return "the cloud server cannot be reached"

    def _unpack(self, status: int, payload: bytes):
        try:
            data = json.loads(payload.decode("utf-8")) if payload else {}
        except (UnicodeDecodeError, ValueError):
            data = {}
        if 200 <= status < 300:
            return data if isinstance(data, dict) else {}
        detail = data.get("error") if isinstance(data, dict) else None
        message = _clean_message(detail) if detail else f"the cloud server answered {status}"
        if status in (401, 403) and not isinstance(detail, str):
            # The backend answers its own auth failures as JSON. A 401/403 without that
            # shape comes from the workspace's gateway while the space is stopped or the
            # preview is closed, which the user fixes by reopening it -- so it must not be
            # reported as a refused token, and must not end a task that is still running.
            raise CloudError(
                "the cloud workspace is not accepting requests (is it still running?)",
                status=status,
                retryable=True,
            )
        if status == 401:
            message = "the cloud server rejected the token"
        elif status == 403:
            message = "this token may not use the cloud server"
        elif status == 404 and not detail:
            message = "the cloud server has no such job"
        elif status == 429:
            message = detail or "the cloud server is busy; try again shortly"
        raise CloudError(message, status=status, retryable=status >= 500 or status == 429)

    def _json(self, method: str, path: str, *, body=None, timeout=None):
        raw = None
        if body is not None:
            raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
        status, _headers, payload = self._request(
            method,
            path,
            body=raw,
            headers={"Content-Type": "application/json"} if raw is not None else None,
            timeout=timeout,
        )
        return self._unpack(status, payload)

    # ----- reading -----

    def health(self, timeout: float | None = None) -> dict:
        """The server's own report; never raises, so a settings page can show the reason."""
        try:
            status, _headers, payload = self._request(
                "GET", "/health", timeout=timeout or min(self.timeout, 10.0)
            )
            data = self._unpack(status, payload)
        except CloudError as exc:
            return {"ok": False, "reason": exc.message, "url": self.base}
        data.setdefault("ok", True)
        data["url"] = self.base
        return data

    def job(self, job_id: str) -> dict:
        return self._json("GET", f"/jobs/{quote(job_id, safe='')}")

    def jobs(self, limit: int = 50) -> list[dict]:
        data = self._json("GET", f"/jobs?limit={int(limit)}")
        jobs = data.get("jobs")
        return jobs if isinstance(jobs, list) else []

    def events(self, job_id: str, since: int = 0, limit: int = 500) -> list[dict]:
        data = self._json(
            "GET", f"/jobs/{quote(job_id, safe='')}/events?since={int(since)}&limit={int(limit)}"
        )
        events = data.get("events")
        return events if isinstance(events, list) else []

    def cancel(self, job_id: str) -> dict:
        return self._json("POST", f"/jobs/{quote(job_id, safe='')}/cancel", body={})

    def continue_job(self, job_id: str, body: dict) -> dict:
        """Train an existing job on to a bigger step budget (its recovery state stays there)."""
        return self._json(
            "POST", f"/jobs/{quote(job_id, safe='')}/continue", body=body
        )

    # ----- writing -----

    def create_job(
        self,
        kind: str,
        request: dict,
        *,
        files: Iterable[tuple[str, Path, str]] = (),
        upload_progress: Callable[[int, int], None] | None = None,
        cancel: Callable[[], bool] | None = None,
        request_id: str | None = None,
    ) -> dict:
        """Start a job. files are (role, local path, artifact name) triples; the name is what
        the server writes and what its artifacts are keyed by. A transport failure is retried
        with the same request id, so a retry never starts a second job."""
        files = [(role, Path(path), name) for role, path, name in files]
        for _role, path, _name in files:
            if not path.is_file():
                raise CloudError(f"the file to upload is missing: {path.name}")
        request_id = request_id or new_request_id()
        attempt = 0
        while True:
            attempt += 1
            try:
                return self._upload(kind, request, files, request_id, upload_progress, cancel)
            except CloudError as exc:
                if not exc.retryable or attempt >= UPLOAD_ATTEMPTS:
                    raise
                if cancel is not None and cancel():
                    raise
                self.log(f"upload failed ({exc.message}); retry {attempt}/{UPLOAD_ATTEMPTS - 1}")
                time.sleep(min(2.0 * attempt, 8.0))

    @staticmethod
    def _segments(kind: str, request: dict, files, boundary: str):
        """[(bytes, path or None)]: the multipart body as its header parts and file parts."""
        crlf = b"\r\n"
        dashes = b"--" + boundary.encode()

        def text_part(name: str, filename: str, content_type: str, body: bytes):
            return b"".join(
                (
                    dashes,
                    crlf,
                    f'Content-Disposition: form-data; name="{name}"; filename="{filename}"'.encode(),
                    crlf,
                    f"Content-Type: {content_type}".encode(),
                    crlf,
                    crlf,
                    body,
                    crlf,
                )
            )

        segments = [
            (text_part("kind", "", "text/plain", kind.encode()), None),
            (
                text_part(
                    "request",
                    "request.json",
                    "application/json",
                    json.dumps(request, ensure_ascii=False).encode("utf-8"),
                ),
                None,
            ),
        ]
        for _role, path, name in files:
            header = b"".join(
                (
                    dashes,
                    crlf,
                    f'Content-Disposition: form-data; name="files"; filename="{name}"'.encode(),
                    crlf,
                    b"Content-Type: application/octet-stream",
                    crlf,
                    f"{NAME_HEADER}: {name}".encode(),
                    crlf,
                    crlf,
                )
            )
            segments.append((header, path))
            segments.append((crlf, None))
        segments.append((dashes + b"--" + crlf, None))
        return segments

    def _upload(self, kind, request, files, request_id, progress, cancel) -> dict:
        boundary = f"----irodori{uuid.uuid4().hex}"
        segments = self._segments(kind, request, files, boundary)
        total = sum(len(block) if path is None else len(block) + path.stat().st_size
                    for block, path in segments)
        timeout = max(
            self.timeout,
            MIN_UPLOAD_SECONDS + total / UPLOAD_BYTES_PER_SECOND,
        )
        connection = self._connection(timeout)
        sent = 0
        try:
            connection.putrequest("POST", self._path("/jobs"))
            for key, value in self._headers(
                {
                    "Content-Type": f"multipart/form-data; boundary={boundary}",
                    "Content-Length": str(total),
                    REQUEST_ID_HEADER: request_id,
                }
            ).items():
                connection.putheader(key, value)
            connection.endheaders()
            for block, path in segments:
                if cancel is not None and cancel():
                    raise CloudError("the upload was stopped")
                connection.send(block)
                sent += len(block)
                if path is not None:
                    with path.open("rb") as stream:
                        while chunk := stream.read(CHUNK):
                            if cancel is not None and cancel():
                                raise CloudError("the upload was stopped")
                            connection.send(chunk)
                            sent += len(chunk)
                            if progress is not None:
                                progress(min(sent, total), total)
                elif progress is not None:
                    progress(min(sent, total), total)
            response = connection.getresponse()
            return self._unpack(response.status, response.read())
        except (socket.timeout, TimeoutError) as exc:
            raise CloudError("the upload timed out", retryable=True) from exc
        except (ConnectionError, OSError) as exc:
            raise CloudError(self._transport_reason(exc), retryable=True) from exc
        finally:
            connection.close()

    def download(
        self,
        job_id: str,
        artifact: str,
        destination: Path,
        *,
        progress: Callable[[int, int], None] | None = None,
        cancel: Callable[[], bool] | None = None,
    ) -> Path:
        """Write one artifact of a finished job to destination; a stop leaves nothing behind."""
        destination = Path(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_name(f".{destination.name}.partial")
        connection = self._connection(DOWNLOAD_TIMEOUT)
        try:
            connection.request(
                "GET",
                self._path(f"/jobs/{quote(job_id, safe='')}/files/{quote(artifact, safe='')}"),
                headers=self._headers(),
            )
            response = connection.getresponse()
            if response.status != 200:
                self._unpack(response.status, response.read())
            expected = int(response.getheader("Content-Length") or 0)
            done = 0
            with temporary.open("wb") as stream:
                while block := response.read(CHUNK):
                    if cancel is not None and cancel():
                        raise CloudError("the download was stopped")
                    stream.write(block)
                    done += len(block)
                    if progress is not None:
                        progress(done, expected or done)
            if expected and done != expected:
                raise CloudError("the download ended early; try again", retryable=True)
            temporary.replace(destination)
            return destination
        except (socket.timeout, TimeoutError) as exc:
            raise CloudError("the download timed out", retryable=True) from exc
        except (ConnectionError, OSError) as exc:
            raise CloudError(self._transport_reason(exc), retryable=True) from exc
        finally:
            connection.close()
            temporary.unlink(missing_ok=True)

    def wait(
        self,
        job_id: str,
        *,
        on_job: Callable[[dict], None] | None = None,
        on_event: Callable[[dict], None] | None = None,
        cancel: Callable[[], bool] | None = None,
        stalled_after: int = 0,
    ) -> dict:
        """Poll until the job ends; returns its last state. With stalled_after > 0, that many
        consecutive failed polls end the wait with CloudError instead of hanging for hours."""
        sequence = 0
        stalls = 0
        stop_sent = False
        while True:
            if cancel is not None and cancel() and not stop_sent:
                stop_sent = True
                try:
                    self.cancel(job_id)
                except CloudError:
                    # The job's own state reports a stop that could not be delivered.
                    pass
            try:
                for event in self.events(job_id, sequence):
                    sequence = max(sequence, int(event.get("sequence") or 0))
                    if on_event is not None:
                        on_event(event)
                state = self.job(job_id)
                stalls = 0
            except CloudError as exc:
                if not exc.retryable:
                    raise
                stalls += 1
                if stalled_after and stalls >= stalled_after:
                    raise CloudError(
                        f"the cloud server stopped answering ({exc.message})", retryable=False
                    ) from exc
                time.sleep(self.poll)
                continue
            if on_job is not None:
                on_job(state)
            if state.get("state") in ("completed", "failed", "cancelled"):
                return state
            if stop_sent and cancel is not None and state.get("state") not in ("completed",):
                # A cancelled job still ends with a state of its own; keep polling for it.
                pass
            time.sleep(self.poll)


def client_for(settings: dict, *, log: Callable[[str], None] | None = None) -> CloudClient:
    """The client the settings describe; CloudError when they do not."""
    cloud = settings.get("cloud") if isinstance(settings, dict) else None
    cloud = cloud if isinstance(cloud, dict) else {}
    protocol = cloud.get("protocol")
    if protocol is not None and int(protocol) != PROTOCOL_VERSION:
        raise CloudError(
            f"this application speaks cloud protocol {PROTOCOL_VERSION}, "
            f"the setting says {protocol}"
        )
    return CloudClient(
        cloud.get("base_url") or "",
        cloud.get("token") or "",
        poll=cloud.get("poll") or DEFAULT_POLL,
        log=log,
    )


def probe(base_url: str, token: str | None = None) -> dict:
    """A short reachability, credential and compatibility check for the settings page.

    ``/health`` answers without a token (that is what makes it useful when the token is the
    thing that is wrong), so a token is checked against an authenticated route: otherwise a
    wrong token would be reported as a working connection."""
    try:
        client = CloudClient(base_url, token)
    except CloudError as exc:
        return {"ok": False, "reason": exc.message}
    report = client.health()
    if not report.get("ok"):
        return report
    if report.get("protocol") != PROTOCOL_VERSION:
        report["ok"] = False
        report["reason"] = (
            f"the cloud server speaks protocol {report.get('protocol')}, "
            f"this application {PROTOCOL_VERSION}"
        )
        return report
    # The server answers /health without a token on purpose (it is what tells you the address
    # is right even when the token is not), so credentials are checked on an authenticated
    # route: a wrong or missing token must not be reported as a working connection.
    if client.token or report.get("token_required"):
        try:
            client.jobs(limit=1)
        except CloudError as exc:
            report["ok"] = False
            report["reason"] = (
                exc.message
                if client.token
                else "the cloud server needs a token; enter the one it was started with"
            )
    return report


def ensure_within(root: Path, path: Path) -> Path:
    """path, checked to sit inside root: a downloaded artifact must not escape its folder."""
    root, path = Path(root).resolve(), Path(path).resolve()
    if not path.is_relative_to(root):
        raise CloudError("the server named a file outside the job folder")
    return path


def load_state(path: Path) -> dict:
    """A job marker file, {} when there is none or it is unreadable."""
    state = read_json(path, {})
    return state if isinstance(state, dict) else {}


__all__ = [
    "CloudClient",
    "CloudError",
    "NAME_HEADER",
    "PROTOCOL_VERSION",
    "client_for",
    "ensure_within",
    "load_state",
    "probe",
]
