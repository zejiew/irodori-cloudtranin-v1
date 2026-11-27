"""A local HTTP API for generating speech from scripts and AI clients.

The server runs on a daemon thread of the application and listens on 127.0.0.1 only. Its
threads never touch Qt objects: every read or change of application state runs on the GUI
thread, through `GuiBridge`, and the request thread waits for the answer. Routing and the
handlers are plain functions of parsed JSON that return (status, body), so they work without
sockets.
"""

from __future__ import annotations

import json
import math
import re
import socket
import threading
from concurrent.futures import Future
from concurrent.futures import TimeoutError as FutureTimeout
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from PySide6.QtCore import QObject, Qt, Signal, Slot

from irodori_tts.desktop.messages import BusinessError, error_message, t

from . import APP_VERSION, batch_input, model_files
from .generation_request import (
    NUMBER_DEFAULTS,
    build_request,
    check_ready,
    check_text,
    fast_steps,
    number,
    resolve_base,
    resolve_model,
    task_payload,
    voice_label,
)
from .storage import stamp

DEFAULT_PORT = 7863
HOST = "127.0.0.1"
MAX_BODY = 2 * 1024 * 1024
GUI_TIMEOUT = 10.0
ACTIVE_STATES = {"preparing", "running", "stop_requested", "saving"}
# API field -> the generation setting it changes.
# What the Generate page's controls accept: (integer, lowest, highest).
LIMITS = {
    "seed": (True, -1, 2147483647),
    "steps": (True, 1, 200),
    "num_candidates": (True, 1, 4),
    "seconds": (False, 0, 30),
    "duration_scale": (False, 0.3, 3),
    "cfg_text": (False, 0, 15),
    "cfg_caption": (False, 0, 15),
    "cfg_speaker": (False, 0, 15),
    "speaker_strength": (False, 1, 1.5),
}
FIELDS = {
    "caption": "caption",
    "seed": "seed",
    "steps": "steps",
    "num_steps": "steps",
    "num_candidates": "num_candidates",
    "seconds": "seconds",
    "duration_scale": "duration_scale",
    "cfg_text": "cfg_text",
    "cfg_caption": "cfg_caption",
    "cfg_speaker": "cfg_speaker",
    "speaker_strength": "speaker_strength",
    "trim_tail": "trim_tail",
}
RECORD_ID = r"[A-Za-z0-9_-]+"


class ApiError(Exception):
    """A request the API answers with an error status."""

    def __init__(self, status: int, message, **extra):
        super().__init__(str(message))
        self.status, self.message, self.extra = status, message, extra


@dataclass
class FileBody:
    """A response body read from a file by the request thread."""

    path: Path
    content_type: str = "audio/wav"


class GuiBridge(QObject):
    """Runs callables on the GUI thread for threads that must not touch Qt objects."""

    _call = Signal(object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._call.connect(self._run, Qt.ConnectionType.QueuedConnection)

    @Slot(object)
    def _run(self, job):
        function, future = job
        if not future.set_running_or_notify_cancel():
            return
        try:
            future.set_result(function())
        except BaseException as exc:
            future.set_exception(exc)

    def call(self, function, timeout: float = GUI_TIMEOUT):
        """The result of `function`, run on the GUI thread; an exception it raises is raised
        here. Without an answer in time the request fails with 503."""
        future = Future()
        self._call.emit((function, future))
        try:
            return future.result(timeout)
        except FutureTimeout:
            future.cancel()
            raise ApiError(503, t("api.no_answer")) from None


def task_summary(task: dict) -> dict:
    total = task.get("total") or 0
    step = task.get("step") or 0
    return {
        "id": task["id"],
        "kind": task["kind"],
        "status": str(task["status"].value if hasattr(task["status"], "value") else task["status"]),
        "step": step,
        "total": total,
        "progress": round(min(step / total, 1.0), 3) if total else 0.0,
        "message": str(task.get("message", "")),
    }


def record_summary(record: dict) -> dict:
    summary = {
        "id": record["id"],
        "text": (record.get("request") or {}).get("text", ""),
        "duration": record.get("duration"),
        "seed": record.get("seed"),
        "sample_rate": record.get("sample_rate"),
        "audio_url": f"/v1/audio/{record['id']}",
    }
    if record.get("batch"):
        summary["batch"] = record["batch"]
    return summary


class Service:
    """Operations on application state; always called on the GUI thread. `host` is the main
    window."""

    def __init__(self, host):
        self.host = host

    # Reading

    def status(self):
        host = self.host
        current = host.tasks.current if host.tasks.busy else None
        return {
            "app": "Irodori TTS Desktop",
            "version": APP_VERSION,
            "busy": host.tasks.busy,
            "task": task_summary(current) if current else None,
            "speech_ready": model_files.speech_ready(host.resource_root),
        }

    def voices(self):
        host = self.host
        bases = {base.id: base.name for base in host.bases()}
        voices = [
            {"id": None, "name": voice_label(None), "base": self.default_base(), "ready": True}
        ]
        for key, voice in host.voice_entries().items():
            base_id = voice.get("base_id")
            voices.append(
                {
                    "id": key,
                    "name": voice["name"],
                    "base": bases.get(base_id) if base_id else None,
                    "ready": base_id is not None,
                }
            )
        return {"voices": voices}

    def default_base(self):
        bases = self.host.bases()
        base_id = resolve_base(None, bases, self.host.store.settings.get("generation_base"))
        return next((base.name for base in bases if base.id == base_id), None)

    def task(self, task_id):
        task = next((task for task in self.host.tasks.tasks if task["id"] == task_id), None)
        if task is None:
            raise ApiError(404, t("api.unknown_task"))
        body = task_summary(task)
        result = task.get("result")
        if isinstance(result, dict) and task["status"] == "completed":
            records = result["records"] if "records" in result else [result]
            body["records"] = [record_summary(record) for record in records if "id" in record]
        elif task["kind"] == "batch" and task.get("batch") and task["status"] not in ACTIVE_STATES:
            # A batch that ended early still saved the items before the stop.
            records = [
                record
                for record in self.host.store.history()
                if (record.get("batch") or {}).get("id") == task["batch"]
            ]
            records.sort(key=lambda record: record["batch"].get("index") or 0)
            body["records"] = [record_summary(record) for record in records]
        return body

    def audio_path(self, record_id):
        path = self.host.store.root / "generations" / record_id / "audio.wav"
        return path.resolve()

    def generations_root(self):
        return (self.host.store.root / "generations").resolve()

    # Starting and stopping

    def voice(self, voice_id):
        if voice_id is None:
            return None
        voices = self.host.voice_entries()
        if not isinstance(voice_id, str) or voice_id not in voices:
            raise ApiError(400, t("api.unknown_voice", voice=str(voice_id)))
        return voices[voice_id]

    def settings_for(self, voice_id, body):
        """The voice's saved generation settings with the request's own values over them."""
        page = self.host.generation
        page.save_parameters()
        saved = page.saved_parameters(voice_id)
        saved = saved if isinstance(saved, dict) else {}
        settings = {
            "caption": saved.get("caption", ""),
            "references": page.located_references(saved.get("references", [])),
            "trim_tail": saved.get("trim_tail", True),
            **{name: saved.get(name, default) for name, default in NUMBER_DEFAULTS.items()},
        }
        for field, name in FIELDS.items():
            if field not in body or body[field] is None:
                continue
            value = body[field]
            if name == "caption":
                valid = isinstance(value, str)
            elif name == "trim_tail":
                valid = isinstance(value, bool)
            else:
                # An int too large for a float is finite; math.isfinite would overflow on it.
                valid = number(value, None) is not None and (
                    isinstance(value, int) or math.isfinite(value)
                )
                whole, low, high = LIMITS[name]
                if valid and whole and not isinstance(value, int):
                    valid = False
                if valid and not low <= value <= high:
                    raise ApiError(400, t("api.out_of_range", field=field, low=low, high=high))
            if not valid:
                raise ApiError(400, t("api.invalid_field", field=field))
            settings[name] = value
        return settings

    def start(self, kind, body, *, text="", items=None):
        host = self.host
        if host.tasks.busy:
            current = host.tasks.current
            raise ApiError(409, t("api.busy"), task_id=current["id"] if current else None)
        voice_id = body.get("voice_id")
        voice = self.voice(voice_id)
        from . import cloud_link

        cloud = cloud_link.usable(host.store)
        check_ready(
            model_files.speech_ready(host.resource_root) or cloud, voice, cloud=cloud
        )
        settings = self.settings_for(voice_id, body)
        bases = host.bases()
        base = resolve_base(voice, bases, host.store.settings.get("generation_base"))
        wanted = host.store.settings.get("generation_model")
        model = resolve_model(wanted, bases, base, host.card_memory())
        request = build_request(
            settings,
            text=text,
            voice=voice,
            model=model,
            steps_when_fast=fast_steps(bases, base, settings["steps"]),
        )
        if kind == "batch":
            request["num_candidates"] = 1
        batch_id = stamp() if kind == "batch" else None
        payload = task_payload(
            kind,
            request,
            voice_id=voice_id,
            voice_name=voice_label(voice),
            base=base,
            model=model,
            output=host.store.root / "generations" / (batch_id or stamp()),
            batch=batch_id,
            items=items,
        )
        task = host.tasks.start(payload)
        return {"task_id": task["id"]}

    def generate(self, body):
        text = body.get("text")
        if not isinstance(text, str):
            raise ApiError(400, t("api.invalid_field", field="text"))
        return self.start("generate", body, text=check_text(text))

    def batch(self, body):
        raw = body.get("items")
        if not isinstance(raw, list) or not raw:
            raise ApiError(400, t("api.items_required"))
        items = []
        for index, entry in enumerate(raw, 1):
            fields = entry if isinstance(entry, dict) else {"text": entry}
            texts = [fields.get(key) for key in ("text", "caption", "file_name")]
            if not all(value is None or isinstance(value, str) for value in texts):
                raise ApiError(400, t("api.items_required"))
            items.append(batch_input.item(index, *[value or "" for value in texts]))
        for number_, problem in enumerate(batch_input.validate_items(items), 1):
            if problem:
                raise ApiError(400, t("api.item_problem", index=number_, problem=problem))
        values = [
            {"text": entry["text"], "caption": entry["caption"], "file_name": entry["file_name"]}
            for entry in items
        ]
        return self.start("batch", body, items=values)

    def cancel(self, task_id):
        tasks = self.host.tasks
        current = tasks.current
        if not current or current["id"] != task_id or not tasks.busy:
            if any(task["id"] == task_id for task in tasks.tasks):
                raise ApiError(409, t("api.not_running"))
            raise ApiError(404, t("api.unknown_task"))
        tasks.stop()
        return task_summary(current)


class Handlers:
    """The routes. `run` executes a callable on the GUI thread (a GuiBridge's `call`)."""

    def __init__(self, service: Service, run):
        self.service, self.run = service, run
        self.routes = [
            ("GET", r"/v1/status", self.status),
            ("GET", r"/v1/voices", self.voices),
            ("POST", r"/v1/generate", self.generate),
            ("POST", r"/v1/batch", self.batch),
            ("GET", rf"/v1/tasks/({RECORD_ID})", self.task),
            ("POST", rf"/v1/tasks/({RECORD_ID})/cancel", self.cancel),
            ("GET", rf"/v1/audio/({RECORD_ID})", self.audio),
        ]

    def dispatch(self, method: str, path: str, body: dict | None):
        """(status, body) for a request; body is a JSON-ready value or a FileBody."""
        known = False
        try:
            for route_method, pattern, handler in self.routes:
                match = re.fullmatch(pattern, path)
                if not match:
                    continue
                known = True
                if route_method == method:
                    return handler(*match.groups(), body=body or {})
            if known:
                raise ApiError(405, t("api.method_not_allowed"))
            raise ApiError(404, t("api.not_found"))
        except ApiError as exc:
            return exc.status, {"error": str(exc.message), **exc.extra}
        except BusinessError as exc:
            return 400, {"error": str(error_message(exc))}
        except Exception as exc:
            # Any other failure (a full disk, say) still answers the client.
            return 500, {"error": str(error_message(exc))}

    def status(self, body):
        return 200, self.run(self.service.status)

    def voices(self, body):
        return 200, self.run(self.service.voices)

    def generate(self, body):
        return 200, self.run(lambda: self.service.generate(body))

    def batch(self, body):
        return 200, self.run(lambda: self.service.batch(body))

    def task(self, task_id, body):
        return 200, self.run(lambda: self.service.task(task_id))

    def cancel(self, task_id, body):
        return 200, self.run(lambda: self.service.cancel(task_id))

    def audio(self, record_id, body):
        path, root = self.run(
            lambda: (self.service.audio_path(record_id), self.service.generations_root())
        )
        if not path.is_relative_to(root) or not path.is_file():
            raise ApiError(404, t("api.unknown_audio"))
        return 200, FileBody(path)


def allowed_host(header: str | None, port: int) -> bool:
    """Only requests addressed to this machine's loopback name: a page on another site that
    resolves its own name to 127.0.0.1 is refused."""
    if not header:
        return False
    try:
        parts = urlsplit("//" + header)
        host, given = parts.hostname, parts.port
    except ValueError:
        return False
    return host in {"127.0.0.1", "localhost", "::1"} and given in (None, port)


def make_handler(handlers: Handlers, port: int):
    class RequestHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        # An idle keep-alive connection ends instead of holding its thread.
        timeout = 30

        def log_message(self, format, *args):
            pass

        def reply(self, status: int, body):
            if isinstance(body, FileBody):
                try:
                    payload = body.path.read_bytes()
                except OSError:
                    status, body = 404, {"error": str(t("api.unknown_audio"))}
                else:
                    self.send(status, payload, body.content_type)
                    return
            payload = json.dumps(body, ensure_ascii=False, default=str).encode("utf-8")
            self.send(status, payload, "application/json; charset=utf-8")

        def send(self, status: int, payload: bytes, content_type: str):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(payload)

        def fail(self, status: int, message):
            self.reply(status, {"error": str(message)})

        def handle_request(self):
            if self.server.stopping.is_set():
                self.close_connection = True
                return self.fail(503, t("api.no_answer"))
            if not allowed_host(self.headers.get("Host"), port):
                return self.fail(403, t("api.forbidden"))
            body = None
            if self.command == "POST":
                # A browser page can send a plain-text POST without asking first; JSON it
                # cannot, so requiring JSON keeps other sites from driving the API.
                if not self.headers.get("Content-Type", "").lower().startswith("application/json"):
                    self.close_connection = True
                    return self.fail(400, t("api.invalid_json"))
                try:
                    length = int(self.headers.get("Content-Length") or 0)
                except ValueError:
                    length = -1
                if length < 0 or length > MAX_BODY:
                    self.close_connection = True
                    return self.fail(413, t("api.too_large"))
                raw = self.rfile.read(length) if length else b"{}"
                try:
                    body = json.loads(raw.decode("utf-8"))
                except (UnicodeDecodeError, ValueError):
                    return self.fail(400, t("api.invalid_json"))
                if not isinstance(body, dict):
                    return self.fail(400, t("api.invalid_json"))
            status, payload = handlers.dispatch(self.command, urlsplit(self.path).path, body)
            self.reply(status, payload)

        do_GET = do_POST = do_PUT = do_DELETE = do_PATCH = handle_request

    return RequestHandler


class ApiServer(QObject):
    """The API's server: started and stopped as the settings say. Lives on the GUI thread."""

    def __init__(self, host):
        super().__init__(host)
        self.bridge = GuiBridge(self)
        self.handlers = Handlers(Service(host), self.bridge.call)
        self.server = None
        self.thread = None
        self.port = None

    @property
    def running(self) -> bool:
        return self.server is not None

    def start(self, port: int) -> None:
        """Listen on `port`; raises OSError when it cannot."""
        if self.server is not None and self.port == port:
            return
        self.stop()

        class Server(ThreadingHTTPServer):
            daemon_threads = True
            # Another process may not share the port.
            allow_reuse_address = False

            def __init__(self, *args, **kwargs):
                self.stopping = threading.Event()
                self.connections = set()
                self.lock = threading.Lock()
                super().__init__(*args, **kwargs)

            def process_request(self, request, client_address):
                with self.lock:
                    self.connections.add(request)
                super().process_request(request, client_address)

            def shutdown_request(self, request):
                with self.lock:
                    self.connections.discard(request)
                super().shutdown_request(request)

            def close_connections(self):
                """End every open connection, which keep-alive would otherwise leave
                answering."""
                self.stopping.set()
                with self.lock:
                    open_ones = list(self.connections)
                for request in open_ones:
                    try:
                        request.shutdown(socket.SHUT_RDWR)
                    except OSError:
                        pass

        server = Server((HOST, port), make_handler(self.handlers, port))
        thread = threading.Thread(target=server.serve_forever, name="irodori-api", daemon=True)
        thread.start()
        self.server, self.thread, self.port = server, thread, port

    def stop(self) -> None:
        server, thread = self.server, self.thread
        self.server = self.thread = self.port = None
        if server is not None:
            server.stopping.set()
            server.shutdown()
            server.server_close()
            server.close_connections()
        if thread is not None:
            thread.join(2)
