"""A stdio MCP server that generates speech through the desktop app's local HTTP API.

It speaks JSON-RPC 2.0 over stdin/stdout itself (one JSON message per line) and calls the API
with urllib, so it needs nothing beyond the standard library. Start it with
`python -m irodori_tts.mcp_server [--port N]`; the app must be running with its Local API
switched on in Settings.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

DEFAULT_PORT = 7863
PROTOCOL_VERSION = "2024-11-05"
SUPPORTED_VERSIONS = ("2025-06-18", "2025-03-26", PROTOCOL_VERSION)
SERVER_INFO = {"name": "irodori-tts", "version": "0.1.1"}
# How long synthesize waits for its audio, and how often it asks.
WAIT_SECONDS = 900.0
POLL_SECONDS = 0.5
FINISHED = {"completed", "failed", "stopped", "interrupted"}

SETTINGS_SCHEMA = {
    "voice_id": {
        "type": ["string", "null"],
        "description": "A voice id from list_voices; omit or null for the default voice.",
    },
    "caption": {"type": "string", "description": "Style caption; replaces the voice's caption."},
    "seed": {"type": "integer", "description": "Fixed seed; -1 for random."},
    "steps": {"type": "integer", "description": "Sampling steps."},
    "seconds": {"type": "number", "description": "Target length in seconds; 0 for automatic."},
    "duration_scale": {"type": "number"},
    "cfg_text": {"type": "number"},
    "cfg_caption": {"type": "number"},
    "cfg_speaker": {"type": "number"},
    "speaker_strength": {"type": "number"},
    "trim_tail": {"type": "boolean"},
}
# The tool arguments passed on to the API as generation settings.
SETTING_NAMES = tuple(SETTINGS_SCHEMA)

TOOLS = [
    {
        "name": "list_voices",
        "description": "List the voices the Irodori TTS Desktop app can speak with.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "synthesize",
        "description": (
            "Generate Japanese speech for one text and wait for it. Returns the path of the "
            "saved WAV file and its duration. Omitted settings use the voice's saved settings "
            "in the app. Only one task runs at a time."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "The Japanese text to speak."},
                "output_path": {
                    "type": "string",
                    "description": "Where to save the WAV; a temporary file when omitted.",
                },
                **SETTINGS_SCHEMA,
            },
            "required": ["text"],
        },
    },
    {
        "name": "synthesize_batch",
        "description": (
            "Start generating many texts as one task and return its task id at once; follow it "
            "with get_task. Each text becomes one record in the app's history."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "items": {
                    "type": "array",
                    "description": "Texts, or objects with text and optional caption, file_name.",
                    "items": {
                        "anyOf": [
                            {"type": "string"},
                            {
                                "type": "object",
                                "properties": {
                                    "text": {"type": "string"},
                                    "caption": {"type": "string"},
                                    "file_name": {"type": "string"},
                                },
                                "required": ["text"],
                            },
                        ]
                    },
                },
                **SETTINGS_SCHEMA,
            },
            "required": ["items"],
        },
    },
    {
        "name": "get_task",
        "description": "The status, progress and finished records of a task.",
        "inputSchema": {
            "type": "object",
            "properties": {"task_id": {"type": "string"}},
            "required": ["task_id"],
        },
    },
]


class ToolError(Exception):
    """A tool call that failed; its message goes back to the model as the tool's result."""


class HttpClient:
    """Calls the app's API."""

    def __init__(self, port: int):
        self.port = port
        self.base = f"http://127.0.0.1:{port}"

    def open(self, method: str, path: str, body=None):
        data = None if body is None else json.dumps(body).encode("utf-8")
        request = urllib.request.Request(
            self.base + path,
            data=data,
            method=method,
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                return response.status, response.read()
        except urllib.error.HTTPError as exc:
            return exc.code, exc.read()
        except (urllib.error.URLError, OSError) as exc:
            reason = getattr(exc, "reason", exc)
            raise ToolError(
                f"The Irodori TTS Desktop local API is not reachable on port {self.port} "
                f"({reason}). Start the app and switch on Local API in Settings."
            ) from exc

    def json(self, method: str, path: str, body=None):
        status, raw = self.open(method, path, body)
        try:
            answer = json.loads(raw.decode("utf-8"))
        except ValueError:
            answer = {"error": raw.decode("utf-8", "replace")}
        if status >= 400:
            message = answer.get("error", f"HTTP {status}") if isinstance(answer, dict) else answer
            if status == 409 and isinstance(answer, dict) and answer.get("task_id"):
                message = f"{message} (running task: {answer['task_id']})"
            raise ToolError(str(message))
        return answer

    def download(self, path: str) -> bytes:
        status, raw = self.open("GET", path)
        if status != 200:
            raise ToolError(f"Could not fetch the audio (HTTP {status}).")
        return raw


def settings_of(arguments: dict) -> dict:
    return {name: arguments[name] for name in SETTING_NAMES if arguments.get(name) is not None}


class McpServer:
    def __init__(
        self, client, *, sleep=time.sleep, clock=time.monotonic, folder: Path | None = None
    ):
        self.client = client
        self.sleep, self.clock = sleep, clock
        self.folder = folder

    # Tools

    def list_voices(self, arguments):
        return self.client.json("GET", "/v1/voices")

    def synthesize(self, arguments):
        text = arguments.get("text")
        if not isinstance(text, str):
            raise ToolError("text must be a string.")
        started = self.client.json("POST", "/v1/generate", {"text": text, **settings_of(arguments)})
        task = self.wait(started["task_id"])
        if task["status"] != "completed":
            raise ToolError(f"Generation {task['status']}: {task.get('message', '')}")
        record = task["records"][0]
        audio = self.client.download(record["audio_url"])
        path = self.audio_path(arguments.get("output_path"), record["id"])
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(audio)
        return {
            "audio_path": str(path),
            "duration": record.get("duration"),
            "seed": record.get("seed"),
            "task_id": task["id"],
        }

    def synthesize_batch(self, arguments):
        items = arguments.get("items")
        if not isinstance(items, list):
            raise ToolError("items must be a list.")
        return self.client.json("POST", "/v1/batch", {"items": items, **settings_of(arguments)})

    def get_task(self, arguments):
        task_id = arguments.get("task_id")
        if not isinstance(task_id, str) or not task_id:
            raise ToolError("task_id must be a string.")
        return self.client.json("GET", f"/v1/tasks/{task_id}")

    def wait(self, task_id: str) -> dict:
        deadline = self.clock() + WAIT_SECONDS
        while True:
            task = self.client.json("GET", f"/v1/tasks/{task_id}")
            if task["status"] in FINISHED:
                return task
            if self.clock() >= deadline:
                raise ToolError(
                    f"Still running after {WAIT_SECONDS:.0f} s; follow task {task_id} with get_task."
                )
            self.sleep(POLL_SECONDS)

    def audio_path(self, requested, record_id: str) -> Path:
        if requested:
            return Path(requested).expanduser()
        folder = self.folder or Path(tempfile.gettempdir()) / "irodori-tts-mcp"
        return folder / f"{record_id}.wav"

    # JSON-RPC

    def call_tool(self, params: dict) -> dict:
        name = params.get("name")
        handler = {tool["name"]: getattr(self, tool["name"]) for tool in TOOLS}.get(name)
        if handler is None:
            raise RpcError(-32602, f"Unknown tool: {name}")
        arguments = params.get("arguments") or {}
        if not isinstance(arguments, dict):
            raise RpcError(-32602, "arguments must be an object.")
        try:
            result = handler(arguments)
        except ToolError as exc:
            return {"content": [{"type": "text", "text": str(exc)}], "isError": True}
        return {
            "content": [{"type": "text", "text": json.dumps(result, ensure_ascii=False, indent=2)}],
            "isError": False,
        }

    def dispatch(self, method: str, params: dict):
        match method:
            case "initialize":
                version = params.get("protocolVersion")
                return {
                    "protocolVersion": version
                    if version in SUPPORTED_VERSIONS
                    else PROTOCOL_VERSION,
                    "capabilities": {"tools": {}},
                    "serverInfo": SERVER_INFO,
                }
            case "ping":
                return {}
            case "tools/list":
                return {"tools": TOOLS}
            case "tools/call":
                return self.call_tool(params)
        raise RpcError(-32601, f"Method not found: {method}")

    def handle(self, message):
        """The response to one JSON-RPC message, None for a notification."""
        if isinstance(message, dict) and "id" not in message:
            # A notification never gets an answer, however malformed.
            return None
        if not isinstance(message, dict) or message.get("jsonrpc") != "2.0":
            return error_response(None, -32600, "Invalid request.")
        identifier = message.get("id")
        method = message.get("method")
        params = message.get("params") or {}
        if not isinstance(method, str) or not isinstance(params, dict):
            return error_response(identifier, -32600, "Invalid request.")
        try:
            return {"jsonrpc": "2.0", "id": identifier, "result": self.dispatch(method, params)}
        except RpcError as exc:
            return error_response(identifier, exc.code, str(exc))
        except Exception as exc:
            return error_response(identifier, -32603, f"Internal error: {exc}")

    def handle_line(self, line: str):
        try:
            message = json.loads(line)
        except ValueError:
            return error_response(None, -32700, "Parse error.")
        if isinstance(message, list):
            replies = [reply for item in message if (reply := self.handle(item)) is not None]
            return replies or None
        return self.handle(message)

    def serve(self, stdin, stdout):
        for line in stdin:
            if not line.strip():
                continue
            reply = self.handle_line(line)
            if reply is not None:
                stdout.write(json.dumps(reply, ensure_ascii=False) + "\n")
                stdout.flush()


class RpcError(Exception):
    def __init__(self, code: int, message: str):
        super().__init__(message)
        self.code = code


def error_response(identifier, code: int, message: str) -> dict:
    return {"jsonrpc": "2.0", "id": identifier, "error": {"code": code, "message": message}}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Irodori TTS Desktop MCP server (stdio).")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="the app's Local API port")
    arguments = parser.parse_args(argv)
    for stream in (sys.stdin, sys.stdout):
        stream.reconfigure(encoding="utf-8")
    McpServer(HttpClient(arguments.port)).serve(sys.stdin, sys.stdout)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
