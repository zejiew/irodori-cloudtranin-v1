"""A protocol self-test: a real server on a real socket, driven by the real client.

Training and generation need a GPU and a downloaded base model, so this exercises the part
that can go wrong silently instead: the wire format (multipart upload, request ids,
events, cancel, artifact download), and the desktop-side worker that consumes it. The job
bodies are replaced by a stub; everything around them is the production code.

    python -m irodori_tts.cloud.selftest
"""

from __future__ import annotations

import json
import shutil
import socket
import tempfile
import threading
import time
import zipfile
from pathlib import Path

from .client import CloudClient, CloudError, probe
from .protocol import PROTOCOL_VERSION, read_json, write_json

FAILURES: list[str] = []


def check(condition, label: str) -> None:
    if condition:
        print(f"  ok   {label}")
    else:
        print(f"  FAIL {label}")
        FAILURES.append(label)


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


class StubService:
    """The real service with the GPU work replaced: it emits progress and writes artifacts."""

    def __new__(cls, root: Path, **kwargs):
        from . import server

        service = server.Service(root, **kwargs)

        def run(job) -> None:
            service.registry.emit(job, "running", step=0, total=4, message="stub start")
            for step in range(1, 5):
                time.sleep(0.02)
                service.registry.emit(job, "progress", step=step, total=4, loss=1.0 / step)
            output = job.folder / "output"
            output.mkdir(parents=True, exist_ok=True)
            if job.kind == "train":
                checkpoint = job.folder / "fake-checkpoint"
                checkpoint.mkdir(exist_ok=True)
                (checkpoint / "adapter_config.json").write_text("{}", encoding="utf-8")
                (checkpoint / "adapter_model.safetensors").write_bytes(b"weights")
                files = {
                    name: (checkpoint / name).stat().st_size
                    for name in ("adapter_config.json", "adapter_model.safetensors")
                }
                write_json(checkpoint / "complete.json", {"step": 4, "files": files})
                with zipfile.ZipFile(output / "adapter.zip", "w") as archive:
                    for name in files:
                        archive.write(checkpoint / name, name)
                write_json(output / "result.json", {"step": 4, "total": 4})
                service.registry.finish(
                    job, "completed", step=4, total=4,
                    artifacts={"adapter_archive": "adapter.zip", "result": "result.json"},
                    record={"step": 4},
                )
            else:
                (output / "audio.wav").write_bytes(b"RIFF-fake-wav")
                write_json(output / "result.json", {"duration": 1.0})
                service.registry.finish(
                    job, "completed", step=4, total=4,
                    artifacts={"audio": "audio.wav", "result": "result.json"},
                    record={"request": {"text": "hello"}, "sample_rate": 48000,
                            "candidates": ["audio.wav"], "duration": 1.0},
                )

        service._run = run
        return service


def start_server(root: Path, token: str) -> tuple[object, str]:
    import uvicorn

    from .server import create_app

    service = StubService(root, token=token)
    app = create_app(service)
    port = free_port()
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline:
        if getattr(server, "started", False):
            break
        time.sleep(0.05)
    return server, f"http://127.0.0.1:{port}"


def test_client(base: str) -> None:
    print("client <-> server")
    health = probe(base)
    check(health.get("ok") and health.get("protocol") == PROTOCOL_VERSION,
          "health reports its protocol")
    client = CloudClient(base, "", poll=0.05)
    request = {
        "request": {"text": "こんにちは", "num_steps": 4},
        "base": {"id": "v4.1-small"},
    }
    job = client.create_job("generate", request)
    check(bool(job.get("id")), "create job")
    # The same request id must not start a second job.
    again = client.create_job("generate", request, request_id=job["request_id"])
    check(again.get("id") == job["id"], "a retried request id returns the same job")
    seen = []
    state = client.wait(job["id"], on_event=seen.append, on_job=lambda _s: None)
    check(state.get("state") == "completed", "job completes")
    check([event.get("step") for event in seen if event.get("type") == "progress"][-1:] == [4],
          "progress events arrive in order")
    audio = Path(tempfile.mkdtemp()) / "audio.wav"
    client.download(job["id"], "audio.wav", audio)
    check(audio.is_file() and audio.read_bytes().startswith(b"RIFF"), "artifact downloads")
    try:
        client.job("0123456789abcdef")
    except CloudError as exc:
        check(exc.status == 404, "an unknown job answers 404")

def test_worker(base: str, root: Path) -> None:
    """The desktop-side worker against the same server: upload, poll, unpack, record."""
    print("desktop worker <-> server")
    from . import worker

    project = root / "project"
    (project / "initialized" / "latents").mkdir(parents=True)
    (project / "initialized" / "manifest.jsonl").write_text(
        json.dumps({"text": "a", "latent_path": "latents/one.pt", "num_frames": 10}) + "\n",
        encoding="utf-8",
    )
    (project / "initialized" / "latents" / "one.pt").write_bytes(b"latent")
    run = project / "runs" / "stub-run"
    write_json(
        run / "run.json",
        {"id": "stub", "name": "stub", "config": {"train": {"max_steps": 4}},
         "step": 0, "status": "preparing"},
    )
    task = root / "task"
    task.mkdir()
    payload = {
        "kind": "train",
        "project": str(project),
        "run": str(run),
        "job_state": str(task / "cloud.json"),
        "cloud": {"base_url": base, "token": "", "poll": 0.05},
        "config": {"train": {"max_steps": 4}},
        "base": {"id": "v4.1-small"},
        "cloud_base": {"id": "v4.1-small", "name": "Irodori-TTS v4.1 Small"},
    }
    write_json(task / "request.json", payload)
    events = []

    class Channel:
        stopped = staticmethod(lambda: False)

        def emit(self, kind, **values):
            events.append({"type": kind, **values})

    result = worker.execute(payload, Channel())
    check(result.get("status") == "completed", "worker reports the run completed")
    record = read_json(run / "run.json")
    check(record.get("checkpoint") and record.get("registered"), "run records its checkpoint")
    checkpoint = project / record["checkpoint"]
    check((checkpoint / "adapter_model.safetensors").is_file(), "adapter unpacked")
    marker = read_json(checkpoint / "complete.json")
    check(marker.get("step") == 4, "checkpoint marker carries the step")
    check(any(event["type"] == "progress" for event in events), "worker mirrored progress")


def test_cancel(root: Path) -> None:
    """A job cancelled before it starts ends as cancelled; the client survives a refusal."""
    print("cancellation and auth")
    from .server import JobError

    service = StubService(root / "cancel-root", token="secret")
    tokenless = CloudClient("http://127.0.0.1:1", "")
    try:
        tokenless.health(timeout=2)
    except Exception:  # noqa: BLE001 - a dead port must not raise at all
        FAILURES.append("health raised instead of reporting")
    report = tokenless.health(timeout=2)
    check(report.get("ok") is False and report.get("reason"), "an unreachable server explains itself")
    request = {"request": {"text": "x"}}
    try:
        service.start_job("generate", request, "not-a-uuid", [])
    except JobError as exc:
        check(exc.status == 400, "a malformed request id is refused")
    job = service.start_job("generate", request, "0f8fad5b-d9cb-469f-a165-70867728950e", [])
    service.cancel(job["id"])
    check(service.job(job["id"]).get("cancel_requested") is True
          or service.job(job["id"]).get("state") == "cancelled", "a cancel is recorded")
    try:
        service.artifact(job["id"], "audio.wav")
    except JobError as exc:
        check(exc.status in (404, 409), "an artifact of an unfinished job is refused")


def test_token(root: Path) -> None:
    """A token-protected server: the right token works, a wrong or absent one is refused.

    /health answers without a token on purpose, so the check has to prove the *credential*
    is verified too — that is what a wrong token in the settings page would otherwise hide."""
    print("token protection")
    server = None
    try:
        server, base = start_server(root / "token-server", token="s3cret")
        good = probe(base, "s3cret")
        check(good.get("ok") is True, "the right token is accepted")
        wrong = probe(base, "nope")
        check(wrong.get("ok") is False and "token" in str(wrong.get("reason", "")).lower(),
              "a wrong token is refused, with a sentence")
        absent = probe(base, "")
        check(absent.get("ok") is False, "a missing token is refused")
        # The address is still good; only the credential is not.
        check(str(absent.get("reason", "")).lower().count("token") == 1,
              "the missing-token reason names the token")
    finally:
        if server is not None:
            server.should_exit = True
            time.sleep(0.3)


def main() -> int:
    staging = Path(tempfile.mkdtemp(prefix="irodori-cloud-selftest-"))
    server = None
    try:
        server, base = start_server(staging / "server", token="")
        print(f"server at {base}")
        test_client(base)
        test_worker(base, staging)
        test_cancel(staging)
        test_token(staging)
    finally:
        if server is not None:
            server.should_exit = True
            time.sleep(0.3)
        shutil.rmtree(staging, ignore_errors=True)
    if FAILURES:
        print(f"\n{len(FAILURES)} check(s) failed:")
        for label in FAILURES:
            print(f"  - {label}")
        return 1
    print("\nall checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
