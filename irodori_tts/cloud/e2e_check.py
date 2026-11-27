"""End-to-end check of the desktop's cloud wiring, with the GPU work stubbed out.

Exercises what the unit-level pieces cannot: settings -> payload decoration -> a cloud run
record -> the compute worker -> a real server -> the run record and its checkpoint. The
server is the real service with only the GPU work replaced (``selftest.StubService``).

    python -m irodori_tts.cloud.e2e_check
"""

from __future__ import annotations

import json
import shutil
import socket
import tempfile
import threading
import time
from pathlib import Path

FAILURES: list[str] = []

SMALL = {
    "id": "v4.1-small",
    "name": "Irodori-TTS v4.1 Small",
    "repo": "Aratako/Irodori-TTS-v4.1-Small",
    "revision": None,
    "architecture": {
        "model_dim": 1280,
        "num_layers": 12,
        "num_heads": 20,
        "text_tokenizer_repo": "sbintuitions/modernbert-ja-310m",
        "text_dim": 512,
        "speaker_dim": 768,
        "speaker_layers": 8,
        "duration_hidden_dim": 1024,
        "duration_layers": 3,
    },
}
VALUES = {
    "max_steps": 4,
    "batch_size": 1,
    "gradient_accumulation_steps": 1,
    "gradient_checkpointing": True,
    "lora_r": 16,
    "lora_alpha": 32,
    "save_every": 2,
}


def check(condition, label: str) -> None:
    print(f"  {'ok  ' if condition else 'FAIL'} {label}")
    if not condition:
        FAILURES.append(label)


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def start_server(root: Path) -> tuple[object, str]:
    import uvicorn

    from irodori_tts.cloud.selftest import StubService
    from irodori_tts.cloud.server import create_app

    app = create_app(StubService(root, token=""))
    port = free_port()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    threading.Thread(target=server.run, daemon=True).start()
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline and not getattr(server, "started", False):
        time.sleep(0.05)
    return server, f"http://127.0.0.1:{port}"


def make_project(root: Path) -> Path:
    """A project with one included recording and a real, current initialization."""
    from irodori_tts.desktop import INITIALIZATION_RULES_VERSION
    from irodori_tts.desktop.materials import materials_fingerprint
    from irodori_tts.desktop.resources import CODEC_REVISION
    from irodori_tts.desktop.storage import (
        create_project,
        digest,
        load_project,
        save_project,
        write_json,
    )

    project_root = create_project(root / "projects", "cloud voice")
    audio = project_root / "source" / "one.wav"
    audio.write_bytes(b"RIFF....WAVEfmt ")
    project = load_project(project_root)
    project["materials"] = [
        {
            "id": "one",
            "file_name": "one.wav",
            "path": "source/one.wav",
            "source": str(audio),
            "text": "こんにちは",
            "caption": "",
            "included": True,
            "duration": 2.0,
            "error": "",
            "sha256": digest(audio),
        }
    ]
    save_project(project_root, project)
    project = load_project(project_root)

    initialized = project_root / "initialized"
    (initialized / "latents").mkdir(parents=True)
    manifest = initialized / "manifest.jsonl"
    manifest.write_text(
        json.dumps(
            {
                "text": "こんにちは",
                "caption": "",
                "speaker_id": project["id"],
                "latent_path": "latents/one.pt",
                "num_frames": 40,
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    (initialized / "latents" / "one.pt").write_bytes(b"latent")
    checksums = {
        path.relative_to(initialized).as_posix(): digest(path)
        for path in initialized.rglob("*")
        if path.is_file()
    }
    record = {
        "id": "init",
        "revision": project["revision"],
        "fingerprint": materials_fingerprint(project),
        "status": "completed",
        "codec_revision": CODEC_REVISION,
        "rules_version": INITIALIZATION_RULES_VERSION,
        "count": 1,
        "duration": 2.0,
        "checksums": checksums,
    }
    write_json(initialized / "initialization.json", record)
    project["initialization"] = record
    save_project(project_root, project)
    return project_root


def main() -> int:
    from irodori_tts.desktop import cloud_link
    from irodori_tts.desktop.storage import AppStore, read_json

    staging = Path(tempfile.mkdtemp(prefix="irodori-cloud-e2e-"))
    server = None
    try:
        server, base = start_server(staging / "server")
        print(f"server at {base}")
        store = AppStore(staging / "data")
        project = make_project(staging / "data")
        store.register(project)

        print("settings")
        check(not cloud_link.usable(store), "the cloud backend is off by default")
        cloud_link.save(store, enabled=True, base_url=base, token="", poll=0.5)
        check(cloud_link.usable(store), "it becomes usable once switched on")

        print("payload")
        payload = {"kind": "train", "project": str(project),
                   "run": str(project / "runs" / "stub"), "base": "v4.1-small"}
        decorated = cloud_link.decorate(store, payload)
        check(bool(decorated.get("cloud")), "a training payload carries the server")
        check((decorated.get("cloud_base") or {}).get("id") == "v4.1-small",
              "the payload names the base's identity, not a path")
        check(bool(decorated.get("job_state")), "the payload names its job marker file")
        check("cloud" not in cloud_link.decorate(store, {**payload, "resume": True}),
              "a resume stays local: its recovery state is on this computer")
        check("cloud" not in cloud_link.decorate(store, {**payload, "kind": "recommend"}),
              "a plan that only reads metadata stays local")

        print("run record")
        from irodori_tts.desktop.training import create_cloud_run

        run = create_cloud_run(project, "cloud voice", VALUES, SMALL)
        run_json = read_json(run / "run.json")
        check(run_json["base"]["id"] == "v4.1-small", "the run records its base")
        check(run_json["config"]["train"]["max_steps"] == 4, "the run keeps the chosen steps")
        check(read_json(project / "initialized" / "initialization.json")["status"] == "completed",
              "the run is bound to a completed initialization")

        print("task")
        task_payload = cloud_link.decorate(
            store, {"kind": "train", "project": str(project), "run": str(run)}
        )
        from irodori_tts.cloud import worker

        events = []

        class Channel:
            stopped = staticmethod(lambda: False)

            def emit(self, kind, **values):
                events.append({"type": kind, **values})

        result = worker.execute(task_payload, Channel())
        check(result.get("status") == "completed", "the task completes")
        final = read_json(run / "run.json")
        check(final["status"] == "completed", "the run is completed")
        check(bool((final.get("cloud") or {}).get("job")), "the run records its cloud job")
        checkpoint = project / final["checkpoint"]
        check((checkpoint / "adapter_model.safetensors").is_file(), "the adapter is in place")
        check(checkpoint.name == "checkpoint_cloud", "the adapter uses the fixed folder name")
        check(any(event["type"] == "progress" for event in events), "progress reached the task")
    finally:
        if server is not None:
            server.should_exit = True
            time.sleep(0.3)
        shutil.rmtree(staging, ignore_errors=True)
    if FAILURES:
        print(f"\n{len(FAILURES)} check(s) failed")
        return 1
    print("\nall checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
