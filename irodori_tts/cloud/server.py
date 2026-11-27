"""An HTTP service that trains and generates on a GPU machine.

Run it where the GPU is (a rented box, a lab server) and point the desktop's cloud setting
at it: the desktop uploads the preprocessed dataset or the reference audio, this service
runs the same pinned Irodori-TTS code the desktop bundles, and the artifacts are fetched
back. Nothing here touches a desktop data folder; each job gets a folder of its own.

    python -m irodori_tts.cloud.server --host 0.0.0.0 --port 7863 --token <secret>

Design notes, because they matter for reliability:

* A job is a folder under ``--root``/jobs/<id>/ with a ``job.json`` (state, counters,
  message, artifacts) and an ``events.jsonl`` in the format the desktop's task reader
  already understands. The folder *is* the state: a restarted server keeps its jobs, and a
  job interrupted by a restart reports itself as failed rather than pretending to run.
* Every request is remembered by its ``X-Irodori-Request`` id, so a client that retried
  after a dropped answer receives the job it already started.
* A job runs in a background thread; a cancel writes the stop file the trainer already
  honours, and training stops at a safe checkpoint boundary.
* With ``--host 0.0.0.0`` the service refuses to start without a token, so an open port is
  never an open GPU.

The web layer needs the ``cloud`` extra (fastapi, python-multipart, uvicorn); training and
generation need torch and the upstream package, exactly as the desktop does.
"""

from __future__ import annotations

import argparse
import json
import shutil
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

from .protocol import (
    FINAL_STATES,
    KINDS,
    PROTOCOL_VERSION,
    REQUEST_ID_HEADER,
    TOKEN_HEADER,
    read_json,
    valid_request_id,
    write_json,
)

# The web layer is imported here, not inside create_app: annotations are resolved against the
# module namespace, so a class local to a function would not be recognised and every handler
# would read its own arguments as query parameters.
try:  # pragma: no cover - the extra is optional for the desktop
    from fastapi import FastAPI, Request, UploadFile
    from fastapi.responses import FileResponse, JSONResponse
except ImportError:  # pragma: no cover
    FastAPI = Request = UploadFile = FileResponse = JSONResponse = None

# Every job POST carries this per-file part header; the server keys uploads by it.
NAME_HEADER = "X-Irodori-Name"
MAX_EVENTS_PER_READ = 2000
# Job folders kept; older finished jobs are pruned with their files.
KEEP_JOBS = 40


class JobError(Exception):
    """A request the service answers with an error status."""

    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status, self.message = status, message


class Stopped(Exception):
    """Raised inside a job that was cancelled, to leave at a safe boundary."""


def now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def identity() -> str:
    return uuid.uuid4().hex


def log_line(text: str, limit: int = 400) -> str:
    return " ".join(str(text or "").split())[:limit]


@dataclass
class Job:
    """One job's record and the handles that drive it."""

    id: str
    kind: str
    request_id: str = ""
    state: str = "queued"
    created: str = field(default_factory=now)
    started: str | None = None
    ended: str | None = None
    step: int = 0
    total: int = 0
    message: str = ""
    error: str | None = None
    artifacts: dict = field(default_factory=dict)
    device: str = ""
    gpu: str = ""
    elapsed_seconds: float | None = None
    training_seconds: float | None = None
    record: dict | None = None
    cancel_requested: bool = False
    sequence: int = 0
    # Not persisted: the live thread, the folder root and the event-log lock.
    thread: threading.Thread | None = None
    root: Path | None = None
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    @property
    def folder(self) -> Path:
        return (self.root or Path(".")) / "jobs" / self.id

    @property
    def stop_file(self) -> Path:
        return self.folder / "stop"

    @property
    def event_log(self) -> Path:
        return self.folder / "events.jsonl"

    def public(self) -> dict:
        """What a client reads: no local paths, no token, nothing about the host's layout."""
        return {
            "id": self.id,
            "kind": self.kind,
            "state": self.state,
            "created": self.created,
            "started": self.started,
            "ended": self.ended,
            "step": self.step,
            "total": self.total,
            "message": self.message,
            "error": self.error,
            "artifacts": dict(self.artifacts),
            "device": self.device,
            "gpu": self.gpu,
            "elapsed_seconds": self.elapsed_seconds,
            "training_seconds": self.training_seconds,
            "record": self.record,
            "cancel_requested": self.cancel_requested,
            "protocol": PROTOCOL_VERSION,
            "request_id": self.request_id,
        }


PERSISTED = tuple(
    name for name in Job.__dataclass_fields__ if name not in {"thread", "root", "lock"}
)


class Registry:
    """Jobs on disk: one folder each, one lock for the index, one per job for its log."""

    def __init__(self, root: Path, *, token: str = "", keep: int = KEEP_JOBS):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.jobs_root = self.root / "jobs"
        self.jobs_root.mkdir(exist_ok=True)
        self.token = token.strip()
        self.keep = max(1, int(keep))
        self.lock = threading.Lock()
        self.jobs: dict[str, Job] = {}
        self.requests: dict[str, str] = {}
        self._load()

    # ----- persistence -----

    def _load(self) -> None:
        for path in sorted(self.jobs_root.glob("*/job.json")):
            try:
                data = read_json(path, {})
            except (OSError, ValueError):
                continue
            if not isinstance(data, dict) or not data.get("id"):
                continue
            job = Job(**{name: data[name] for name in PERSISTED if name in data}, root=self.root)
            if job.state not in FINAL_STATES:
                job.state = "failed"
                job.error = "the cloud server restarted while this job was running"
                job.ended = now()
                self._persist(job)
            self.jobs[job.id] = job
            if job.request_id:
                self.requests[job.request_id] = job.id
        self._prune()

    def _persist(self, job: Job) -> None:
        write_json(job.folder / "job.json", {name: getattr(job, name) for name in PERSISTED})

    def _prune(self) -> None:
        """Keep the newest jobs; the oldest finished ones and their files go."""
        if len(self.jobs) <= self.keep:
            return
        finished = sorted(
            (job for job in self.jobs.values() if job.state in FINAL_STATES),
            key=lambda job: job.ended or job.created,
        )
        for job in finished[: len(self.jobs) - self.keep]:
            self.remove(job.id)

    def remove(self, job_id: str) -> None:
        job = self.jobs.pop(job_id, None)
        if job is not None:
            self.requests.pop(job.request_id, None)
        shutil.rmtree(self.jobs_root / job_id, ignore_errors=True)

    # ----- access -----

    def get(self, job_id: str) -> Job:
        job = self.jobs.get(job_id)
        if job is None:
            raise JobError(404, "no such job")
        return job

    def create(self, kind: str, request_id: str) -> tuple[Job, bool]:
        """(job, created): an id already known returns the job that request made."""
        with self.lock:
            known = self.requests.get(request_id)
            if known and known in self.jobs:
                return self.jobs[known], False
            job = Job(id=identity(), kind=kind, request_id=request_id, state="queued",
                      root=self.root)
            job.folder.mkdir(parents=True)
            self.jobs[job.id] = job
            self.requests[request_id] = job.id
            self._persist(job)
            self._prune()
        return job, True

    def recent(self, limit: int = 50) -> list[dict]:
        jobs = sorted(self.jobs.values(), key=lambda job: job.created, reverse=True)
        return [job.public() for job in jobs[: max(1, min(limit, 200))]]

    def running(self) -> int:
        return sum(1 for job in self.jobs.values() if job.state not in FINAL_STATES)

    # ----- events -----

    def emit(self, job: Job, kind: str, **values) -> None:
        """One numbered line in the job's own log."""
        with job.lock:
            job.sequence += 1
            event = {
                "task_id": job.id,
                "sequence": job.sequence,
                "type": kind,
                "time": now(),
                **values,
            }
            with job.event_log.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(event, ensure_ascii=False) + "\n")
                stream.flush()
        for key in ("step", "total", "message"):
            if values.get(key) is not None:
                setattr(job, key, values[key])

    def events(self, job: Job, since: int = 0, limit: int = 500) -> list[dict]:
        path = job.event_log
        if not path.is_file():
            return []
        out = []
        cap = min(max(1, limit), MAX_EVENTS_PER_READ)
        with path.open("r", encoding="utf-8", errors="replace") as stream:
            for line in stream:
                line = line.strip()
                if not line:
                    continue
                try:
                    event = json.loads(line)
                except ValueError:
                    continue
                if not isinstance(event, dict):
                    continue
                if int(event.get("sequence") or 0) <= since:
                    continue
                out.append(event)
                if len(out) >= cap:
                    break
        return out

    # ----- lifecycle -----

    def cancel(self, job: Job) -> dict:
        if job.state in FINAL_STATES:
            return job.public()
        job.cancel_requested = True
        job.message = "stopping at the next safe boundary"
        job.stop_file.touch()
        self.emit(job, "stage", message=job.message)
        self._persist(job)
        return job.public()

    def finish(self, job: Job, state: str, *, error: str | None = None, **values) -> None:
        job.state = state
        job.ended = now()
        job.error = error
        for key, value in values.items():
            if hasattr(job, key):
                setattr(job, key, value)
        if job.started and job.ended:
            try:
                job.elapsed_seconds = round(
                    time.mktime(time.strptime(job.ended, "%Y-%m-%dT%H:%M:%S%z"))
                    - time.mktime(time.strptime(job.started, "%Y-%m-%dT%H:%M:%S%z")),
                    1,
                )
            except (ValueError, OverflowError):
                pass
        self._persist(job)
        with self.lock:
            self._prune()

    def sweep_stalled(self) -> None:
        """A job whose thread died without reporting ends as failed, not as 'running'."""
        for job in list(self.jobs.values()):
            if job.state in FINAL_STATES:
                continue
            if job.thread is not None and not job.thread.is_alive():
                self.finish(job, "failed", error=job.error or "the job ended without a result")


def gpu_report() -> tuple[str, str]:
    """(device, gpu) of this machine, without importing torch."""
    gpu = ""
    try:
        import subprocess

        probe = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if probe.returncode == 0 and probe.stdout.strip():
            gpu = probe.stdout.splitlines()[0].strip()
    except (OSError, subprocess.SubprocessError, ImportError):
        gpu = ""
    return ("cuda" if gpu else "cpu"), gpu


def safe_name(name: str) -> str:
    """A path component from an upload: no separators, no traversal, bounded length."""
    import re

    cleaned = re.sub(r"[^A-Za-z0-9._-]", "_", Path(str(name)).name).strip("._")
    return (cleaned or "file")[:120]


def upload_target(folder: Path, name: str) -> Path:
    """Where an uploaded part is written, refusing anything that leaves input/."""
    relative = Path(str(name).replace("\\", "/"))
    if relative.is_absolute() or ".." in relative.parts or not relative.parts:
        raise JobError(400, "an uploaded file has an unsafe name")
    base = (folder / "input").resolve()
    target = base.joinpath(*[safe_name(part) for part in relative.parts])
    if not target.resolve().is_relative_to(base):
        raise JobError(400, "an uploaded file has an unsafe name")
    return target


def validate(kind: str, request: dict, folder: Path) -> None:
    """Refuse an obviously unusable job before a GPU is occupied."""
    if not isinstance(request, dict):
        raise JobError(400, "the request must be a JSON object")
    if kind == "train":
        config = request.get("config")
        if not isinstance(config, dict) or not isinstance(config.get("train"), dict):
            raise JobError(400, "a training job needs the run configuration")
        if not (folder / "input" / "manifest.jsonl").is_file():
            raise JobError(400, "a training job needs the dataset manifest")
        if not isinstance(request.get("base"), dict):
            raise JobError(400, "a training job needs the base model record")
        return
    body = request.get("request")
    if not isinstance(body, dict) or not str(body.get("text") or "").strip():
        raise JobError(400, "a generation job needs the text to speak")
    if kind == "batch" and not request.get("items"):
        raise JobError(400, "a batch job needs items")


class Service:
    """The jobs themselves: validation, dispatch to a worker thread, artifact listing."""

    def __init__(self, root: Path, *, token: str = "", base_map: dict | None = None,
                 keep: int = KEEP_JOBS, resource_root: Path | None = None,
                 concurrency: int = 1):
        self.registry = Registry(root, token=token, keep=keep)
        self.base_map = base_map or {}
        self.base_map_resource = resource_root
        self.device, self.gpu = gpu_report()
        # Jobs beyond this many wait in the queue (a GPU runs one at a time by default).
        self.concurrency = max(1, int(concurrency))
        self.slots = threading.Semaphore(self.concurrency)

    @property
    def token(self) -> str:
        return self.registry.token

    # ----- health -----

    def health(self) -> dict:
        return {
            "ok": True,
            "app": "Irodori TTS cloud backend",
            "protocol": PROTOCOL_VERSION,
            "kinds": list(KINDS),
            "device": self.device,
            "gpu": self.gpu,
            "token_required": bool(self.token),
            "running": self.registry.running(),
            "torch": self._torch_version(),
        }

    @staticmethod
    def _torch_version() -> str | None:
        try:
            import importlib.metadata

            return importlib.metadata.version("torch")
        except Exception:
            return None

    # ----- creation -----

    def start_job(self, kind: str, request: dict, request_id: str, uploads) -> dict:
        if kind not in KINDS:
            raise JobError(400, f"unknown job kind: {kind}")
        if not valid_request_id(request_id):
            raise JobError(400, "the request id is missing or malformed")
        known = self.registry.requests.get(request_id)
        if known:
            # A retry of a request this server already accepted: answer with its job.
            return self.registry.get(known).public()
        job, created = self.registry.create(kind, request_id)
        if not created:  # pragma: no cover - covered by the check above
            return job.public()
        try:
            for name, source in uploads:
                target = upload_target(job.folder, name)
                target.parent.mkdir(parents=True, exist_ok=True)
                with target.open("wb") as sink:
                    shutil.copyfileobj(source, sink, 1024 * 1024)
            write_json(job.folder / "request.json", {"kind": kind, "request": request})
            validate(kind, request, job.folder)
        except BaseException as exc:  # noqa: BLE001
            self.registry.finish(job, "failed", error=log_line(exc))
            self.registry.remove(job.id)
            if isinstance(exc, JobError):
                raise
            raise JobError(400, f"the job could not be prepared: {log_line(exc)}") from exc
        thread = threading.Thread(
            target=self._run_gated, args=(job,), name=f"cloud-job-{job.id[:8]}", daemon=True
        )
        job.thread = thread
        thread.start()
        return job.public()

    def _run_gated(self, job: Job) -> None:
        """Wait for a free slot, then run: one GPU, one job at a time unless told otherwise."""
        while not self.slots.acquire(timeout=1.0):
            if job.cancel_requested:
                self.registry.finish(job, "cancelled", message="cancelled while queued")
                return
        try:
            self._run(job)
        finally:
            self.slots.release()

    def cancel(self, job_id: str) -> dict:
        return self.registry.cancel(self.registry.get(job_id))

    def continue_job(self, job_id: str, body: dict) -> dict:
        """Train a finished job on to a bigger step budget.

        The recovery state (optimizer, RNG, step) never leaves the server, so 'train more'
        and 'resume' mean: same job, same folder, new max_steps — the trainer's own
        ``--resume`` picks it up from its last checkpoint."""
        job = self.registry.get(job_id)
        if job.kind != "train":
            raise JobError(400, "only a training job can be continued")
        if job.state == "running":
            raise JobError(409, "the job is still running")
        if job.state not in FINAL_STATES:
            raise JobError(409, "the job has not finished yet")
        request = body.get("request") if isinstance(body.get("request"), dict) else {}
        if not isinstance(request.get("config"), dict):
            raise JobError(400, "continuing a job needs the run configuration")
        if job.thread is not None and job.thread.is_alive():
            raise JobError(409, "the job is still running")
        # The job continues from its own last checkpoint, so it keeps its artifacts folder.
        write_json(job.folder / "request.json", {"kind": "train", "request": request})
        job.state = "queued"
        job.ended = None
        job.error = None
        job.cancel_requested = False
        job.message = "queued to continue"
        job.stop_file.unlink(missing_ok=True)
        self.registry._persist(job)
        self.registry.emit(job, "stage", message="continuing from the last checkpoint")
        thread = threading.Thread(
            target=self._run_gated, args=(job,), name=f"cloud-job-{job.id[:8]}", daemon=True
        )
        job.thread = thread
        thread.start()
        return job.public()

    def job(self, job_id: str) -> dict:
        self.registry.sweep_stalled()
        return self.registry.get(job_id).public()

    def events(self, job_id: str, since: int = 0, limit: int = 500) -> list[dict]:
        return self.registry.events(self.registry.get(job_id), since=since, limit=limit)

    def jobs(self, limit: int = 50) -> list[dict]:
        self.registry.sweep_stalled()
        return self.registry.recent(limit)

    def artifact(self, job_id: str, name: str) -> Path:
        """The path of one finished artifact, checked to sit inside the job's output."""
        job = self.registry.get(job_id)
        if job.state != "completed":
            raise JobError(409, "the job has not completed")
        known = {Path(value).name for value in job.artifacts.values()}
        if safe_name(name) not in known:
            raise JobError(404, "the job has no such artifact")
        output = (job.folder / "output").resolve()
        path = (output / safe_name(name)).resolve()
        if not path.is_file() or not path.is_relative_to(output):
            raise JobError(404, "the artifact is missing")
        return path

    # ----- running -----

    def _run(self, job: Job) -> None:
        from . import runners

        job.started = now()
        job.state = "running"
        job.device = self.device
        job.gpu = self.gpu
        job.message = "preparing on the cloud GPU"
        self.registry._persist(job)
        self.registry.emit(job, "running", step=0, total=job.total, message=job.message)

        def emit(kind: str, **values) -> None:
            self.registry.emit(job, kind, **values)
            if job.cancel_requested:
                raise Stopped()

        try:
            payload = read_json(job.folder / "request.json", {}) or {}
            request = payload.get("request") or {}
            output = job.folder / "output"
            output.mkdir(parents=True, exist_ok=True)
            if job.kind == "train" and request.get("resume"):
                # A continued run keeps the configuration it was created with and takes only
                # the new step budget and save interval from the continuation request.
                established = read_json(job.folder / "config.json", {}) or {}
                if established.get("train"):
                    request = {
                        **request,
                        "config": {
                            **established,
                            "train": {**established["train"],
                                      **((request.get("config") or {}).get("train") or {})},
                        },
                    }
            resolver = runners.BaseResolver(
                base_map=self.base_map, resource_root=self.base_map_resource
            )
            base_checkpoint, _name = resolver.resolve(request.get("base"))
            if job.kind == "train":
                artifacts, result = self._train(job, runners, request, base_checkpoint, emit)
            else:
                artifacts, result = self._generate(job, runners, request, base_checkpoint, emit)
            self.registry.finish(
                job,
                "completed",
                step=int(result.get("step") or job.step),
                total=int(result.get("total") or job.total),
                artifacts=artifacts,
                record=result.get("record"),
                training_seconds=result.get("training_seconds"),
                message="finished",
            )
        except Stopped:
            self.registry.finish(job, "cancelled", message="stopped at a safe boundary")
        except Exception as exc:  # noqa: BLE001 - a job failure is data, not a crash
            import traceback

            traceback.print_exc()
            self.registry.finish(job, "failed", error=log_line(exc) or "the job failed")

    def _train(self, job: Job, runners, request: dict, base_checkpoint: Path, emit):
        config = runners.train_config(request.get("config") or {}, base_checkpoint)
        # Keep the model section this job trains with: a later continuation request sends the
        # desktop's copy of the config, which must not swap the shape under the weights.
        write_json(job.folder / "config.json", config)
        manifest = job.folder / "input" / "manifest.jsonl"
        resume = None
        if request.get("resume"):
            # Continue this job's own last checkpoint rather than starting over.
            checkpoint, _step = runners.latest_checkpoint(job.folder / "output")
            if checkpoint is not None:
                resume = checkpoint
        result = runners.run_training(
            folder=job.folder,
            config=config,
            base_checkpoint=base_checkpoint,
            manifest=manifest,
            emit=emit,
            stop_file=job.stop_file,
            resume_checkpoint=resume,
        )
        artifacts = self._publish_adapter(job, runners, result)
        return artifacts, result

    def _publish_adapter(self, job: Job, runners, result: dict) -> dict:
        output = job.folder / "output"
        checkpoint = result.get("checkpoint")
        if checkpoint is None:
            raise runners.RunError("training produced no checkpoint")
        archive = output / "adapter.zip"
        runners.zip_checkpoint(checkpoint, archive)
        record = {
            "step": result.get("step"),
            "total": result.get("total"),
            "training_seconds": result.get("training_seconds"),
            "device": job.device,
            "gpu": job.gpu,
        }
        result["record"] = record
        write_json(output / "result.json", record)
        return {"adapter_archive": "adapter.zip", "result": "result.json"}

    def _generate(self, job: Job, runners, request: dict, base_checkpoint: Path, emit):
        output = job.folder / "output"
        body = request.get("request") if isinstance(request.get("request"), dict) else {}
        watermark = bool(request.get("watermark"))
        record = {}
        if job.kind == "batch":
            items = request.get("items") or []
            files = []
            for index, item in enumerate(items, 1):
                emit("stage", message=f"item {index} of {len(items)}")
                piece = {**body, "text": item.get("text") or "", "num_candidates": 1}
                if item.get("caption"):
                    piece["caption"] = item["caption"]
                result, piece_record = runners.run_generation(
                    folder=job.folder,
                    request=piece,
                    base_checkpoint=base_checkpoint,
                    emit=emit,
                    watermark=watermark,
                )
                written = runners.save_audio(
                    result, output / f"audio_{index:03d}.wav"
                )
                files.append([path.name for path in written])
            record = {
                "batch": True,
                "files": files,
                "request": {key: value for key, value in body.items() if key != "ref_wavs"},
                "adapter": bool(body.get("lora_adapter")),
            }
            write_json(output / "result.json", record)
            return {"audio": files[0][0], "result": "result.json"}, {"record": record}
        result, record = runners.run_generation(
            folder=job.folder,
            request=body,
            base_checkpoint=base_checkpoint,
            emit=emit,
            watermark=watermark,
        )
        written = runners.save_audio(result, output / "audio.wav")
        record["files"] = [path.name for path in written]
        write_json(output / "result.json", record)
        return {"audio": "audio.wav", "result": "result.json"}, {"record": record}


def create_app(service: Service):
    """The FastAPI application around the service (the web extra must be installed)."""
    if FastAPI is None:  # pragma: no cover - only without the extra
        raise SystemExit(
            "the cloud server needs fastapi, python-multipart and uvicorn: pip install -e .[cloud]"
        )

    import hmac

    app = FastAPI(title="Irodori TTS cloud backend", version=str(PROTOCOL_VERSION))

    def error(status: int, message: str) -> JSONResponse:
        return JSONResponse({"error": message}, status_code=status)

    def authorised(request: Request) -> bool:
        if not service.token:
            return True
        given = request.headers.get(TOKEN_HEADER) or ""
        return hmac.compare_digest(given, service.token)

    @app.middleware("http")
    async def guard(request: Request, call_next):
        if request.url.path.rstrip("/").endswith("/health"):
            return await call_next(request)
        if not authorised(request):
            return error(401, "missing or wrong token")
        return await call_next(request)

    @app.get("/api/v1/health")
    def health():
        return service.health()

    @app.get("/api/v1/jobs")
    def jobs(limit: int = 50):
        return {"jobs": service.jobs(limit=limit)}

    @app.get("/api/v1/jobs/{job_id}")
    def job(job_id: str):
        try:
            return service.job(job_id)
        except JobError as exc:
            return error(exc.status, exc.message)

    @app.get("/api/v1/jobs/{job_id}/events")
    def events(job_id: str, since: int = 0, limit: int = 500):
        try:
            return {"events": service.events(job_id, since=since, limit=limit)}
        except JobError as exc:
            return error(exc.status, exc.message)

    @app.post("/api/v1/jobs/{job_id}/cancel")
    def cancel(job_id: str):
        try:
            return service.cancel(job_id)
        except JobError as exc:
            return error(exc.status, exc.message)

    @app.post("/api/v1/jobs/{job_id}/continue")
    async def continue_job(job_id: str, request: Request):
        try:
            body = json.loads(await request.body() or b"{}")
        except ValueError:
            return error(400, "the body is not valid JSON")
        try:
            return service.continue_job(job_id, body if isinstance(body, dict) else {})
        except JobError as exc:
            return error(exc.status, exc.message)

    @app.get("/api/v1/jobs/{job_id}/files/{name}")
    def artifact(job_id: str, name: str):
        try:
            path = service.artifact(job_id, name)
        except JobError as exc:
            return error(exc.status, exc.message)
        return FileResponse(path, filename=path.name)

    async def part_text(value) -> str:
        """The body of a multipart part, whether the client sent it as text or as a file."""
        if value is None:
            return ""
        if isinstance(value, str):
            return value
        return (await value.read()).decode("utf-8", errors="replace")

    @app.post("/api/v1/jobs")
    async def create(request: Request):
        form = await request.form()
        kind = (await part_text(form.get("kind"))).strip()
        raw = await part_text(form.get("request"))
        if not raw:
            return error(400, "the request part is missing")
        try:
            payload = json.loads(raw)
        except ValueError:
            return error(400, "the request part is not valid JSON")
        uploads = []
        for entry in form.getlist("files"):
            if isinstance(entry, str):
                continue
            # The part header names the file: a browser would otherwise invent one.
            name = entry.headers.get(NAME_HEADER) if entry.headers else None
            uploads.append((name or entry.filename or "file", entry.file))
        request_id = request.headers.get(REQUEST_ID_HEADER) or ""
        try:
            return service.start_job(kind, payload, request_id, uploads)
        except JobError as exc:
            return error(exc.status, exc.message)

    return app


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Irodori TTS cloud backend")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7863)
    parser.add_argument("--root", default="cloud-jobs", help="where job folders live")
    parser.add_argument("--token", default="", help="shared secret the desktop presents")
    parser.add_argument(
        "--base-map",
        default="",
        help="base id or repository = checkpoint path, comma separated (offline servers)",
    )
    parser.add_argument(
        "--resources",
        default="",
        help="a desktop data folder's resources directory, to reuse installed base models",
    )
    parser.add_argument("--keep", type=int, default=KEEP_JOBS, help="job folders to keep")
    args = parser.parse_args(argv)
    if args.host not in ("127.0.0.1", "localhost", "::1") and not args.token:
        print(
            "refusing to listen on a public address without --token: "
            "an open port would be an open GPU",
            flush=True,
        )
        return 2
    base_map = {}
    for entry in filter(None, (part.strip() for part in args.base_map.split(","))):
        key, _, value = entry.partition("=")
        if key.strip() and value.strip():
            base_map[key.strip()] = value.strip()
    service = Service(
        Path(args.root),
        token=args.token,
        base_map=base_map,
        keep=args.keep,
        resource_root=Path(args.resources) if args.resources else None,
    )
    app = create_app(service)
    import uvicorn

    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
