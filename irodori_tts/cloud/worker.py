"""The desktop-side compute worker for a cloud job.

Launched exactly like the local worker (same event channel, same stop file), so the window
needs no new task plumbing: it uploads what the server needs, polls the job, mirrors the
server's progress into the task's own event log, then downloads the artifacts into the
places a local run would have written them.
"""

from __future__ import annotations

import contextlib
import json
import shutil
import time
import zipfile
from pathlib import Path

from irodori_tts.desktop.messages import BusinessError, error_message, fmt, t
from irodori_tts.task_control import TaskCancelled, TaskChannel, check_cancel

from .client import CloudClient, ensure_within, load_state
from .protocol import CloudError, read_json, write_json

# The artifact names the server writes and this worker downloads.
ADAPTER_ARCHIVE = "adapter.zip"
RESULT_JSON = "result.json"
AUDIO_FILE = "audio.wav"

# How long a lost server is tolerated before the task fails with a sentence.
STALLED_POLLS = 5


def web_safe(value: str) -> str:
    """A name the server can put in a multipart part and a URL without re-encoding games."""
    name = Path(str(value)).name
    return "".join(ch for ch in name if ch.isalnum() or ch in "._-") or "file"


def cloud_payload(payload: dict) -> dict:
    cloud = payload.get("cloud") if isinstance(payload.get("cloud"), dict) else {}
    return cloud


def client_from(payload: dict, channel: TaskChannel) -> CloudClient:
    cloud = cloud_payload(payload)
    try:
        return CloudClient(
            cloud.get("base_url") or "",
            cloud.get("token") or "",
            poll=cloud.get("poll") or 2.0,
            log=lambda message: print(message, flush=True),
        )
    except CloudError as exc:
        raise BusinessError(t("cloud.bad_address", reason=fmt(exc.message, "", -1))) from exc


def mirror_event(channel: TaskChannel, event: dict) -> None:
    """One server event as the task's own, so the window's progress and chart fill in."""
    kind = event.get("type") or "message"
    values = {
        key: event[key]
        for key in ("step", "total", "loss", "message", "phase", "item")
        if key in event
    }
    if kind == "progress" and not values.get("message"):
        values["message"] = t("cloud.training_steps", step=values.get("step", 0),
                              total=values.get("total", 0))
    if kind in {"progress", "running", "saving", "stopped", "completed"}:
        channel.emit(kind, **values)
    elif kind in {"error", "cancelled"}:
        # The job's final state carries the error sentence; the event is only a log line.
        pass
    elif values:
        channel.emit("stage", message=values.get("message") or kind, **{
            key: value for key, value in values.items() if key != "message"
        })


def upload_progress(channel: TaskChannel, verb: str):
    """A progress callback over one upload, paced so the window redraws a few times a second."""
    last = [0.0]

    def report(done, total):
        now = time.monotonic()
        if done < total and now - last[0] < 0.25:
            return
        last[0] = now
        channel.emit(
            "progress",
            step=round(done / 1000**2),
            total=max(1, round((total or done) / 1000**2)),
            message=verb,
        )

    return report


def dataset_files(payload: dict) -> list[tuple[str, Path, str]]:
    """The preprocessed data a run trains on: the manifest and the encoded latents.

    The manifest is staged for upload rather than sent as it lies on disk, because its
    latent_path values are relative paths written by the desktop's own file system. A
    Windows project writes ``latents\\x.pt``; the server opens the same string as a POSIX
    path and finds no such file. Re-pointing every row at the artifact name it was uploaded
    as keeps the two sides agreeing, and makes the trainer read the names the server has."""
    root = Path(payload["project"])
    directory = root / "initialized"
    manifest = directory / "manifest.jsonl"
    if not manifest.is_file():
        raise BusinessError(t("training.recordings_need_initialization_go_to_data_initialization"))
    files: list[tuple[str, Path, str]] = []
    rows = []
    for row in read_rows(manifest):
        relative = row.get("latent_path")
        if not isinstance(relative, str) or not relative:
            raise BusinessError(t("training.initialization_manifest_is_damaged_initialize_again"))
        path = ensure_within(directory, directory / relative)
        if not path.is_file():
            raise BusinessError(
                t("training.initialization_output_is_damaged_initialize_again",
                  p1=fmt(relative, "", -1))
            )
        name = f"latents/{web_safe(relative)}"
        rows.append({**row, "latent_path": name})
        files.append(("latent", path, name))
    marker = Path(payload.get("job_state") or root / "temp" / "cloud-manifest.json")
    staged = marker.parent / "staging" / f"{marker.stem}.jsonl"
    staged.parent.mkdir(parents=True, exist_ok=True)
    staged.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8"
    )
    return [("manifest", staged, "manifest.jsonl"), *files]


def read_rows(manifest: Path) -> list[dict]:
    rows = []
    for line in manifest.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError as exc:
            raise BusinessError(
                t("training.initialization_manifest_is_damaged_initialize_again")
            ) from exc
        if not isinstance(row, dict):
            raise BusinessError(t("training.initialization_manifest_is_damaged_initialize_again"))
        rows.append(row)
    return rows


def reference_files(request: dict) -> list[tuple[str, Path, str]]:
    """The reference recordings a generation conditions on, named so the request can be
    rewritten to those names."""
    files = []
    for index, value in enumerate(request.get("ref_wavs") or []):
        path = Path(value)
        if not path.is_file():
            raise BusinessError(t("generation_page.remove_missing_references"))
        files.append(("reference", path, f"refs/ref_{index:02d}{path.suffix.lower() or '.wav'}"))
    return files


def remote_request(request: dict, files) -> dict:
    """The request as the server reads it: reference paths become the names uploaded."""
    request = dict(request)
    names = [name for role, _path, name in files if role == "reference"]
    if names:
        request["ref_wavs"] = names
        request["no_ref"] = False
    # An adapter lives on the cloud server; a local path would only confuse it.
    request.pop("lora_adapter", None)
    return request


def job_request(payload: dict) -> dict:
    """The JSON request body for the server, per kind."""
    kind = payload["kind"]
    if kind in {"generate", "batch", "preview"}:
        request = {
            "request": payload["request"],
            "base": payload.get("cloud_base"),
            "model": payload.get("model"),
            "watermark": bool(payload.get("watermark")),
            "voice": payload.get("voice"),
        }
        if kind == "batch":
            request["items"] = payload.get("items") or []
        return request
    run = read_json(Path(payload["run"]) / "run.json", {}) if payload.get("run") else {}
    request = {
        "config": run.get("config") or payload["config"],
        "base": payload.get("cloud_base") or run.get("base"),
        "resume": bool(payload.get("resume")),
    }
    if payload.get("remote_job_id"):
        # Continue the same job instead of starting a new one from its last checkpoint.
        request["job_id"] = payload["remote_job_id"]
    return request


def adapter_archive(payload: dict, folder: Path) -> Path | None:
    """The trained voice to speak with, if this generation uses one: the adapter zipped and
    uploaded so the server needs neither the user's data folder nor a local base model."""
    source = payload.get("cloud_adapter")
    if not source:
        return None
    adapter = Path(source)
    if not adapter.is_dir():
        return None
    archive = folder / ADAPTER_ARCHIVE
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as package:
        for path in sorted(adapter.glob("*")):
            if path.is_file() and path.name != "trainer_state.pt":
                package.write(path, path.name)
    return archive


def create_remote(client: CloudClient, payload: dict, channel: TaskChannel) -> dict:
    kind = payload["kind"]
    request = job_request(payload)
    files = []
    staged_manifest = None
    verb = t("cloud.uploading_data")
    if kind == "train":
        files = dataset_files(payload)
        staged_manifest = next(
            (path for role, path, _name in files if role == "manifest"), None
        )
        verb = t(
            "cloud.uploading_data_size",
            size=fmt(sum(path.stat().st_size for _r, path, _n in files) / 1000**2, ".1f", -1),
        )
    elif kind in {"generate", "batch", "preview"}:
        files = reference_files(payload["request"])
        request["request"] = remote_request(payload["request"], files)
        verb = t("cloud.uploading_references")
        archive = adapter_archive(payload, Path(payload["job_state"]).parent)
        if archive is not None:
            files.append(("adapter", archive, "adapter.zip"))
            verb = t("cloud.uploading_voice")
    check_cancel(channel.stopped)
    channel.emit(
        "stage",
        message=t("cloud.creating_job", count=fmt(len(files), "", -1)),
    )
    try:
        job = client.create_job(
            kind,
            request,
            files=files,
            upload_progress=upload_progress(channel, verb),
            cancel=channel.stopped,
        )
    finally:
        # The staged manifest exists only for this upload: it is not a project file and a
        # failed or retried attempt must not leave one behind for every try.
        if staged_manifest is not None:
            staged_manifest.unlink(missing_ok=True)
    job_id = job.get("id")
    if not job_id:
        raise BusinessError(t("cloud.server_did_not_name_the_job"))
    # Remember the job so a restarted application can find it again.
    state = {
        "id": job_id,
        "kind": kind,
        "base_url": client.base,
        "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "request_id": job.get("request_id") or "",
    }
    write_json(Path(payload["job_state"]), state)
    return job


def continue_remote(client: CloudClient, payload: dict, channel: TaskChannel) -> dict:
    """Ask the server to train its job on to a new step budget, then wait for it.

    A cloud run's recovery state lives on the server, so 'train more' and 'resume' continue
    that job instead of uploading a checkpoint from here."""
    job_id = payload.get("remote_job_id")
    if not job_id:
        raise BusinessError(t("cloud.no_job_to_continue"))
    state = load_state(Path(payload["job_state"]))
    if state.get("id") != job_id:
        # The marker file was lost (a new data folder): the server may still know the job.
        state = {"id": job_id}
    channel.emit("stage", message=t("cloud.resuming_job", id=fmt(job_id, "", -1)))
    request = job_request(payload)
    job = client.continue_job(job_id, {"request": request})
    state.update(id=job.get("id") or job_id, kind=payload["kind"], base_url=client.base)
    write_json(Path(payload["job_state"]), state)
    return job


def train_result(payload: dict, state: dict) -> dict:
    """The run record a local training task would leave, built from the server's answer."""
    run_root = Path(payload["run"])
    root = Path(payload["project"])
    run = read_json(run_root / "run.json")
    step = int(state.get("step") or 0)
    total = int((run.get("config") or {}).get("train", {}).get("max_steps") or 0)
    checkpoint = (state.get("artifacts") or {}).get("adapter")
    if not checkpoint:
        run.update(status="failed", error=t("cloud.no_adapter_returned"), step=step)
        write_json(run_root / "run.json", run)
        raise BusinessError(t("cloud.no_adapter_returned"))
    path = ensure_within(root, root / checkpoint)
    run.update(
        status="stopped" if total and step < total else "completed",
        step=step,
        checkpoint=path.relative_to(root).as_posix(),
        registered=True,
        cloud=cloud_summary(state),
    )
    run.pop("error", None)
    write_json(run_root / "run.json", run)
    return run


def cloud_summary(state: dict) -> dict:
    """What the run record keeps of the cloud that trained it (for the page and support)."""
    return {
        "job": state.get("id"),
        "server": state.get("base_url") or "",
        "device": state.get("device") or "",
        "gpu": state.get("gpu") or "",
        "elapsed": state.get("elapsed_seconds"),
        "training_seconds": state.get("training_seconds"),
    }


def generation_result(payload: dict, state: dict) -> dict:
    """The generation record the server produced, with its audio for this folder."""
    output = ensure_within(Path(payload["project"]) if payload.get("project") else Path(payload["output"]),
                           Path(payload["output"]))
    record = state.get("record")
    if not isinstance(record, dict):
        raise BusinessError(t("cloud.server_did_not_return_the_result"))
    audio = output / AUDIO_FILE
    if not audio.is_file():
        raise BusinessError(t("cloud.audio_missing_after_download"))
    record = dict(record)
    record["cloud"] = cloud_summary(state)
    record["audio"] = str(audio)
    candidates = list(record.get("candidates") or [])
    record["candidates"] = [str(output / Path(name).name) for name in candidates] or [str(audio)]
    write_json(output / "generation.json", {**record, "audio": AUDIO_FILE,
                                            "candidates": [Path(n).name for n in record["candidates"]]})
    return record


def download_artifacts(client: CloudClient, payload: dict, state: dict, channel: TaskChannel):
    """Fetch what the job produced, into the folder a local task would have written."""
    artifacts = state.get("artifacts") or {}
    if payload["kind"] == "train":
        run_root = Path(payload["run"])
        target = ensure_within(run_root, run_root / "checkpoints" / "checkpoint_cloud")
        if target.exists():
            shutil.rmtree(target, ignore_errors=True)
        # The archive holds the adapter files; they unpack into the checkpoint folder the
        # rest of the application expects, marker included.
        with stage_folder(target) as stage:
            archive = stage / ADAPTER_ARCHIVE
            client.download(
                state["id"],
                artifacts.get("adapter_archive") or ADAPTER_ARCHIVE,
                archive,
                progress=download_progress(channel, t("cloud.downloading_adapter")),
                cancel=channel.stopped,
            )
            unpack(archive, stage / "checkpoint")
            checkpoint = stage / "checkpoint"
            marker = read_json(checkpoint / "complete.json", {})
            marker = marker if isinstance(marker, dict) else {}
            marker.setdefault("step", int(state.get("step") or 0))
            # The archive may ship a marker without a file list. Write the real sizes after
            # unpacking, or the desktop's completeness check has nothing to verify against.
            files = marker.get("files")
            if not isinstance(files, dict) or not files:
                marker["files"] = {
                    str(path.relative_to(checkpoint)).replace("\\", "/"): path.stat().st_size
                    for path in checkpoint.rglob("*")
                    if path.is_file() and path.name != "complete.json"
                }
            write_json(checkpoint / "complete.json", marker)
        state["artifacts"] = {**artifacts, "adapter": str(target.relative_to(Path(payload["project"])))}
        return state
    output = Path(payload["output"])
    output.mkdir(parents=True, exist_ok=True)
    audio = output / AUDIO_FILE
    client.download(
        state["id"],
        artifacts.get("audio") or AUDIO_FILE,
        audio,
        progress=download_progress(channel, t("cloud.downloading_audio")),
        cancel=channel.stopped,
    )
    if artifacts.get("result"):
        client.download(
            state["id"],
            artifacts["result"],
            output / RESULT_JSON,
            cancel=channel.stopped,
        )
    return state


@contextlib.contextmanager
def stage_folder(final: Path):
    """A folder built beside its name and moved into place only when complete."""
    stage = final.with_name(f".{final.name}.partial")
    if stage.exists():
        shutil.rmtree(stage, ignore_errors=True)
    stage.mkdir(parents=True)
    try:
        yield stage
        if final.exists():
            shutil.rmtree(final, ignore_errors=True)
        (stage / "checkpoint").replace(final) if (stage / "checkpoint").is_dir() else stage.replace(
            final
        )
    finally:
        with contextlib.suppress(OSError):
            if stage.exists():
                shutil.rmtree(stage, ignore_errors=True)


def unpack(archive: Path, destination: Path) -> None:
    """Unpack a zip of adapter files, refusing anything that would leave the folder."""
    destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as package:
        for member in package.infolist():
            name = member.filename.replace("\\", "/")
            if name.startswith("/") or ".." in Path(name).parts:
                raise BusinessError(t("cloud.archive_has_an_unsafe_path", name=fmt(name, "", -1)))
            if member.is_dir():
                continue
            target = destination / Path(name)
            target.parent.mkdir(parents=True, exist_ok=True)
            with package.open(member) as source, target.open("wb") as sink:
                shutil.copyfileobj(source, sink, 1024 * 256)


def download_progress(channel: TaskChannel, verb: str):
    last = [0.0]

    def report(done, total):
        now = time.monotonic()
        if done < total and now - last[0] < 0.25:
            return
        last[0] = now
        channel.emit(
            "progress",
            step=round(done / 1000**2),
            total=max(1, round((total or done) / 1000**2)),
            message=verb,
        )

    return report


def execute(payload: dict, channel: TaskChannel) -> dict:
    """Upload, wait, download: the whole cloud task, with the window's stop honoured."""
    client = client_from(payload, channel)
    job_id = payload.get("remote_job_id")
    continuing = bool(job_id) and bool(payload.get("resume"))
    if continuing:
        job = continue_remote(client, payload, channel)
        if job.get("state") in ("completed", "failed", "cancelled"):
            return finish(payload, client, job, channel)
    else:
        job = create_remote(client, payload, channel)
        job_id = job["id"]
        # A job that answered with a finished state (a duplicate request id) needs no wait.
        if job.get("state") in ("completed", "failed", "cancelled"):
            return finish(payload, client, job, channel)

    changed = {"step": 0, "total": 0}

    def on_event(event):
        mirror_event(channel, event)
        for key in ("step", "total"):
            if isinstance(event.get(key), int):
                changed[key] = event[key]

    def on_job(state):
        # The same counters keep the remaining-time estimate alive between events.
        channel.emit(
            "stage",
            message=t(
                "cloud.job_state",
                state=fmt(state.get("state"), "", -1),
                step=fmt(state.get("step") or changed["step"], "", -1),
                total=fmt(state.get("total") or changed["total"], "", -1),
            ),
        )

    check_cancel(channel.stopped)
    channel.emit("stage", message=t("cloud.waiting_for_server", id=fmt(job_id, "", -1)))
    state = client.wait(
        job_id,
        on_job=on_job,
        on_event=on_event,
        cancel=channel.stopped,
        stalled_after=STALLED_POLLS,
    )
    if channel.stopped():
        raise TaskCancelled(t("cloud.task_cancelled"))
    return finish(payload, client, state, channel)


def finish(payload: dict, client: CloudClient, state: dict, channel: TaskChannel) -> dict:
    """Turn a finished job into the task's result; raise the reason when it did not succeed."""
    status = state.get("state")
    if status == "cancelled":
        raise TaskCancelled(t("cloud.job_cancelled"))
    if status == "failed":
        raise BusinessError(
            t("cloud.job_failed", reason=fmt(state.get("error") or "", "", -1))
        )
    if status != "completed":
        raise BusinessError(t("cloud.job_ended_unexpectedly", state=fmt(status, "", -1)))
    channel.emit("stage", message=t("cloud.downloading_result"))
    state = download_artifacts(client, payload, state, channel)
    write_json(Path(payload["job_state"]), {**read_json_or(Path(payload["job_state"]), {}),
                                            "finished": state})
    if payload["kind"] == "train":
        return train_result(payload, state)
    return generation_result(payload, state)


def read_json_or(path: Path, default):
    try:
        value = read_json(path, default)
    except (OSError, ValueError):
        return default
    return value if value is not None else default


def main(task: Path) -> int:
    channel = TaskChannel()
    channel.emit("running", process_id=0)
    payload = read_json(task / "request.json", {})
    try:
        result = execute(payload, channel)
        channel.emit("result", result=result)
        return 0
    except TaskCancelled:
        channel.emit("cancelled", message=t("cloud.task_cancelled"))
        return 0
    except BaseException as exc:  # noqa: BLE001 - reported to the task log, never to a console
        import traceback

        traceback.print_exc()
        channel.emit("error", message=error_message(exc))
        return 1


if __name__ == "__main__":
    import sys

    raise SystemExit(main(Path(sys.argv[1])))
