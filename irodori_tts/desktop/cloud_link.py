"""The desktop's view of the cloud backend: settings, task payloads, and the job markers.

Plain data and the standard library only, so the window can read and validate its cloud
settings without importing a web stack, torch, or the server: only the compute worker and
the server itself import ``irodori_tts.cloud``.
"""

from __future__ import annotations

import time
from pathlib import Path

from . import base_models
from .storage import read_json

# The settings key holding everything above.
SETTING = "cloud"
DEFAULTS = {
    "enabled": False,
    "base_url": "",
    "token": "",
    # Seconds between polls of a running job; short enough to feel live, long enough not to
    # hammer a small server.
    "poll": 2.0,
}
# Task kinds a cloud backend can run.
KINDS = ("train", "generate", "batch", "preview")


def settings(store) -> dict:
    """The cloud settings, with defaults filled and values of the right type."""
    value = store.settings.get(SETTING)
    value = value if isinstance(value, dict) else {}
    merged = {}
    for key, default in DEFAULTS.items():
        given = value.get(key, default)
        merged[key] = given if isinstance(given, type(default)) else default
    merged["base_url"] = str(merged["base_url"] or "").strip()
    merged["token"] = str(merged["token"] or "").strip()
    merged["poll"] = min(30.0, max(0.5, float(merged["poll"] or 2.0)))
    return merged


def usable(store) -> bool:
    """Whether the backend is switched on and says how to reach it."""
    cloud = settings(store)
    return bool(cloud["enabled"]) and bool(cloud["base_url"])


def save(store, **values) -> dict:
    """Write the cloud settings as they are typed.

    The settings page saves while the address is being typed, so an empty one is stored as
    it is: `usable` is False for it, and the pages that would use the backend then say so
    in a sentence instead of the save failing."""
    merged = {**settings(store), **values}
    store.settings[SETTING] = merged
    store.save()
    return merged


def base_record(store, payload: dict) -> dict | None:
    """The base a cloud job trains or speaks with, as the server reads it.

    A generation names a base id; a training payload names a run, whose record is the one it
    was created with. The server matches the architecture, so the record is enough."""
    if isinstance(payload.get("cloud_base"), dict):
        return payload["cloud_base"]
    run = payload.get("run")
    if run:
        record = read_json(Path(run) / "run.json", {}) or {}
        if isinstance(record.get("base"), dict):
            return record["base"]
    base_id = payload.get("base")
    if not base_id:
        return None
    installed = next((base for base in base_models.load_registry(
        store.root / "resources") if base.id == base_id), None)
    if installed is not None:
        return base_models.base_record(installed)
    entry = base_models.catalog_base(str(base_id))
    if entry is None:
        return None
    return {
        "id": entry.id,
        "name": entry.name,
        "repo": entry.repo,
        "revision": None,
        "architecture": dict(entry.architecture),
    }


def decorate(store, payload: dict) -> dict:
    """The payload a cloud task runs with, or the payload unchanged when the cloud is off.

    A generation that speaks with a trained voice carries its LoRA adapter too, so a voice
    made here can be heard from the cloud without installing its base locally."""
    if not usable(store) or payload.get("kind") not in KINDS:
        return payload
    if payload.get("kind") == "train" and payload.get("resume"):
        # Continuing a run needs its optimizer state, which stays on this computer; the page
        # refuses the action before it gets here, and this is the second guard.
        return payload
    cloud = settings(store)
    decorated = {
        **payload,
        "cloud": {
            "base_url": cloud["base_url"],
            "token": cloud["token"],
            "poll": cloud["poll"],
        },
        "job_state": str(job_state(store, payload)),
    }
    record = base_record(store, payload)
    if record:
        decorated["cloud_base"] = record
    adapter = (payload.get("request") or {}).get("lora_adapter")
    if payload.get("kind") in {"generate", "batch", "preview"} and adapter:
        folder = Path(str(adapter))
        if folder.is_dir():
            decorated["cloud_adapter"] = str(folder)
    return decorated


def job_state(store, payload: dict) -> Path:
    """Where a cloud task keeps its remote job id, so a restart can point at it again."""
    stamp = payload.get("cloud_stamp") or time.strftime("%Y%m%d-%H%M%S")
    folder = Path(store.root) / "cloud"
    kind = payload.get("kind", "job")
    marker = Path(payload["run"]).name if payload.get("run") else Path(
        str(payload.get("output") or "job")
    ).name
    return folder / f"{kind}-{marker}-{stamp}.json"


def load_marker(path) -> dict:
    """The job a cloud task recorded in its marker file, {} when there is none."""
    if not path:
        return {}
    try:
        marker = read_json(Path(path), {})
    except (OSError, ValueError):
        return {}
    return marker if isinstance(marker, dict) and marker.get("id") else {}


def run_marker(store, root: Path, run_root: Path) -> dict:
    """The cloud job a run was trained by: the newest marker for it in the data folder.

    A run's own folder only carries the checkpoint, so the marker is found by the name the
    task gave it (kind-marker-stamp.json); the newest matching one is the live job."""
    folder = Path(store.root) / "cloud"
    if not folder.is_dir():
        return {}
    prefix = f"train-{Path(run_root).name}-"
    markers = []
    for path in folder.glob(f"{prefix}*.json"):
        marker = load_marker(path)
        if marker:
            markers.append((path.stat().st_mtime, marker, path))
    if not markers:
        return {}
    _stamp, marker, path = max(markers, key=lambda entry: entry[0])
    return {**marker, "job_state": str(path)}
