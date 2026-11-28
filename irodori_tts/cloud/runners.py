"""What a job actually does on the GPU machine: train an adapter, or synthesize speech.

Split from the HTTP service so the service can be exercised (and unit-checked) without
torch, while the heavy packages are imported only when a job starts.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

from .protocol import read_json

# Where the pinned upstream trainer and runtime live (the same app folder as the desktop).
_REPO = Path(__file__).resolve().parents[2]

# The trainer's progress lines: "step=120 loss=0.412345 rf=... lr=1e-04".
_STEP_LINE = re.compile(r"step=(\d+)\s+loss=([0-9.eE+-]+)")
CHECKPOINT_PATTERN = re.compile(r"^checkpoint_(?:best_val_loss_)?(\d+)$")
DEFAULT_CODEC_REPO = "Aratako/Semantic-DACVAE-Japanese-32dim"


class RunError(Exception):
    """A job that could not produce its artifacts, with a sentence for the user."""


def upstream_file(relative: str) -> Path:
    from irodori_tts.upstream import upstream_file as resolve

    return resolve(relative)


# ----- base models -----


class BaseResolver:
    """Finds a base checkpoint on this machine.

    Order: an explicit map (base id or repository -> path, from ``--base-map``), then the
    desktop's own registry if this server runs beside a data folder, then Hugging Face (the
    catalog repository, with the tokenizer folder the trainer needs).
    """

    def __init__(self, *, base_map: dict | None = None, cache: Path | None = None,
                 resource_root: Path | None = None):
        self.base_map = {str(key): Path(value) for key, value in (base_map or {}).items()}
        self.cache = Path(cache) if cache else Path.home() / ".cache" / "irodori-cloud"
        self.resource_root = Path(resource_root) if resource_root else None
        self._registry: list | None = None

    def resolve(self, base: dict | None) -> tuple[Path, str]:
        """(checkpoint, name) for a base record like the desktop writes it."""
        base = base if isinstance(base, dict) else {}
        for key in (base.get("id"), base.get("repo")):
            if key and key in self.base_map:
                path = self._checkpoint_in(self.base_map[key])
                if path is not None:
                    return path, str(base.get("name") or key)
                raise RunError(
                    f"the --base-map entry for {key} has no model file: {self.base_map[key]}"
                )
        local = self._from_registry(base)
        if local is not None:
            return local
        catalog = self._catalog()
        entry = next((item for item in catalog if item.get("id") and item["id"] == base.get("id")), None)
        if entry is None:
            architecture = base.get("architecture") or {}
            entry = next(
                (item for item in catalog if item.get("architecture") == architecture), None
            )
        if entry is None:
            raise RunError(
                "this server has no checkpoint for the requested base; pass --base-map with "
                "the base id or repository and a local model file"
            )
        return self._from_hub(entry), str(entry.get("name") or entry.get("repo"))

    def _from_registry(self, base: dict):
        """A base already installed where the desktop keeps them (beside this app)."""
        if self.resource_root is None:
            return None
        if self._registry is None:
            try:
                from irodori_tts.desktop import base_models

                self._registry = base_models.load_registry(self.resource_root)
            except Exception:
                self._registry = []
        if not self._registry:
            return None
        from irodori_tts.desktop import base_models

        match = base_models.match_record(base, self._registry)
        if match.base is not None and match.base.checkpoint is not None:
            return match.base.checkpoint, match.base.name
        return None

    @staticmethod
    def _checkpoint_in(path: Path) -> Path | None:
        if path.is_file():
            return path
        for name in ("model.safetensors", "model.safetensors.index.json"):
            candidate = path / name
            if candidate.is_file():
                return candidate
        found = sorted(path.glob("*.safetensors"))
        return found[0] if found else None

    @staticmethod
    def _catalog() -> list[dict]:
        """The desktop's catalog (id, name, repo, architecture) without importing Qt."""
        from irodori_tts.desktop import base_models

        return [
            {
                "id": entry.id,
                "name": entry.name,
                "repo": entry.repo,
                "architecture": dict(entry.architecture),
                "files": list(entry.files),
            }
            for entry in base_models.CATALOG
        ]

    def _from_hub(self, entry: dict) -> Path:
        target = self.cache / "bases" / str(entry["id"])
        checkpoint = self._checkpoint_in(target)
        tokenizer = target / "tokenizer" / "tokenizer.json"
        if checkpoint is not None and tokenizer.is_file():
            return checkpoint
        try:
            from huggingface_hub import snapshot_download
        except ImportError as exc:
            raise RunError(
                "huggingface_hub is not installed on this server, so the base model cannot be "
                "downloaded; pass --base-map instead"
            ) from exc
        snapshot_download(
            repo_id=entry["repo"],
            local_dir=str(target),
            allow_patterns=["model.safetensors", "tokenizer/*", "NOTICE", "*.json"],
        )
        checkpoint = self._checkpoint_in(target)
        if checkpoint is None:
            raise RunError(f"the download of {entry['repo']} produced no checkpoint")
        return checkpoint


# ----- checkpoints -----


def complete_checkpoint(path: Path) -> bool:
    """A published LoRA checkpoint: its marker and its weights (the desktop's own rule)."""
    if not path.is_dir() or path.name.startswith("."):
        return False
    marker = read_json(path / "complete.json", {})
    if not isinstance(marker, dict) or not marker:
        return False
    files = marker.get("files") if isinstance(marker.get("files"), dict) else {}
    for name, size in files.items():
        target = path / name
        if name == "trainer_state.pt":
            # The optimizer state is optional once training stopped; the adapter is not.
            if target.is_file() and int(size) and target.stat().st_size != int(size):
                return False
            continue
        if not target.is_file():
            return False
        if int(size) and target.stat().st_size != int(size):
            return False
    return (path / "adapter_config.json").is_file() and (
        (path / "adapter_model.safetensors").is_file() or (path / "adapter_model.bin").is_file()
    )


def latest_checkpoint(output: Path) -> tuple[Path | None, int]:
    """The newest published checkpoint and its step."""
    best: tuple[int, bool, Path] | None = None
    for path in output.glob("*"):
        if not complete_checkpoint(path):
            continue
        marker = read_json(path / "complete.json", {})
        step = marker.get("step") if isinstance(marker, dict) else None
        if not isinstance(step, int):
            match = CHECKPOINT_PATTERN.match(path.name)
            step = int(match[1]) if match else -1
        candidate = (step, path.name == "checkpoint_final", path)
        if best is None or candidate[:2] > best[:2]:
            best = candidate
    return (best[2], best[0]) if best else (None, 0)


def zip_checkpoint(checkpoint: Path, destination: Path) -> None:
    """The adapter as a zip the desktop unpacks into a checkpoint folder it can read.

    The optimizer state (trainer_state.pt) stays behind: continuing a cloud run happens on
    this server, and shipping hundreds of megabytes of Adam state over the wire would make
    every download slower for nothing."""
    marker = read_json(checkpoint / "complete.json", {})
    files = marker.get("files") if isinstance(marker, dict) else None
    if isinstance(files, dict) and files:
        names = [name for name in files if name != "trainer_state.pt"]
    else:
        names = [
            str(path.relative_to(checkpoint)).replace("\\", "/")
            for path in checkpoint.rglob("*")
            if path.is_file() and path.name != "trainer_state.pt"
        ]
    with zipfile.ZipFile(destination, "w", zipfile.ZIP_DEFLATED) as archive:
        for name in names:
            path = checkpoint / name
            if path.is_file():
                archive.write(path, name)


# ----- training -----


def train_config(run_config: dict, base_checkpoint: Path) -> dict:
    """The run's config with the model section taken from the checkpoint it trains on, the
    same way the desktop builds a local run."""
    from dataclasses import fields

    from safetensors import safe_open

    from irodori_tts.config import ModelConfig

    config = json.loads(json.dumps(run_config))
    with safe_open(str(base_checkpoint), framework="np") as stream:
        published = json.loads(stream.metadata()["config_json"])
    names = {item.name for item in fields(ModelConfig)}
    config["model"] = {key: value for key, value in published.items() if key in names}
    return config


def run_training(
    *,
    folder: Path,
    config: dict,
    base_checkpoint: Path,
    manifest: Path,
    emit,
    stop_file: Path,
    resume_checkpoint: Path | None = None,
) -> dict:
    """Run the upstream trainer as its own process, mirroring its progress lines."""
    import yaml

    output = folder / "output"
    output.mkdir(parents=True, exist_ok=True)
    trainer_config = folder / "trainer_config.yaml"
    trainer_config.write_text(yaml.safe_dump(config, allow_unicode=True), encoding="utf-8")
    command = [
        sys.executable,
        str(upstream_file("train.py")),
        "--config",
        str(trainer_config),
        "--manifest",
        str(manifest),
        "--output-dir",
        str(output),
        "--device",
        "cuda",
        "--stop-file",
        str(stop_file),
    ]
    if resume_checkpoint is not None:
        command += ["--resume", str(resume_checkpoint)]
    else:
        command += ["--init-checkpoint", str(base_checkpoint)]
    total = int((config.get("train") or {}).get("max_steps") or 0)
    emit("running", step=0, total=total, message="starting training on the cloud GPU")
    env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
    started = time.monotonic()
    step_seen = 0
    noisy = 0
    # The last exception line names what actually broke (a missing package, a bad config);
    # without it the desktop can only say "code 1" and the log lives on the server.
    reason = ""
    with (folder / "trainer.log").open("w", encoding="utf-8", errors="replace") as log:
        process = subprocess.Popen(
            command,
            cwd=str(_REPO),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            env=env,
        )
        assert process.stdout is not None
        for line in process.stdout:
            log.write(line)
            log.flush()
            stripped = line.strip()
            if stripped and (
                "Error" in stripped
                or stripped.startswith(("Traceback (most recent call last)", "ValueError", "RuntimeError"))
            ):
                # Only the final line of a traceback survives, so it stays readable.
                reason = stripped[:300]
            match = _STEP_LINE.search(line)
            if match:
                step = int(match[1])
                if step != step_seen:
                    step_seen = step
                    try:
                        loss = float(match[2])
                    except ValueError:
                        loss = None
                    emit("progress", step=step, total=total,
                         **({"loss": loss} if loss is not None else {}))
            elif ("Traceback" in line or "error" in line.lower()) and noisy < 20:
                # Keep the log as the record, and surface the first errors in the job.
                noisy += 1
                emit("stage", message=stripped[:300])
        code = process.wait()
    if code != 0:
        detail = f": {reason}" if reason else "; see the job log"
        raise RunError(f"the trainer ended with code {code}{detail}")
    checkpoint, step = latest_checkpoint(output)
    if checkpoint is None:
        raise RunError("training produced no complete checkpoint")
    return {
        "checkpoint": checkpoint,
        "step": step,
        "total": total,
        "training_seconds": round(time.monotonic() - started, 1),
    }


# ----- generation -----


def codec_repo() -> str:
    try:
        from irodori_tts.desktop.resources import CODEC_REPO

        return CODEC_REPO
    except Exception:
        return DEFAULT_CODEC_REPO


def adapter_folder(folder: Path) -> Path | None:
    """The LoRA adapter uploaded with a generation job, unpacked from its zip."""
    for path in sorted((folder / "input" / "adapter").glob("*.zip")):
        target = folder / "adapter"
        if target.exists():
            shutil.rmtree(target, ignore_errors=True)
        target.mkdir(parents=True)
        with zipfile.ZipFile(path) as archive:
            for member in archive.infolist():
                name = member.filename.replace("\\", "/")
                if name.startswith("/") or ".." in Path(name).parts or member.is_dir():
                    continue
                destination = target / name
                destination.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(member) as source, destination.open("wb") as sink:
                    shutil.copyfileobj(source, sink)
        return target
    return None


def reference_paths(folder: Path, request: dict) -> list[str]:
    """The uploaded references, in the order the client named them."""
    found = []
    for name in request.get("ref_wavs") or []:
        candidate = folder / "input" / "refs" / Path(str(name)).name
        if candidate.is_file():
            found.append(str(candidate))
    return found


def sampling_request(request: dict, folder: Path) -> tuple[dict, Path | None]:
    """The request as the runtime reads it: uploaded files resolved, local paths dropped."""
    payload = dict(request)
    refs = reference_paths(folder, request)
    payload["ref_wavs"] = refs or None
    payload["no_ref"] = not refs
    payload.pop("lora_adapter", None)
    adapter = adapter_folder(folder)
    if adapter is not None:
        payload["lora_adapter"] = str(adapter)
    for key in ("num_candidates", "num_steps", "seed", "seconds", "duration_scale",
                "cfg_scale_text", "cfg_scale_caption", "cfg_scale_speaker",
                "speaker_kv_scale", "trim_tail", "max_ref_seconds", "caption"):
        if payload.get(key) is None:
            payload.pop(key, None)
    return payload, adapter


def run_generation(
    *,
    folder: Path,
    request: dict,
    base_checkpoint: Path,
    emit,
    watermark: bool = False,
) -> tuple[object, dict]:
    """Synthesize one clip; returns the runtime's result and the record to publish."""
    import torch

    from irodori_tts.inference_runtime import InferenceRuntime, RuntimeKey, SamplingRequest

    payload, adapter = sampling_request(request, folder)
    sampling = SamplingRequest(**payload)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    precision = "bf16" if device == "cuda" and torch.cuda.is_bf16_supported() else "fp32"
    key = RuntimeKey(
        checkpoint=str(base_checkpoint),
        model_device=device,
        model_precision=precision,
        codec_repo=codec_repo(),
        codec_device=device,
        codec_precision="fp32",
    )
    emit("stage", message="loading the voice model")
    runtime = InferenceRuntime.from_key(key)
    try:
        if watermark and not getattr(runtime, "watermarker", None):
            emit("stage", message="the watermark package is absent; this clip carries no mark")

        def report_step(current, total):
            emit("progress", step=current, total=total)

        emit("stage", message=f"sampling {sampling.num_steps or 40} steps")
        result = runtime.synthesize(sampling, step_callback=report_step)
        record = {
            "request": {key_: value for key_, value in request.items() if key_ != "ref_wavs"},
            "sample_rate": result.sample_rate,
            "seed": result.used_seed,
            "duration": round(result.audio.shape[-1] / result.sample_rate, 3),
            "candidates": [
                "audio.wav" if index == 0 else f"audio_{index + 1}.wav"
                for index in range(len(result.audios) or 1)
            ],
            "adapter": bool(adapter),
            "timings": [[name, round(float(value), 3)] for name, value in result.stage_timings],
        }
        return result, record
    finally:
        runtime.unload()


def save_audio(result, destination: Path) -> list[Path]:
    """Write every candidate of a sampling result; returns the files written."""
    from irodori_tts.inference_runtime import save_wav

    audios = list(getattr(result, "audios", []) or [])
    if not audios:
        audios = [result.audio]
    written = []
    for index, audio in enumerate(audios):
        target = destination if index == 0 else destination.with_name(
            f"audio_{index + 1}{destination.suffix}"
        )
        save_wav(target, audio, result.sample_rate)
        written.append(target)
    return written
