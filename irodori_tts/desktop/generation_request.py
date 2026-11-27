"""Generation requests and task payloads, built the same way for the Generate page and the
local API. Pure functions of plain settings: no widgets are read here."""

from __future__ import annotations

from pathlib import Path

from irodori_tts.desktop.messages import BusinessError, t

from . import base_models, model_files
from .batch_input import TEXT_LIMIT

# A voice's generation settings, as the Generate page saves them, and what an unset one is.
NUMBER_DEFAULTS = {
    "steps": 40,
    "seed": -1,
    "num_candidates": 1,
    "seconds": 0.0,
    "duration_scale": 1.0,
    "cfg_text": 3.0,
    "cfg_caption": 3.0,
    "cfg_speaker": 5.0,
    # 1 leaves the reference voice as the model hears it; above 1 pulls the speech toward it.
    "speaker_strength": 1.0,
}


def check_text(text: str) -> str:
    """The text to generate, stripped; it must be there and fit one generation."""
    text = text.strip()
    if not text:
        raise BusinessError(t("generation_page.enter_japanese_text_to_read"))
    if len(text) > TEXT_LIMIT:
        raise BusinessError(t("generation_page.maximum_5000_characters_per_generation"))
    return text


def resolve_base(voice: dict | None, bases: list, chosen: str | None) -> str | None:
    """The id of the base a voice speaks with, None when it is not installed. A trained voice
    runs on the base it matches; the default voice on the chosen base, else the first one."""
    if voice:
        return voice.get("base_id")
    installed = next((base for base in bases if base.id == chosen), None)
    installed = installed or (bases[0] if bases else None)
    return installed.id if installed else None


def resolve_model(
    wanted: str | None, bases: list, base_id: str | None, memory_gb: int | None = None
) -> str | None:
    """The variant the settings choose, when the voice's base has it installed; None is the
    base's standard checkpoint. A base installed with variants only uses one of them. On a
    card of memory_gb the chosen checkpoint does not fit, the installed low video memory
    variant takes its place when that one fits."""
    base = next((base for base in bases if base.id == base_id), None)
    if base is None:
        return None
    model = base_models.generation_model(wanted, base.variants, base.has_standard)
    low = model_files.LOW_VRAM
    if (
        model != low
        and low in base.variants
        and not model_files.checkpoint_fits(base.id, model, memory_gb)
        and model_files.checkpoint_fits(base.id, low, memory_gb)
    ):
        return low
    return model


def fast_steps(bases: list, base_id: str | None, default: int) -> int:
    base = next((base for base in bases if base.id == base_id), None)
    entry = base.catalog if base else None
    variant = entry.variant(model_files.FAST) if entry else None
    return variant.steps if variant and variant.steps else default


def check_ready(speech_ready: bool, voice: dict | None, *, cloud: bool = False) -> None:
    """Refuse a generation the installed models cannot make.

    A cloud-backed generation is made by a machine that keeps its own base models, so a voice
    whose base is not installed here can still speak there."""
    if not speech_ready:
        raise BusinessError(t("models.speech_needed"))
    if voice and voice.get("base_id") is None and not cloud:
        raise BusinessError(voice["base_problem"])


def number(value, default):
    """A setting that is a plain number; anything else takes the default."""
    ok = isinstance(value, int | float) and not isinstance(value, bool)
    return value if ok else default


def build_request(
    settings: dict,
    *,
    text: str,
    voice: dict | None,
    model: str | None,
    steps_when_fast: int,
) -> dict:
    """The generation request for these settings (the page's saved-parameter shape). `text`
    is already checked, or empty for a batch, whose items bring their own."""
    references = [
        item["path"] if isinstance(item, dict) else item for item in settings.get("references", [])
    ]
    if any(not Path(path).is_file() for path in references):
        raise BusinessError(t("generation_page.remove_missing_references"))
    values = {
        name: number(settings.get(name), default) for name, default in NUMBER_DEFAULTS.items()
    }
    fast = model == model_files.FAST
    caption = settings.get("caption")
    caption = caption.strip() if isinstance(caption, str) else ""
    # 1 means off; it is then left out so the runtime skips the scaling entirely.
    strength = values["speaker_strength"]
    return {
        "text": text,
        "caption": caption or None,
        "ref_wavs": references or None,
        "no_ref": not references,
        "num_steps": steps_when_fast if fast else values["steps"],
        "num_candidates": values["num_candidates"],
        "seed": values["seed"] if values["seed"] >= 0 else None,
        "seconds": values["seconds"] or None,
        "duration_scale": values["duration_scale"],
        "cfg_scale_text": values["cfg_text"],
        "cfg_scale_caption": values["cfg_caption"],
        "cfg_scale_speaker": values["cfg_speaker"],
        "speaker_kv_scale": strength if strength > 1 and not fast else None,
        "trim_tail": settings.get("trim_tail", True) is not False,
        "lora_adapter": voice["adapter"] if voice else None,
    }


def task_payload(
    kind: str,
    request: dict,
    *,
    voice_id: str | None,
    voice_name: str,
    base: str | None,
    model: str | None,
    output: Path,
    batch: str | None = None,
    items: list | None = None,
) -> dict:
    """The payload TaskManager starts a `generate` or `batch` task with."""
    payload = {
        "kind": kind,
        "request": request,
        "voice": voice_name,
        "voice_id": voice_id,
        "base": base,
        "model": model,
        "output": str(output),
    }
    if kind == "batch":
        payload.update(batch=batch, items=items)
    return payload


def voice_label(voice: dict | None) -> str:
    return voice["name"] if voice else str(t("generation_page.default_voice"))
