#!/usr/bin/env bash
# Check that a CloudStudio workspace can run the cloud backend, and report what is missing.
#
#   bash scripts/cloudstudio_check.sh
#
# Separate from the start script so a failed setup is diagnosed in one screen rather than as
# a traceback from inside a training job.
set -uo pipefail
cd "$(dirname "$0")/.."
PYTHON="${PYTHON:-python3}"
FAILED=0

say()   { printf '%-42s %s\n' "$1" "$2"; }
ok()    { say "$1" "ok"; }
bad()   { say "$1" "MISSING"; FAILED=1; }

echo "Irodori TTS — CloudStudio environment"
echo "──────────────────────────────────────────────────────────────"
say "python" "$("$PYTHON" -V 2>&1)"
say "workspace" "$(pwd)"

"$PYTHON" - <<'PY'
import importlib.util, sys

checks = [
    ("torch", "torch"),
    ("torchaudio", "torchaudio"),
    ("transformers", "transformers"),
    ("peft (trainer)", "peft"),
    ("torchdata (trainer)", "torchdata"),
    ("safetensors", "safetensors"),
    ("soundfile", "soundfile"),
    ("huggingface_hub", "huggingface_hub"),
    ("fastapi (cloud extra)", "fastapi"),
    ("python-multipart (cloud extra)", "multipart"),
    ("uvicorn (cloud extra)", "uvicorn"),
]
failed = 0
for label, module in checks:
    found = importlib.util.find_spec(module) is not None
    print(f"{label:<42} {'ok' if found else 'MISSING'}")
    failed += 0 if found else 1

if importlib.util.find_spec("torch") is not None:
    import torch
    print(f"{'cuda available':<42} {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        major, minor = torch.cuda.get_device_capability(0)
        total = torch.cuda.get_device_properties(0).total_memory / 1024**3
        print(f"{'gpu':<42} {name}")
        print(f"{'vram':<42} {total:.1f} GiB")
        print(f"{'compute capability':<42} {major}.{minor}")
        # is_bf16_supported() answers "can a bfloat16 tensor be created", which since torch 2.x
        # includes *emulation*: on a card without native support (compute capability < 8.0,
        # such as T4) it still returns True because a bf16 tensor can be allocated. That is
        # not the same as fast bf16 arithmetic, and the trainer asks this same question with
        # the default, so it will not fall back either. Report the hardware truth and warn.
        native = major >= 8
        api = torch.cuda.is_bf16_supported()
        label = "yes" if native else f"emulated only (no native bf16; API says {api})"
        print(f"{'bf16':<42} {label}")
        if not native:
            print("  note: this GPU has no native bf16 (compute capability < 8.0). Training")
            print("        will NOT fall back to fp32 — torch reports bf16 as available")
            print("        through emulation, and the trainer asks it that way. Expect it to")
            print("        be slower than on an Ampere card; use batch size 1. A device with")
            print("        compute capability 8.0 or newer (A10/V100*/L40/A800) runs bf16 natively.")
            print("        *V100 is 7.0 and also emulates: prefer A10 or newer.")
        if total < 16:
            print(f"  note: {total:.1f} GiB. v4.1-small needs about 4 GiB fixed plus ~1 GiB per")
            print("        recording in a batch; v4-large needs 13.5 GiB and will not fit.")
sys.exit(1 if failed else 0)
PY
FAILED=$((FAILED + $?))

echo "──────────────────────────────────────────────────────────────"
if [[ $FAILED -eq 0 ]]; then
  echo "Everything needed is present. Start the backend with:"
  echo "  bash scripts/cloudstudio_start.sh"
else
  echo "Install only what is missing — do not run 'pip install -e \".[cloud]\"' on a GPU"
  echo "template: the project's dependencies pin torch>=2.10, so pip would fetch the CPU"
  echo "build from PyPI and replace the CUDA build the image ships with."
  echo
  echo "  # the web layer only (the start script also does this by itself):"
  echo "  python -m pip install \"fastapi>=0.110\" \"python-multipart>=0.0.9\" \"uvicorn>=0.29\""
  echo
  echo "  # for training, LoRA needs peft; the rest carries the trainer:"
  echo "  python -m pip install \"peft>=0.18.0\" dacvae datasets pyyaml torchdata wandb"
  echo
  echo "  # if torch itself is missing, install a CUDA build matching the driver first,"
  echo "  # then everything else without letting pip touch torch:"
  echo "  #   https://pytorch.org/get-started/locally/"
  echo "  #   python -m pip install -e \".[cloud]\" --no-deps"
  echo "  #   python -m pip install dacvae datasets huggingface-hub peft pyyaml \\"
  echo "  #       safetensors soundfile sentencepiece tqdm torchdata transformers"
fi
exit $FAILED
