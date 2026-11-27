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
    ("peft", "peft"),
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
        print(f"{'bf16 supported':<42} {torch.cuda.is_bf16_supported()}")
        if not torch.cuda.is_bf16_supported():
            # The trainer falls back to fp32 by itself; say so before it surprises someone.
            print("  note: bf16 is unavailable here; training will run in fp32 (slower,")
            print("        and roughly twice the memory). Use batch size 1.")
sys.exit(1 if failed else 0)
PY
FAILED=$((FAILED + $?))

echo "──────────────────────────────────────────────────────────────"
if [[ $FAILED -eq 0 ]]; then
  echo "Everything needed is present. Start the backend with:"
  echo "  bash scripts/cloudstudio_start.sh"
else
  echo "Install the missing pieces first:"
  echo "  python -m pip install -e \".[cloud]\""
  echo "On a GPU template, torch usually comes with the image; if it is missing, install a"
  echo "CUDA build that matches the driver: https://pytorch.org/get-started/locally/"
fi
exit $FAILED
