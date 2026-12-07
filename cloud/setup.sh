#!/usr/bin/env bash
# Cloud setup for "ML, Line by Line". Idempotent: safe to run at the start of every routine run.
# - .venv with NumPy, Kokoro (ONNX build), soundfile, Playwright
# - Kokoro v1.0 weights from GitHub releases (HuggingFace is blocked by the cloud network policy)
# - models/kokoro-v1.0-dur.onnx: the same model with its per-phoneme durations exposed as "duration",
#   so kokoro-onnx create_timed() gives exact word timings for cloud/tts.py (no Whisper needed)
set -euo pipefail
cd "$(dirname "$0")/.."

PY=${PYTHON:-python3}
[ -x .venv/bin/python ] || "$PY" -m venv .venv
# Pin Python Playwright to the version whose Chromium is pre-installed in /opt/pw-browsers
# (the cloud cannot download browsers); fall back to any version + executable_path if unknown.
PW=$(cd /tmp && node -e "console.log(require('playwright/package.json').version)" 2>/dev/null || true)
.venv/bin/pip install -q --disable-pip-version-check numpy pillow "kokoro-onnx>=0.6" soundfile onnx "playwright${PW:+==$PW}"
[ -f requirements.txt ] && .venv/bin/pip install -q --disable-pip-version-check -r requirements.txt || true

mkdir -p models
REL=https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0
for f in kokoro-v1.0.onnx voices-v1.0.bin; do
  [ -s "models/$f" ] || curl -fsSL --retry 4 -o "models/$f" "$REL/$f"
done

[ -s models/kokoro-v1.0-dur.onnx ] || .venv/bin/python -I cloud/make_dur_model.py models/kokoro-v1.0.onnx models/kokoro-v1.0-dur.onnx

# engine/voice.py looks for the model in ~/.cache/kokoro
mkdir -p ~/.cache
[ -e ~/.cache/kokoro ] || ln -s "$PWD/models" ~/.cache/kokoro

command -v ffmpeg >/dev/null && command -v ffprobe >/dev/null || { echo "ffmpeg missing"; exit 1; }
echo "cloud setup ok"
