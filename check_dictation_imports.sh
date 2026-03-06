#!/usr/bin/env bash
set -euo pipefail

source "$HOME/venvs/whisper/bin/activate"

python - <<'PY'
mods = ["sounddevice", "scipy", "numpy", "PyQt6"]
for mod in mods:
    __import__(mod)
    print(f"{mod} OK")
PY
