#!/usr/bin/env bash
set -euo pipefail

source ~/venvs/whisper/bin/activate
cd /mnt/OfanimS34L/SILICON-SERAPHIM/dev-repos/whisper

python - <<'PY'
import torch
print("torch:", torch.__version__)
print("cuda available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("gpu:", torch.cuda.get_device_name(0))
    print("cuda version:", torch.version.cuda)
PY
