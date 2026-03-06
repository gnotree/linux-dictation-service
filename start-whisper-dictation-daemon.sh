#!/usr/bin/env bash
set -euo pipefail

source "$HOME/venvs/whisper/bin/activate"
cd /mnt/OfanimS34L/SILICON-SERAPHIM/dev-repos/whisper

pkill -f whisper_dictation_daemon.py || true
rm -f "$HOME/.whisper_dictation.sock"

python -u whisper_dictation_daemon.py
