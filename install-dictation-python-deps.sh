#!/usr/bin/env bash
set -euo pipefail

source "$HOME/venvs/whisper/bin/activate"
python -m pip install --upgrade pip
python -m pip install sounddevice scipy numpy PyQt6
python -m pip show sounddevice PyQt6 scipy numpy
