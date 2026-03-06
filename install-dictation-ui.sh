#!/usr/bin/env bash
set -euo pipefail

source ~/venvs/whisper/bin/activate

pip install PyQt6 sounddevice numpy
sudo dnf install pulseaudio-utils
