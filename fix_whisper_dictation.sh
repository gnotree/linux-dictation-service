#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="/mnt/OfanimS34L/SILICON-SERAPHIM/dev-repos/whisper"
VENV_DIR="$HOME/venvs/whisper"

mkdir -p "$REPO_DIR"

cat > "$REPO_DIR/whisper_dictation_daemon.py" <<'PY'
#!/usr/bin/env python3
import os
import sys
import math
import wave
import queue
import time
import socket
import struct
import threading
import tempfile
import subprocess
from pathlib import Path

import numpy as np
import sounddevice as sd
import scipy.io.wavfile as wavfile
import whisper

from PyQt6.QtCore import Qt, QTimer, QRect
from PyQt6.QtGui import QColor, QPainter, QBrush, QPen
from PyQt6.QtWidgets import QApplication, QWidget


SOCKET_PATH = str(Path.home() / ".whisper_dictation.sock")
WORKDIR = Path("/mnt/OfanimS34L/SILICON-SERAPHIM/dev-repos/whisper")
MODEL_NAME = "medium.en"
SAMPLE_RATE = 16000
CHANNELS = 1
DTYPE = "int16"
BLOCKSIZE = 1024
SILENCE_SECONDS = 15
SILENCE_THRESHOLD = 220
POST_STOP_OVERLAY_MS = 2500


def play_chime(freq=880.0, duration=0.10, volume=0.20):
    WORKDIR.mkdir(parents=True, exist_ok=True)
    wav_path = WORKDIR / "dictation_chime.wav"

    sample_count = int(SAMPLE_RATE * duration)
    t = np.arange(sample_count, dtype=np.float32) / SAMPLE_RATE
    fade_len = max(1, int(0.01 * SAMPLE_RATE))
    envelope = np.ones(sample_count, dtype=np.float32)
    envelope[:fade_len] = np.linspace(0.0, 1.0, fade_len, dtype=np.float32)
    envelope[-fade_len:] = np.linspace(1.0, 0.0, fade_len, dtype=np.float32)

    tone = np.sin(2.0 * math.pi * freq * t) * volume * envelope
    audio = np.int16(np.clip(tone, -1.0, 1.0) * 32767)

    wavfile.write(str(wav_path), SAMPLE_RATE, audio)

    for player in (
        ["pw-play", str(wav_path)],
        ["paplay", str(wav_path)],
        ["aplay", str(wav_path)],
        ["ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet", str(wav_path)],
    ):
        try:
            subprocess.Popen(
                player,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            return
        except FileNotFoundError:
            continue


class Overlay(QWidget):
    def __init__(self):
        super().__init__()
        self.state = "idle"

        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setWindowOpacity(1.0)

        screen = QApplication.primaryScreen()
        if screen is not None:
            self.setGeometry(screen.geometry())

        self.hide()

    def set_state(self, state: str):
        self.state = state

        screen = QApplication.primaryScreen()
        if screen is not None:
            self.setGeometry(screen.geometry())

        self.show()
        self.raise_()
        self.activateWindow()
        self.repaint()
        self.update()

    def hide_overlay(self):
        self.hide()

    def paintEvent(self, event):
        del event
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        rect = self.rect()
        cx = rect.center().x()
        cy = rect.center().y()

        radius = 44
        mic_w = 22
        mic_h = 34
        stem_h = 14
        base_w = 34

        if self.state == "listening":
            fill = QColor(128, 0, 255, 235)
            ring = QColor(190, 120, 255, 220)
        elif self.state == "stopped":
            fill = QColor(255, 255, 255, 153)
            ring = QColor(220, 220, 220, 140)
        else:
            return

        painter.setPen(QPen(ring, 4))
        painter.setBrush(QBrush(QColor(20, 20, 20, 70)))
        painter.drawEllipse(cx - radius - 10, cy - radius - 10, (radius + 10) * 2, (radius + 10) * 2)

        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QBrush(fill))

        mic_rect = QRect(cx - mic_w // 2, cy - mic_h // 2 - 8, mic_w, mic_h)
        painter.drawRoundedRect(mic_rect, 10, 10)

        painter.setPen(QPen(fill, 4))
        painter.drawLine(cx, cy + mic_h // 2 - 8, cx, cy + mic_h // 2 - 8 + stem_h)
        painter.drawArc(cx - 18, cy - 2, 36, 28, 0 * 16, 180 * 16)
        painter.drawLine(cx - base_w // 2, cy + mic_h // 2 + stem_h + 3, cx + base_w // 2, cy + mic_h // 2 + stem_h + 3)


class DictationDaemon:
    def __init__(self, app):
        self.app = app
        self.overlay = Overlay()
        self.overlay_timer = QTimer()
        self.overlay_timer.setSingleShot(True)
        self.overlay_timer.timeout.connect(self.overlay.hide_overlay)

        self.audio_q = queue.Queue()
        self.audio_frames = []
        self.recording = False
        self.stop_event = threading.Event()
        self.stream = None
        self.worker_thread = None

        self.model = whisper.load_model(MODEL_NAME)
        print(f"[daemon] loaded model {MODEL_NAME}", flush=True)

    def audio_callback(self, indata, frames, time_info, status):
        del frames, time_info
        if status:
            print(f"[daemon] audio status: {status}", flush=True)
        if self.recording:
            self.audio_q.put(indata.copy())
            self.audio_frames.append(indata.copy())

    def start_recording(self):
        print("[daemon] start_recording()", flush=True)
        if self.recording:
            return

        self.audio_frames = []
        self.stop_event.clear()
        self.recording = True
        self.overlay_timer.stop()
        self.overlay.set_state("listening")
        play_chime(freq=1046, duration=0.08, volume=0.25)

        self.stream = sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=CHANNELS,
            dtype=DTYPE,
            blocksize=BLOCKSIZE,
            callback=self.audio_callback,
        )
        self.stream.start()

        self.worker_thread = threading.Thread(target=self.monitor_silence, daemon=True)
        self.worker_thread.start()

    def stop_recording(self, transcribe=True):
        print(f"[daemon] stop_recording(transcribe={transcribe})", flush=True)
        if not self.recording:
            return

        self.recording = False
        self.stop_event.set()

        try:
            if self.stream is not None:
                self.stream.stop()
                self.stream.close()
        finally:
            self.stream = None

        play_chime(freq=523, duration=0.10, volume=0.25)
        self.overlay.set_state("stopped")
        self.overlay_timer.start(POST_STOP_OVERLAY_MS)

        if transcribe and self.audio_frames:
            threading.Thread(target=self.transcribe_and_type, daemon=True).start()

    def toggle(self):
        print(f"[daemon] toggle called; recording={self.recording}", flush=True)
        if self.recording:
            self.stop_recording(transcribe=True)
        else:
            self.start_recording()

    def monitor_silence(self):
        last_loud = time.monotonic()

        while self.recording and not self.stop_event.is_set():
            try:
                chunk = self.audio_q.get(timeout=0.25)
            except queue.Empty:
                if time.monotonic() - last_loud >= SILENCE_SECONDS:
                    print("[daemon] silence timeout reached", flush=True)
                    self.stop_recording(transcribe=True)
                    return
                continue

            peak = int(np.max(np.abs(chunk))) if chunk.size else 0
            if peak >= SILENCE_THRESHOLD:
                last_loud = time.monotonic()

            if time.monotonic() - last_loud >= SILENCE_SECONDS:
                print("[daemon] silence timeout reached", flush=True)
                self.stop_recording(transcribe=True)
                return

    def transcribe_and_type(self):
        try:
            audio = np.concatenate(self.audio_frames, axis=0)
            if audio.ndim > 1:
                audio = audio[:, 0]

            if audio.size == 0:
                print("[daemon] no audio captured", flush=True)
                return

            with tempfile.NamedTemporaryFile(
                suffix=".wav",
                delete=False,
                dir=str(WORKDIR),
            ) as tmp:
                wav_path = tmp.name

            wavfile.write(wav_path, SAMPLE_RATE, audio)

            print(f"[daemon] transcribing {wav_path}", flush=True)
            result = self.model.transcribe(
                wav_path,
                language="English",
                fp16=True,
            )
            text = (result.get("text") or "").strip()
            print(f"[daemon] transcription={text!r}", flush=True)

            try:
                os.unlink(wav_path)
            except OSError:
                pass

            if not text:
                return

            subprocess.run(
                ["ydotool", "type", "--key-delay", "5", text],
                check=True,
            )
            print("[daemon] typed with ydotool", flush=True)

        except Exception as exc:
            print(f"[daemon] transcribe/type failure: {exc}", flush=True)

    def socket_server(self):
        if os.path.exists(SOCKET_PATH):
            os.unlink(SOCKET_PATH)

        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as server:
            server.bind(SOCKET_PATH)
            os.chmod(SOCKET_PATH, 0o600)
            server.listen(5)
            print(f"[daemon] listening on {SOCKET_PATH}", flush=True)

            while True:
                conn, _ = server.accept()
                with conn:
                    data = conn.recv(1024).decode().strip()
                    print(f"[daemon] socket data={data!r}", flush=True)
                    if data == "toggle":
                        QTimer.singleShot(0, self.toggle)
                    elif data == "stop":
                        QTimer.singleShot(0, lambda: self.stop_recording(transcribe=True))

    def start_socket(self):
        self.server_thread = threading.Thread(target=self.socket_server, daemon=True)
        self.server_thread.start()


def main():
    WORKDIR.mkdir(parents=True, exist_ok=True)
    app = QApplication(sys.argv)
    daemon = DictationDaemon(app)
    daemon.start_socket()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
PY

cat > "$REPO_DIR/whisper_dictation_toggle.py" <<'PY'
#!/usr/bin/env python3
import socket
from pathlib import Path

SOCKET_PATH = str(Path.home() / ".whisper_dictation.sock")

with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
    client.connect(SOCKET_PATH)
    client.sendall(b"toggle")
PY

cat > "$REPO_DIR/install-dictation-python-deps.sh" <<'BASH'
#!/usr/bin/env bash
set -euo pipefail

source "$HOME/venvs/whisper/bin/activate"
python -m pip install --upgrade pip
python -m pip install sounddevice scipy numpy PyQt6
python -m pip show sounddevice PyQt6 scipy numpy
BASH

cat > "$REPO_DIR/check_dictation_imports.sh" <<'BASH'
#!/usr/bin/env bash
set -euo pipefail

source "$HOME/venvs/whisper/bin/activate"

python - <<'PY'
mods = ["sounddevice", "scipy", "numpy", "PyQt6"]
for mod in mods:
    __import__(mod)
    print(f"{mod} OK")
PY
BASH

cat > "$REPO_DIR/start-whisper-dictation-daemon.sh" <<'BASH'
#!/usr/bin/env bash
set -euo pipefail

source "$HOME/venvs/whisper/bin/activate"
cd /mnt/OfanimS34L/SILICON-SERAPHIM/dev-repos/whisper

pkill -f whisper_dictation_daemon.py || true
rm -f "$HOME/.whisper_dictation.sock"

python -u whisper_dictation_daemon.py
BASH

chmod +x \
  "$REPO_DIR/whisper_dictation_daemon.py" \
  "$REPO_DIR/whisper_dictation_toggle.py" \
  "$REPO_DIR/install-dictation-python-deps.sh" \
  "$REPO_DIR/check_dictation_imports.sh" \
  "$REPO_DIR/start-whisper-dictation-daemon.sh"

echo "[+] wrote repaired dictation files into $REPO_DIR"
echo "[+] next:"
echo "    bash $REPO_DIR/check_dictation_imports.sh"
echo "    bash $REPO_DIR/start-whisper-dictation-daemon.sh"
