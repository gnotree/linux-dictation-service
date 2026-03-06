#!/usr/bin/env python3
import os
import sys
import time
import socket
import queue
import shutil
import threading
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import sounddevice as sd
import torch
import whisper
from scipy.io.wavfile import write as wav_write
from PyQt6.QtCore import QTimer, Qt
from PyQt6.QtGui import QColor, QPainter, QPen
from PyQt6.QtWidgets import QApplication, QWidget

HOME = Path.home()
SOCKET_PATH = str(HOME / ".whisper_dictation.sock")
WORKDIR = Path("/mnt/OfanimS34L/SILICON-SERAPHIM/dev-repos/whisper")

MODEL_NAME = os.environ.get("WHISPER_MODEL", "small.en")
LANGUAGE = os.environ.get("WHISPER_LANGUAGE", "English")
SAMPLE_RATE = 16000
CHANNELS = 1
SILENCE_SECONDS = 15.0
SILENCE_THRESHOLD = 0.008
POST_STOP_OVERLAY_MS = 1200
KEY_DELAY_MS = "5"
TOGGLE_DEBOUNCE_SECONDS = 0.45


def log(msg: str) -> None:
    print(f"[whisper-dictation] {msg}", flush=True)


def play_system_sound(kind: str) -> None:
    sound_ids = {
        "start": ["complete", "message", "bell"],
        "stop": ["service-logout", "dialog-information", "bell"],
    }
    for sound_id in sound_ids.get(kind, ["complete", "bell"]):
        for cmd in (
            ["canberra-gtk-play", "-i", sound_id],
            ["canberra-gtk-play", "--id", sound_id],
        ):
            if shutil.which(cmd[0]):
                try:
                    subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                    return
                except Exception:
                    pass

    for path in (
        "/usr/share/sounds/freedesktop/stereo/complete.oga",
        "/usr/share/sounds/freedesktop/stereo/bell.oga",
        "/usr/share/sounds/freedesktop/stereo/dialog-information.oga",
        "/usr/share/sounds/freedesktop/stereo/service-login.oga",
        "/usr/share/sounds/freedesktop/stereo/service-logout.oga",
    ):
        if os.path.exists(path):
            for player in ("paplay", "pw-play", "ffplay"):
                exe = shutil.which(player)
                if not exe:
                    continue
                try:
                    if player == "ffplay":
                        subprocess.Popen([exe, "-nodisp", "-autoexit", "-loglevel", "quiet", path],
                                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                    else:
                        subprocess.Popen([exe, path], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                    return
                except Exception:
                    pass


class Overlay(QWidget):
    def __init__(self) -> None:
        super().__init__()
        self.state = "idle"
        self.resize(96, 96)
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.hide()

    def set_state(self, state: str) -> None:
        self.state = state
        screen = QApplication.primaryScreen()
        if screen is not None:
            geo = screen.availableGeometry()
            x = geo.x() + (geo.width() - self.width()) // 2
            y = geo.y() + int(geo.height() * 0.12)
            self.move(x, y)
        self.show()
        self.raise_()
        self.activateWindow()
        self.update()

    def hide_overlay(self) -> None:
        self.hide()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        if self.state == "listening":
            fill = QColor(140, 80, 255, 220)
            pen = QColor(230, 210, 255, 255)
        elif self.state == "stopped":
            fill = QColor(255, 255, 255, 150)
            pen = QColor(255, 255, 255, 220)
        else:
            fill = QColor(0, 0, 0, 0)
            pen = QColor(0, 0, 0, 0)

        painter.setPen(QPen(pen, 3))
        painter.setBrush(fill)
        painter.drawEllipse(8, 8, self.width() - 16, self.height() - 16)

        painter.setBrush(QColor(255, 255, 255, 245))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawRoundedRect(40, 24, 16, 34, 8, 8)
        painter.drawEllipse(34, 16, 28, 22)
        painter.drawRoundedRect(34, 56, 28, 6, 3, 3)
        painter.drawRect(46, 62, 4, 12)
        painter.drawRoundedRect(38, 72, 20, 4, 2, 2)


class DictationDaemon:
    def __init__(self, app: QApplication) -> None:
        self.app = app
        self.overlay = Overlay()
        self.overlay_timer = QTimer()
        self.overlay_timer.setSingleShot(True)
        self.overlay_timer.timeout.connect(self.overlay.hide_overlay)

        self.command_q = queue.Queue()
        self.audio_q = queue.Queue()
        self.audio_chunks = []
        self.recording = False
        self.stop_event = threading.Event()
        self.stream = None
        self.worker_thread = None
        self.last_audio_time = 0.0
        self.last_toggle_ts = 0.0

        self.command_timer = QTimer()
        self.command_timer.timeout.connect(self.process_commands)
        self.command_timer.start(50)

        self.model = self.load_model()
        self.start_socket()

    def load_model(self):
        if torch.cuda.is_available():
            try:
                model = whisper.load_model(MODEL_NAME, device="cuda")
                log(f"loaded model {MODEL_NAME} on cuda")
                return model
            except Exception as e:
                log(f"cuda model load failed; fallback to cpu; error={e}")
                try:
                    torch.cuda.empty_cache()
                except Exception:
                    pass

        model = whisper.load_model(MODEL_NAME, device="cpu")
        log(f"loaded model {MODEL_NAME} on cpu")
        return model

    def process_commands(self) -> None:
        while True:
            try:
                cmd = self.command_q.get_nowait()
            except queue.Empty:
                break

            if cmd == "toggle":
                self.toggle()
            elif cmd == "stop":
                self.stop_recording(transcribe=True)
            elif cmd == "quit":
                self.stop_recording(transcribe=False)
                self.app.quit()

    def audio_callback(self, indata, frames, time_info, status) -> None:
        if status:
            log(f"audio status: {status}")
        if not self.recording:
            return
        chunk = np.copy(indata[:, 0]).astype(np.float32)
        self.audio_q.put(chunk)

    def start_recording(self) -> None:
        if self.recording:
            log("start ignored; already recording")
            return

        log("start_recording")
        self.recording = True
        self.stop_event.clear()
        self.audio_chunks = []

        while not self.audio_q.empty():
            try:
                self.audio_q.get_nowait()
            except queue.Empty:
                break

        self.last_audio_time = time.monotonic()
        self.overlay_timer.stop()
        self.overlay.set_state("listening")
        play_system_sound("start")

        self.stream = sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=CHANNELS,
            dtype="float32",
            callback=self.audio_callback,
        )
        self.stream.start()

        self.worker_thread = threading.Thread(target=self.record_loop, daemon=True)
        self.worker_thread.start()

    def stop_recording(self, transcribe: bool = True) -> None:
        if not self.recording:
            log("stop ignored; not recording")
            return

        log("stop_recording")
        self.recording = False
        self.stop_event.set()

        try:
            if self.stream is not None:
                self.stream.stop()
                self.stream.close()
        except Exception as e:
            log(f"stream close warning: {e}")
        finally:
            self.stream = None

        self.overlay.set_state("stopped")
        self.overlay_timer.start(POST_STOP_OVERLAY_MS)
        play_system_sound("stop")

        if not transcribe:
            return

        if not self.audio_chunks:
            log("no audio chunks captured")
            return

        audio = np.concatenate(self.audio_chunks)
        threading.Thread(target=self.transcribe_and_type, args=(audio,), daemon=True).start()

    def toggle(self) -> None:
        now = time.monotonic()
        if now - self.last_toggle_ts < TOGGLE_DEBOUNCE_SECONDS:
            log("toggle ignored because of debounce")
            return
        self.last_toggle_ts = now

        if self.recording:
            self.stop_recording(transcribe=True)
        else:
            self.start_recording()

    def record_loop(self) -> None:
        log("record loop started")
        while self.recording and not self.stop_event.is_set():
            try:
                chunk = self.audio_q.get(timeout=0.25)
            except queue.Empty:
                if time.monotonic() - self.last_audio_time >= SILENCE_SECONDS:
                    log("silence timeout reached")
                    self.command_q.put("stop")
                    break
                continue

            self.audio_chunks.append(chunk)

            if chunk.size:
                rms = float(np.sqrt(np.mean(np.square(chunk))))
                if rms >= SILENCE_THRESHOLD:
                    self.last_audio_time = time.monotonic()

            if time.monotonic() - self.last_audio_time >= SILENCE_SECONDS:
                log("silence timeout reached")
                self.command_q.put("stop")
                break

        log("record loop ended")

    def transcribe_and_type(self, audio: np.ndarray) -> None:
        try:
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False, dir=str(WORKDIR)) as tmp:
                wav_path = tmp.name

            wav_write(wav_path, SAMPLE_RATE, np.clip(audio, -1.0, 1.0))
            log(f"transcribing {wav_path}")

            use_fp16 = bool(
                torch.cuda.is_available()
                and getattr(self.model, "device", None)
                and self.model.device.type == "cuda"
            )

            result = self.model.transcribe(
                wav_path,
                language=LANGUAGE,
                fp16=use_fp16,
                task="transcribe",
            )
            text = (result.get("text") or "").strip()
            if not text:
                log("empty transcription")
                return

            log(f"transcribed text={text!r}")
            subprocess.run(
                ["ydotool", "type", "--key-delay", KEY_DELAY_MS, text],
                check=True,
            )
            log("typed with ydotool")
        except Exception as e:
            log(f"transcribe/type failed: {e}")
        finally:
            try:
                if "wav_path" in locals() and os.path.exists(wav_path):
                    os.unlink(wav_path)
            except Exception:
                pass

    def socket_server(self) -> None:
        try:
            if os.path.exists(SOCKET_PATH):
                os.unlink(SOCKET_PATH)

            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as server:
                server.bind(SOCKET_PATH)
                os.chmod(SOCKET_PATH, 0o600)
                server.listen(8)
                log(f"listening on {SOCKET_PATH}")

                while True:
                    conn, _ = server.accept()
                    with conn:
                        data = conn.recv(64).decode("utf-8", "ignore").strip()
                        if not data:
                            continue
                        log(f"socket data={data!r}")
                        self.command_q.put(data)
        except Exception as e:
            log(f"socket server failed: {e}")
            raise
        finally:
            try:
                if os.path.exists(SOCKET_PATH):
                    os.unlink(SOCKET_PATH)
            except Exception:
                pass

    def start_socket(self) -> None:
        threading.Thread(target=self.socket_server, daemon=True).start()


def send_command(cmd: str) -> int:
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
        client.connect(SOCKET_PATH)
        client.sendall(cmd.encode("utf-8"))
    return 0


def main() -> int:
    mode = sys.argv[1] if len(sys.argv) > 1 else "daemon"

    if mode in {"toggle", "stop", "quit"}:
        return send_command(mode)

    if mode != "daemon":
        print(f"usage: {sys.argv[0]} [daemon|toggle|stop|quit]", file=sys.stderr)
        return 2

    app = QApplication(sys.argv)
    daemon = DictationDaemon(app)
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
