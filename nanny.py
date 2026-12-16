#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10,<3.13"
# dependencies = ["numpy", "ai-edge-litert", "pyzmq"]
# ///
"""Radionanny: baby CRY detection on an RTSP stream (YAMNet, runs locally) + macOS volume control.

ffmpeg reads the stream and outputs 16 kHz mono PCM (plus small grayscale frames with --motion).
Every 0.5 s the YAMNet model scores the last ~1 s of audio for the AudioSet classes
"Baby cry, infant cry" and "Crying, sobbing".

Crying -> macOS notification + video window volume up.
No crying for --hold-s seconds -> volume back down.
The volume of the ffplay window is changed live via ffmpeg's azmq filter; the system volume is not touched
(unless --system-volume).
"""

from __future__ import annotations

import argparse
import math
import os
import shutil
import socket
import signal
import subprocess
import sys
import threading
import time
import urllib.request
import wave
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

W, H, FPS = 160, 90, 5
SR = 16000
HOP_S = 0.5                   # how often to run the model
YAMNET_SAMPLES = 15600        # 0.975 s, the model input
MODEL_URL = ("https://storage.googleapis.com/download.tensorflow.org/models/tflite/task_library/"
             "audio_classification/android/lite-model_yamnet_classification_tflite_1.tflite")
# settings and the model live in Application Support so the .app can use them too
CONFIG_DIR = Path.home() / "Library" / "Application Support" / "Radionanny"
MODEL_PATH = CONFIG_DIR / "yamnet.tflite"
# AudioSet class indices from yamnet_class_map.csv
CRY_CLASSES = {20: "Baby cry, infant cry", 19: "Crying, sobbing"}
EXTRA_CLASSES = {21: "Whimper", 22: "Wail, moan", 11: "Screaming"}
CLIPS_DIR = CONFIG_DIR / "clips"
CLIP_S = 6            # seconds of audio saved per clip
MAX_CLIPS = 200


# ---------------------------------------------------------------- config

def load_dotenv(path: Path) -> None:
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def save_settings(updates: dict[str, str | None]) -> None:
    """Update keys in CONFIG_DIR/.env (None = delete), keeping everything else."""
    env = CONFIG_DIR / ".env"
    env.parent.mkdir(parents=True, exist_ok=True)
    lines = env.read_text().splitlines() if env.exists() else []
    out, seen = [], set()
    for line in lines:
        k = line.split("=", 1)[0].strip()
        if k in updates:
            seen.add(k)
            if updates[k] is not None:
                out.append(f"{k}={updates[k]}")
        else:
            out.append(line)
    out += [f"{k}={v}" for k, v in updates.items() if k not in seen and v is not None]
    env.write_text("\n".join(out) + "\n")
    env.chmod(0o600)   # contains the camera password
    for k, v in updates.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    # app settings first (the menu edits them), then .env next to the script
    load_dotenv(CONFIG_DIR / ".env")
    load_dotenv(Path(__file__).with_name(".env"))
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--url", default=os.environ.get("NANNY_URL"), help="RTSP URL for viewing (env NANNY_URL)")
    p.add_argument("--detect-url", default=os.environ.get("NANNY_DETECT_URL"),
                   help="RTSP URL for detection, e.g. stream2 (env NANNY_DETECT_URL, default = --url)")
    p.add_argument("--no-view", dest="view", action="store_false", help="no video window")
    p.add_argument("--no-volume", action="store_true", help="do not touch the system volume")
    p.add_argument("--no-notify", action="store_true", help="no macOS notifications")
    p.add_argument("--quiet-volume", type=int, default=25, help="video window volume when quiet, 0-100 (default 25)")
    p.add_argument("--loud-volume", type=int, default=100, help="video window volume when crying, 0-100 (default 100)")
    p.add_argument("--system-volume", action="store_true",
                   help="change the macOS system volume instead of the video window volume")
    # 0.10 tuned on ESC-50 passed through the camera path (-40 dB, 8 kHz G.711 A-law, auto gain):
    # cry 16/16, false positives 1/38 (a siren) among laughing, coughing, cat, snoring, dog etc.
    p.add_argument("--cry-threshold", type=float, default=float(os.environ.get("NANNY_CRY_THRESHOLD", 0.10)),
                   help="summed cry probability 0..1, above = crying (default 0.10; lower = more sensitive)")
    p.add_argument("--save-clips", action="store_true", default=os.environ.get("NANNY_SAVE_CLIPS") == "1",
                   help=f"save {CLIP_S}s audio clips when the cry score reaches half the threshold, "
                        f"for tuning (env NANNY_SAVE_CLIPS=1, folder {CLIPS_DIR})")
    p.add_argument("--cry-hits", type=int, default=2,
                   help="how many of the last 4 windows (~2 s) must be crying (default 2)")
    p.add_argument("--whimper", action="store_true", default=os.environ.get("NANNY_WHIMPER") == "1",
                   help="also count whimpering and screaming as crying (env NANNY_WHIMPER=1)")
    p.add_argument("--gain-db", type=float, default=None,
                   help="audio gain before the model, dB (default: auto, the camera mic is quiet)")
    p.add_argument("--hold-s", type=float, default=60.0, help="seconds without crying before the volume goes back down (default 60)")
    p.add_argument("--notify-cooldown-s", type=float, default=120.0, help="minimum pause between notifications (default 120)")
    p.add_argument("--motion", action="store_true", help="enable motion notifications")
    p.add_argument("--motion-pct", type=float, default=1.5, help="%% of changed pixels (default 1.5)")
    p.add_argument("--motion-min-s", type=float, default=0.6, help="min motion duration, s (default 0.6)")
    a = p.parse_args(argv)
    if not a.url and not a.detect_url:
        p.error(f"set --url or NANNY_URL in .env (next to the script or in {CONFIG_DIR})")
    a.detect_url = a.detect_url or a.url
    return a


# ---------------------------------------------------------------- macOS

def osascript(script: str) -> None:
    subprocess.run(["osascript", "-e", script], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def set_system_volume(v: int) -> None:
    osascript(f"set volume output volume {max(0, min(100, v))}")


def notify(title: str, text: str) -> None:
    osascript(f'display notification "{text}" with title "{title}" sound name "Glass"')


# ---------------------------------------------------------------- detectors

def ensure_model() -> Path:
    if not MODEL_PATH.exists():
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        print(f"downloading YAMNet -> {MODEL_PATH} ...")
        tmp = MODEL_PATH.with_suffix(".part")
        urllib.request.urlretrieve(MODEL_URL, tmp)
        tmp.rename(MODEL_PATH)
    return MODEL_PATH


@dataclass
class CryDetector:
    threshold: float
    hits_needed: int
    classes: dict[int, str]
    gain_db: float | None = None     # None = auto
    score: float = 0.0
    level_db: float = -90.0
    _buf: np.ndarray = field(default_factory=lambda: np.zeros(YAMNET_SAMPLES, np.float32))
    _hist: deque = field(default_factory=lambda: deque(maxlen=4))
    _recent: deque = field(default_factory=lambda: deque(maxlen=int(10 / HOP_S)))
    save_clips: bool = False
    _clip: deque = field(default_factory=lambda: deque(maxlen=int(CLIP_S / HOP_S)))
    _clip_scores: deque = field(default_factory=lambda: deque(maxlen=int(CLIP_S / HOP_S)))
    _last_clip: float = 0.0
    _clip_wait: int = -1             # windows left before a triggered clip is written

    def __post_init__(self) -> None:
        from ai_edge_litert.interpreter import Interpreter
        self._it = Interpreter(model_path=str(ensure_model()))
        self._it.allocate_tensors()
        self._in = self._it.get_input_details()[0]["index"]
        self._out = self._it.get_output_details()[0]["index"]
        self._idx = np.array(sorted(self.classes))

    def set_classes(self, classes: dict[int, str]) -> None:
        self.classes = classes
        self._idx = np.array(sorted(classes))

    @property
    def peak(self) -> float:
        return max(self._recent, default=0.0)

    def _save_clip(self) -> None:
        CLIPS_DIR.mkdir(parents=True, exist_ok=True)
        pcm = (np.clip(np.concatenate(list(self._clip)), -1, 1) * 32767).astype(np.int16)
        path = CLIPS_DIR / f"{time.strftime('%Y%m%d-%H%M%S')}_score{max(self._clip_scores):.2f}.wav"
        with wave.open(str(path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(SR)
            wf.writeframes(pcm.tobytes())
        for old in sorted(CLIPS_DIR.glob("*.wav"))[:-MAX_CLIPS]:
            old.unlink()

    def feed(self, pcm: np.ndarray) -> bool:
        x = pcm.astype(np.float32) / 32768.0
        self._buf = np.concatenate([self._buf[len(x):], x])
        rms = float(np.sqrt(np.mean(self._buf ** 2)) + 1e-9)
        self.level_db = 20 * math.log10(rms)
        # YAMNet is trained on normal levels; the camera audio is very quiet (~-70 dB).
        # Auto gain pulls the window to -30 dBFS, capped at +36 dB so silence is not blown up into "sound".
        gain_db = self.gain_db if self.gain_db is not None else min(36.0, max(0.0, -30.0 - self.level_db))
        w = np.clip(self._buf * (10 ** (gain_db / 20)), -1.0, 1.0)
        self._it.set_tensor(self._in, w)
        self._it.invoke()
        scores = self._it.get_tensor(self._out)[0]
        # camera audio often splits confidence between "Baby cry" and "Crying, sobbing": sum, not max
        self.score = min(1.0, float(scores[self._idx].sum()))
        self._recent.append(self.score)
        self._clip.append(x)
        self._clip_scores.append(self.score)
        if self.save_clips:
            # trigger at half the threshold, then record CLIP_S/2 more so the event sits mid-clip
            if self._clip_wait < 0 and self.score >= self.threshold / 2 \
                    and time.monotonic() - self._last_clip >= CLIP_S:
                self._clip_wait = int(CLIP_S / 2 / HOP_S)
            if self._clip_wait == 0:
                self._save_clip()
                self._last_clip = time.monotonic()
            if self._clip_wait >= 0:
                self._clip_wait -= 1
        self._hist.append(self.score >= self.threshold)
        return sum(self._hist) >= self.hits_needed


@dataclass
class MotionDetector:
    pct_threshold: float
    min_s: float
    pixel_delta: int = 18
    pct: float = 0.0
    _prev: np.ndarray | None = None
    _above_s: float = 0.0
    _suppress: int = 0

    def feed(self, frame: np.ndarray) -> bool:
        f = frame.astype(np.int16)
        prev, self._prev = self._prev, f
        if prev is None:
            return False
        # a sudden global brightness change = IR/light switch, not motion
        if abs(float(f.mean()) - float(prev.mean())) > 12:
            self._suppress = FPS * 2
        if self._suppress:
            self._suppress -= 1
            self.pct, self._above_s = 0.0, 0.0
            return False
        diff = np.abs(f - prev)
        self.pct = 100.0 * float(np.count_nonzero(diff > self.pixel_delta)) / diff.size
        self._above_s = self._above_s + 1 / FPS if self.pct >= self.pct_threshold else 0.0
        return self._above_s >= self.min_s


# ---------------------------------------------------------------- state machine

@dataclass
class Nanny:
    args: argparse.Namespace
    cry: CryDetector
    motion: MotionDetector | None
    lock: threading.Lock = field(default_factory=threading.Lock)
    loud: bool = False
    last_cry: float = 0.0
    last_notify: dict = field(default_factory=dict)
    crying: bool = False
    moving: bool = False
    proc: subprocess.Popen | None = None
    set_volume: object = None   # callable(int), provided by Runner

    @property
    def target_volume(self) -> int:
        return self.args.loud_volume if self.loud else self.args.quiet_volume

    def _notify(self, kind: str, text: str) -> None:
        now = time.monotonic()
        if not self.args.no_notify and now - self.last_notify.get(kind, -1e9) > self.args.notify_cooldown_s:
            self.last_notify[kind] = now
            notify("Radionanny", text)

    def on_cry(self) -> None:
        with self.lock:
            self.last_cry = time.monotonic()
            if not self.loud:
                self.loud = True
                if not self.args.no_volume and self.set_volume:
                    self.set_volume(self.args.loud_volume)
                log(f"😭 crying ({self.cry.score:.2f}): volume -> {self.args.loud_volume}")
            self._notify("cry", "Baby is crying")

    def on_motion(self) -> None:
        with self.lock:
            self._notify("motion", "Motion in the crib")

    def tick(self) -> None:
        with self.lock:
            if self.loud and time.monotonic() - self.last_cry > self.args.hold_s:
                self.loud = False
                if not self.args.no_volume and self.set_volume:
                    self.set_volume(self.args.quiet_volume)
                log(f"🔈 no crying for {self.args.hold_s:.0f}s: volume -> {self.args.quiet_volume}")


def log(msg: str) -> None:
    sys.stdout.write("\r\033[K" + time.strftime("%H:%M:%S ") + msg + "\n")
    sys.stdout.flush()


def read_exact(f, n: int) -> bytes | None:
    buf = bytearray()
    while len(buf) < n:
        chunk = f.read(n - len(buf))
        if not chunk:
            return None
        buf += chunk
    return bytes(buf)


# ---------------------------------------------------------------- ffmpeg

def ffmpeg_cmd(url: str, audio_fd: int, video: bool) -> list[str]:
    # nobuffer/low_delay only for live streams: on files nobuffer breaks decoding
    inp = (["-rtsp_transport", "tcp", "-fflags", "nobuffer", "-flags", "low_delay"]
           if url.startswith("rtsp") else ["-re"])
    vid = (["-map", "0:v:0", "-vf", f"fps={FPS},scale={W}:{H},format=gray", "-f", "rawvideo", "pipe:1"]
           if video else [])
    return [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", *inp, "-i", url, *vid,
        # the camera sends broken audio timestamps -> regenerate monotonic ones, otherwise "non monotonic dts" spam
        "-map", "0:a:0", "-af", "asetpts=N/SR/TB", "-ac", "1", "-ar", str(SR),
        "-f", "s16le", f"pipe:{audio_fd}",
    ]


def run_detector(nanny: Nanny, stop: threading.Event) -> None:
    chunk_bytes = int(SR * HOP_S) * 2
    video = nanny.motion is not None
    while not stop.is_set():
        r, w = os.pipe()
        # own session: Ctrl+C in the terminal does not reach ffmpeg, we stop it ourselves
        proc = subprocess.Popen(ffmpeg_cmd(nanny.args.detect_url, w, video),
                                stdout=subprocess.PIPE if video else subprocess.DEVNULL,
                                pass_fds=(w,), start_new_session=True)
        nanny.proc = proc
        os.close(w)
        audio = os.fdopen(r, "rb", buffering=0)
        log("connected to stream")

        def video_loop() -> None:
            assert proc.stdout and nanny.motion
            while (b := read_exact(proc.stdout, W * H)) is not None:
                on = nanny.motion.feed(np.frombuffer(b, dtype=np.uint8).reshape(H, W))
                if on and not nanny.moving:
                    log(f"👶 motion {nanny.motion.pct:.1f}%")
                if on:
                    nanny.on_motion()
                nanny.moving = on

        if video:
            threading.Thread(target=video_loop, daemon=True).start()
        while not stop.is_set() and (b := read_exact(audio, chunk_bytes)) is not None:
            on = nanny.cry.feed(np.frombuffer(b, dtype=np.int16))
            if on:
                nanny.on_cry()
            nanny.crying = on
        stop_proc(proc)
        audio.close()
        if not stop.is_set():
            log("stream lost, reconnecting in 3s...")
            stop.wait(3)


def stop_proc(proc: subprocess.Popen | None) -> None:
    # SIGKILL: ffmpeg does not try to write a trailer into closing pipes -> no "Broken pipe"
    if proc and proc.poll() is None:
        proc.kill()
        proc.wait()


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def start_viewer(url: str, volume: int, zmq_port: int) -> subprocess.Popen:
    live = (["-rtsp_transport", "tcp", "-fflags", "nobuffer", "-flags", "low_delay"]
            if url.startswith("rtsp") else [])
    # azmq listens for "volume@vol volume X" commands so the volume can change while playing
    # quotes protect the value at filtergraph level, "\\:" escapes ':' at option level
    af = (f"highpass=f=150,afftdn=nf=-25,azmq='bind_address=tcp\\://127.0.0.1\\:{zmq_port}',"
          f"volume@vol=volume={volume / 100:.2f}")
    return subprocess.Popen([
        "ffplay", "-loglevel", "error", *live,
        "-alwaysontop", "-x", "480", "-y", "270", "-window_title", "Radionanny",
        "-af", af, url,
    ], start_new_session=True)


class ViewerVolume:
    """Sends live volume commands to ffplay's azmq filter."""

    def __init__(self, port: int) -> None:
        import zmq
        self._zmq, self.port = zmq, port
        self._ctx = zmq.Context.instance()
        self._sock = None

    def set(self, v: int) -> bool:
        zmq = self._zmq
        if self._sock is None:
            self._sock = self._ctx.socket(zmq.REQ)
            self._sock.setsockopt(zmq.LINGER, 0)
            self._sock.setsockopt(zmq.RCVTIMEO, 1000)
            self._sock.setsockopt(zmq.SNDTIMEO, 1000)
            self._sock.connect(f"tcp://127.0.0.1:{self.port}")
        try:
            self._sock.send_string(f"volume@vol volume {max(0, min(100, v)) / 100:.2f}")
            return self._sock.recv_string().startswith("0")
        except zmq.ZMQError:
            self._sock.close()   # a REQ socket is stuck after a timeout, start over next time
            self._sock = None
            return False


class Runner:
    """Detector + video window; used both from the terminal and from the menu bar app."""

    def __init__(self, args: argparse.Namespace) -> None:
        if not shutil.which("ffmpeg"):
            raise SystemExit("ffmpeg is required: brew install ffmpeg")
        self.args = args
        classes = CRY_CLASSES | (EXTRA_CLASSES if args.whimper else {})
        cry = CryDetector(args.cry_threshold, args.cry_hits, classes, args.gain_db, save_clips=args.save_clips)
        self.nanny = Nanny(args, cry,
                           MotionDetector(args.motion_pct, args.motion_min_s) if args.motion else None)
        self.stop = threading.Event()
        self.viewer: subprocess.Popen | None = None
        self._viewer_volume: ViewerVolume | None = None
        self._detector: threading.Thread | None = None
        self.nanny.set_volume = self.set_volume

    def set_volume(self, v: int) -> None:
        if self.args.system_volume:
            set_system_volume(v)
        elif self.video_open and self._viewer_volume:
            if not self._viewer_volume.set(v):
                log("could not change the video window volume")

    def start(self) -> None:
        if not self.args.no_volume and self.args.system_volume:
            set_system_volume(self.args.quiet_volume)
        if self.args.view:
            self.show_video()
        self._detector = threading.Thread(target=run_detector, args=(self.nanny, self.stop), daemon=True)
        self._detector.start()

    @property
    def video_open(self) -> bool:
        return self.viewer is not None and self.viewer.poll() is None

    def show_video(self) -> None:
        if not self.video_open:
            port = free_port()
            # system-volume mode or auto volume off: the window plays at full volume
            vol = 100 if self.args.system_volume or self.args.no_volume else self.nanny.target_volume
            self.viewer = start_viewer(self.args.url or self.args.detect_url, vol, port)
            self._viewer_volume = ViewerVolume(port)

    def hide_video(self) -> None:
        if self.video_open:
            assert self.viewer
            self.viewer.terminate()
            self.viewer.wait()

    def status(self) -> str:
        c, n = self.nanny.cry, self.nanny
        mot = f" | motion {n.motion.pct:4.1f}%" if n.motion else ""
        return (f"cry {c.score:4.2f} (peak10s {c.peak:4.2f}, threshold {c.threshold:.2f})"
                f" | sound {c.level_db:6.1f} dB{mot} | {'LOUD' if n.loud else 'quiet'}")

    def shutdown(self) -> None:
        self.stop.set()
        stop_proc(self.nanny.proc)
        if self._detector:
            self._detector.join(timeout=3)
        self.hide_video()


def main() -> None:
    runner = Runner(parse_args())
    signal.signal(signal.SIGINT, lambda *_: runner.stop.set())
    signal.signal(signal.SIGTERM, lambda *_: runner.stop.set())
    runner.start()
    while not runner.stop.is_set():
        runner.nanny.tick()
        sys.stdout.write("\r\033[K" + runner.status())
        sys.stdout.flush()
        if runner.args.view and not runner.video_open:   # video window closed -> exit
            runner.stop.set()
        runner.stop.wait(0.5)
    print()
    runner.shutdown()


if __name__ == "__main__":
    main()
