#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10,<3.13"
# dependencies = ["numpy", "ai-edge-litert", "pyzmq", "rumps"]
# ///
"""Radionanny in the macOS menu bar: 👶 calm / 😭 crying."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
from pathlib import Path
from urllib.parse import quote, unquote, urlsplit

sys.path.insert(0, str(Path(__file__).parent))

import rumps  # noqa: E402
from AppKit import (  # noqa: E402  (pyobjc is installed together with rumps)
    NSAlert, NSAlertFirstButtonReturn, NSApp, NSMakeRect, NSSecureTextField, NSTextField, NSView,
)

import nanny  # noqa: E402

LOG = Path.home() / "Library" / "Logs" / "Radionanny.log"
SENSITIVITY = [
    ("Low: fewer false alarms", 0.15),
    ("Medium", 0.10),
    ("High: catches quiet crying", 0.06),
]


# ---------------------------------------------------------------- camera

def split_url(url: str | None) -> tuple[str, str, str, str]:
    u = urlsplit(url or "")
    host = u.hostname or ""
    if u.port and u.port != 554:
        host += f":{u.port}"
    return host, u.path.lstrip("/") or "stream1", unquote(u.username or ""), unquote(u.password or "")


def build_url(host: str, path: str, user: str, pw: str) -> str:
    cred = f"{quote(user, safe='')}:{quote(pw, safe='')}@" if user else ""
    if ":" not in host:
        host += ":554"
    return f"rtsp://{cred}{host}/{path.lstrip('/')}"


def check_camera(url: str) -> str | None:
    """None = OK, otherwise an error message."""
    try:
        r = subprocess.run(
            ["ffprobe", "-v", "error", "-rtsp_transport", "tcp", "-timeout", "5000000",
             "-show_entries", "stream=codec_type", "-of", "csv=p=0", url],
            capture_output=True, text=True, timeout=10)
    except subprocess.TimeoutExpired:
        return "the camera did not respond within 10 seconds"
    if r.returncode != 0 or "audio" not in r.stdout:
        err = (r.stderr.strip().splitlines() or ["the stream has no audio track"])[-1]
        return err.replace(url, "<camera>")   # never show the password
    return None


def camera_dialog(host: str, path: str, user: str, pw: str, error: str | None = None):
    alert = NSAlert.alloc().init()
    alert.setMessageText_("Camera Settings")
    info = ("RTSP camera on your local network.\n"
            "For Tapo: use the \"Camera Account\" username and password from the Tapo app.")
    alert.setInformativeText_(f"⚠️ {error}\n\n{info}" if error else info)
    alert.addButtonWithTitle_("Save")
    alert.addButtonWithTitle_("Cancel")
    rows = [("IP[:port]", host, False), ("Stream", path, False), ("Username", user, False), ("Password", pw, True)]
    w, rh = 340, 30
    view = NSView.alloc().initWithFrame_(NSMakeRect(0, 0, w, len(rows) * rh))
    fields = []
    for i, (label, val, secure) in enumerate(rows):
        y = (len(rows) - 1 - i) * rh
        lbl = NSTextField.labelWithString_(label)
        lbl.setFrame_(NSMakeRect(0, y + 3, 80, 20))
        view.addSubview_(lbl)
        f = (NSSecureTextField if secure else NSTextField).alloc().initWithFrame_(NSMakeRect(85, y, w - 85, 24))
        f.setStringValue_(val)
        view.addSubview_(f)
        fields.append(f)
    for a, b in zip(fields, fields[1:] + fields[:1]):
        a.setNextKeyView_(b)
    alert.setAccessoryView_(view)
    alert.window().setInitialFirstResponder_(fields[0])
    NSApp.activateIgnoringOtherApps_(True)   # app has no Dock icon, bring the dialog to the front
    if alert.runModal() != NSAlertFirstButtonReturn:
        return None
    return tuple(str(f.stringValue()).strip() for f in fields)


# ---------------------------------------------------------------- app

class App(rumps.App):
    def __init__(self, extra_argv: list[str]) -> None:
        super().__init__("Radionanny", title="👶", quit_button=None)
        self.extra_argv = extra_argv
        self.runner: nanny.Runner | None = None
        self.no_volume = "--no-volume" in extra_argv

        self.status_item = rumps.MenuItem("camera not configured")
        self.video_item = rumps.MenuItem("Show video", callback=self.toggle_video)
        self.volume_item = rumps.MenuItem("Auto volume", callback=self.toggle_volume)
        self.volume_item.state = not self.no_volume
        self.sens_menu = rumps.MenuItem("Sensitivity")
        self.sens_items = []
        for title, th in SENSITIVITY:
            item = rumps.MenuItem(f"{title} ({th:.2f})", callback=self.set_sensitivity)
            item.threshold = th
            self.sens_items.append(item)
            self.sens_menu.add(item)
        self.whimper_item = rumps.MenuItem("Detect Whimpering & Screaming", callback=self.toggle_whimper)
        self.clips_item = rumps.MenuItem("Save Sound Clips for Tuning", callback=self.toggle_clips)

        self.menu = [
            self.status_item, None,
            self.video_item, self.volume_item, None,
            self.sens_menu, self.whimper_item, None,
            rumps.MenuItem("Camera Settings…", callback=lambda _: self.edit_camera()),
            self.clips_item,
            rumps.MenuItem("Open Clips Folder", callback=self.open_clips),
            rumps.MenuItem("Open log", callback=lambda _: subprocess.run(["open", "-a", "Console", str(LOG)])),
            None,
            rumps.MenuItem("Quit", callback=self.quit),
        ]
        # the video window opens automatically on launch
        self.start_runner(open_video=True)
        if self.runner is None:   # first launch: ask for the camera right away
            rumps.Timer(self._first_setup, 0.5).start()

    # ---------- runner

    def start_runner(self, open_video: bool = False) -> None:
        try:
            args = nanny.parse_args(["--no-view", *self.extra_argv])
        except SystemExit:
            self.runner = None
            self.sync_menu()
            return
        args.no_volume = self.no_volume
        self.runner = nanny.Runner(args)
        self.runner.start()
        if open_video:
            self.runner.show_video()
        self.sync_menu()

    def sync_menu(self) -> None:
        th = self.runner.args.cry_threshold if self.runner else None
        for item in self.sens_items:
            item.state = th is not None and abs(item.threshold - th) < 1e-6
        self.whimper_item.state = bool(self.runner and self.runner.args.whimper)
        self.clips_item.state = bool(self.runner and self.runner.args.save_clips)

    def _first_setup(self, timer: rumps.Timer) -> None:
        timer.stop()
        self.edit_camera()

    # ---------- status timer

    @rumps.timer(0.5)
    def refresh(self, _) -> None:
        r = self.runner
        if r is None:
            self.title, self.status_item.title = "👶⚠️", "camera not configured, open Camera Settings…"
            return
        n = r.nanny
        n.tick()
        self.title = "😭" if n.crying else ("🔊" if n.loud else "👶")
        self.status_item.title = f"cry {n.cry.score:.2f} · peak {n.cry.peak:.2f} · sound {n.cry.level_db:.0f} dB"
        self.video_item.title = "Hide video" if r.video_open else "Show video"

    # ---------- menu

    def toggle_video(self, _) -> None:
        if self.runner:
            self.runner.hide_video() if self.runner.video_open else self.runner.show_video()

    def toggle_volume(self, item: rumps.MenuItem) -> None:
        item.state = not item.state
        self.no_volume = not item.state
        if self.runner:
            self.runner.args.no_volume = self.no_volume
            # off: play at full volume; on: back to the calm/crying level
            self.runner.set_volume(100 if self.no_volume else self.runner.nanny.target_volume)

    def set_sensitivity(self, item: rumps.MenuItem) -> None:
        nanny.save_settings({"NANNY_CRY_THRESHOLD": f"{item.threshold:.2f}"})
        if self.runner:
            self.runner.args.cry_threshold = item.threshold
            self.runner.nanny.cry.threshold = item.threshold
        for it in self.sens_items:
            it.state = it is item

    def toggle_whimper(self, item: rumps.MenuItem) -> None:
        item.state = not item.state
        nanny.save_settings({"NANNY_WHIMPER": "1" if item.state else None})
        if self.runner:
            self.runner.args.whimper = bool(item.state)
            classes = nanny.CRY_CLASSES | (nanny.EXTRA_CLASSES if item.state else {})
            self.runner.nanny.cry.set_classes(classes)

    def toggle_clips(self, item: rumps.MenuItem) -> None:
        item.state = not item.state
        nanny.save_settings({"NANNY_SAVE_CLIPS": "1" if item.state else None})
        if self.runner:
            self.runner.args.save_clips = bool(item.state)
            self.runner.nanny.cry.save_clips = bool(item.state)

    def open_clips(self, _) -> None:
        nanny.CLIPS_DIR.mkdir(parents=True, exist_ok=True)
        subprocess.run(["open", str(nanny.CLIPS_DIR)])

    def edit_camera(self) -> None:
        host, path, user, pw = split_url(os.environ.get("NANNY_URL"))
        error = None
        while True:
            res = camera_dialog(host, path, user, pw, error)
            if res is None:
                return
            host, path, user, pw = res
            if not host:
                error = "enter the camera IP"
                continue
            url = build_url(host, path or "stream1", user, pw)
            self.status_item.title = "checking connection…"
            error = check_camera(url)
            if error is None:
                break
            if rumps.alert("Could not connect", f"{error}\n\nSave anyway?",
                           ok="Fix", cancel="Save") == 0:   # 0 = "Save" pressed
                break
        updates: dict[str, str | None] = {"NANNY_URL": url}
        detect = os.environ.get("NANNY_DETECT_URL")
        if detect:   # lightweight detection stream: same host and login, its own path
            updates["NANNY_DETECT_URL"] = build_url(host, split_url(detect)[1], user, pw)
        nanny.save_settings(updates)
        if self.runner:
            self.runner.shutdown()
        self.start_runner(open_video=True)

    def quit(self, _) -> None:
        if self.runner:
            self.runner.shutdown()
        rumps.quit_application()


def main() -> None:
    if any(a in ("-h", "--help") for a in sys.argv[1:]):
        nanny.parse_args(sys.argv[1:])
    app = App(sys.argv[1:])
    # logout / kill -> stop ffmpeg and ffplay cleanly
    signal.signal(signal.SIGTERM, lambda *_: app.quit(None))
    app.run()


if __name__ == "__main__":
    main()
