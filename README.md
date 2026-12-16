# Radionanny

Turn any RTSP camera into a smart baby monitor on your Mac. Radionanny watches the camera's audio, recognizes **baby crying** with an on-device ML model and turns the volume up only when the baby actually cries. Breathing, rustling, adult speech and a white-noise machine don't trigger it.

- 😭 **Cry detection, not loudness detection.** Uses [YAMNet](https://github.com/tensorflow/models/tree/master/research/audioset/yamnet), Google's AudioSet sound classifier. It runs locally on the CPU and no audio leaves your Mac.
- 🔊 **Auto volume.** Raises the volume of the video window when crying starts and lowers it after a quiet period. Your music and calls are not affected.
- 🔔 **Notifications** in macOS Notification Center.
- 📺 **Low-latency video window** via `ffplay`.
- 👶 **Menu bar app** with sensitivity presets, a camera settings dialog and a live cry score.
- 🎚 **Auto gain** for quiet camera microphones (often around −70 dBFS).
- 🏃 Optional **motion detection** with IR/night-mode switch suppression.

## Requirements

- macOS 12+ (Apple Silicon or Intel)
- [Homebrew](https://brew.sh): `brew install ffmpeg uv`
- An RTSP camera that sends audio, e.g. TP-Link Tapo (`rtsp://user:pass@IP:554/stream1`)

`uv` installs Python 3.12 and all dependencies automatically. The YAMNet model (4 MB) is downloaded on first run.

## Install the menu bar app

```bash
git clone https://github.com/DmitryTeplov182/radionanny.git
cd radionanny
./build_app.sh            # installs /Applications/Radionanny.app
```

Launch **Radionanny** from Launchpad or Spotlight. On first launch it asks for the camera address, username and password, checks the connection and saves the settings. The video window opens automatically.

To start it at login, go to **System Settings → General → Login Items → +** and pick Radionanny.

### Menu

| Item | What it does |
|---|---|
| `cry 0.03 · peak 0.41 · sound -72 dB` | Live model score, 10-second peak and input level |
| Show / Hide video | Toggle the camera window |
| Auto volume | Turn automatic volume control on or off (off = the window plays at full volume) |
| Sensitivity | **Low** 0.15 (fewer false alarms) · **Medium** 0.10 · **High** 0.06 (catches quiet crying) |
| Detect Whimpering & Screaming | Also react to the *Whimper*, *Wail, moan* and *Screaming* classes |
| Save Sound Clips for Tuning | Save 6-second clips whenever the cry score reaches half the threshold (see [Tuning](#tuning)) |
| Open Clips Folder | `~/Library/Application Support/Radionanny/clips` |
| Camera Settings… | Change camera IP, stream, username and password |
| Open log | `~/Library/Logs/Radionanny.log` |

The menu bar icon shows 👶 when calm, 😭 when crying and 🔊 while the volume is raised.

## Command-line use

```bash
cp .env.example .env      # put your camera URL here
./nanny.py                # video window + detection + auto volume
./nanny.py --no-view      # detection only
./nanny.py --help         # all options
```

Useful options:

| Option | Default | Meaning |
|---|---|---|
| `--cry-threshold` | `0.10` | Summed *Baby cry* + *Crying, sobbing* probability needed to count as crying |
| `--save-clips` | off | Save audio clips near the threshold for tuning |
| `--cry-hits` | `2` | How many of the last 4 half-second windows must be crying |
| `--whimper` | off | Also detect whimpering and screaming |
| `--quiet-volume` / `--loud-volume` | `25` / `100` | Video window volume when calm / crying |
| `--system-volume` | off | Change the macOS system volume instead of the window volume |
| `--hold-s` | `60` | Seconds without crying before the volume goes back down |
| `--detect-url` | = `--url` | Use a lighter stream (e.g. `stream2`) for detection |
| `--motion` | off | Also send motion notifications |
| `--no-volume`, `--no-notify` | | Disable volume control or notifications |

## How it works

```
RTSP camera ──► ffmpeg ──► 16 kHz mono PCM ──► auto gain ──► YAMNet (every 0.5 s, 0.975 s window)
           │                                                        │
           └──► ffplay (video window)          "Baby cry" / "Crying, sobbing" score
                                                                    │
                                         ≥ threshold in 2 of last 4 windows → crying
                                                                    │
                                  notification + window volume up ◄─┘   (back down after --hold-s)
```

Many cameras (Tapo included) send audio as **8 kHz G.711 A-law**, i.e. telephone quality: everything above 4 kHz is gone and YAMNet tends to hear "Telephone" in it. The default threshold was tuned on [ESC-50](https://github.com/karolpiczak/ESC-50) clips passed through that exact path (−40 dB, 8 kHz A-law, back to 16 kHz, auto gain):

| Threshold (summed cry score) | Crying detected | False alarms (laughing, coughing, cat, snoring, breathing, dog, siren, …) |
|---|---|---|
| 0.05 | 16 / 16 | 2 / 38 |
| **0.10** | **16 / 16** | **1 / 38** (siren) |
| 0.15 | 15 / 16 | 0 / 38 |

In a quiet nursery the score sits at 0.00–0.03.

## Tuning

Real rooms differ: the crib may be far from the microphone, and a fussing baby scores lower than a full cry. To tune the detector:

1. Turn on **Save Sound Clips for Tuning**. Every time the score reaches half the threshold, the last 6 seconds of audio are saved (kept locally, the newest 200).
2. After the baby has cried or fussed a few times, open the clips folder. The file names contain the score, e.g. `20261216-031502_score0.07.wav`.
3. Pick the preset just below the scores of the real cries. If false alarms show up in the clips instead, go one preset lower.

## Files

| File | Purpose |
|---|---|
| `nanny.py` | Detector engine and CLI |
| `menubar.py` | Menu bar app ([rumps](https://github.com/jaredks/rumps)) |
| `build_app.sh` | Builds and installs `Radionanny.app` |

Settings live in `~/Library/Application Support/Radionanny/.env` (mode `600`, because it holds the camera password). The model is stored next to it.

## Notes

- Window volume is changed live through ffmpeg's `azmq` filter (Homebrew's ffmpeg is built with ZeroMQ). If your ffmpeg lacks it, use `--system-volume`.
- The `.app` is a thin wrapper that runs the scripts through `uv`, so it needs `uv` and `ffmpeg` from Homebrew. After changing the code, run `./build_app.sh` again.
- On first use macOS may ask to allow notifications (and, with `--system-volume`, to let Radionanny control the system volume via `osascript`).
- This is a convenience tool, not a medical or safety device. Don't rely on it as the only way to monitor a child.

## License

[MIT](LICENSE). The YAMNet model is © Google, licensed under Apache 2.0, and is downloaded at runtime.
