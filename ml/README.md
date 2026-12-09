# Setup

## Windows
`.venv\Scripts\Activate.ps1`  
`python -m pip install --upgrade pip`  
`pip install -r requirements.txt`  

## macOS / Linux
`source .venv/bin/activate`  
`pip install --upgrade pip`  
`pip install -r requirements.txt`  

# preprocessing/

## Two-board audio-visual extension

See [the implementation plan](../AUDIO_VISUAL_PLAN.md) and
[camera setup, data collection, and training](../vision_firmware/README.md).
Live Studio accepts `--port AUDIO_PORT --vision-port VISION_PORT`; existing
single-board use continues to work. Use `--posture-cues` only for an open-posture
exercise. Missing camera/model results do not disable audio coaching.

# scripts/

# tests/
pytest test script for feature extraction & preprocessing. Tests functions defined in preprocessing/features.py
`python -m pytest -v`  

## USB Live Studio dashboard

Connect the speech ESP32-S3 (and optionally the vision ESP32-S3 Sense camera board) over data-capable USB cables. Close PlatformIO and any serial monitor first so only Live Studio holds the serial ports.

Install the dashboard dependencies:

```sh
python3 -m pip install -r ml/requirements-dashboard.txt
# Optional companion 17-point skeleton overlay (omit if running with --no-pose):
python3 -m pip install tensorflow==2.22.0
```

Verify or install the pinned offline model bundle (`ml/model_manifest.json`):

```sh
python3 ml/scripts/model_bundle.py --check
# To export a bundle on a configured machine:
python3 ml/scripts/model_bundle.py --build dist/coach-models.zip
# To install that bundle on a fresh clone:
python3 ml/scripts/model_bundle.py --install dist/coach-models.zip
```

Launch with board identification by USB serial number:

```sh
python3 ml/scripts/launch_coach.py --list-ports
python3 ml/scripts/launch_coach.py --audio-id 1c:db:d4:74:49:c8 --vision-id e0:72:a1:fb:57:5c
# Single-board or no-TensorFlow options:
python3 ml/scripts/launch_coach.py --audio-only
python3 ml/scripts/launch_coach.py --no-pose
```

You can also invoke `live_dashboard.py` directly when passing explicit ports (`python3 ml/scripts/live_dashboard.py --port AUDIO_PORT --vision-port VISION_PORT --http-port 8901`). Open http://127.0.0.1:8901/ in a browser. Restart the Python server after editing `live_dashboard.py`; `live_dashboard.html` reloads on browser refresh.

Press Start session in Live Studio to start shared session gating across the browser, server, and speech board (`CoachingGate`). Pausing, ending a session, closing the tab, or enabling Silent observation mutes automatic on-screen and haptic cues everywhere.

Run all Python and C++ firmware host tests from any directory (Node.js is used to syntax-check inline dashboard JavaScript):

```sh
python3 scripts/check_project.py
```
