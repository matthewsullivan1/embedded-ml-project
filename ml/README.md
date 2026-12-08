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

Connect an ESP32-S3 running the firmware in this repository to your computer with a data-capable USB cable. The firmware must emit `@JSON` telemetry over serial. Close PlatformIO / VS Code Serial Monitor first: only one program can use the USB serial port at a time.

The dashboard needs Python 3 and `pyserial` (the full ML training dependencies are not needed):

```sh
python3 -m pip install pyserial==3.5
python3 ml/scripts/live_dashboard.py
```

From the repository root, open http://127.0.0.1:8899/ in a browser. If automatic serial-port detection does not find your board, pass `--port /dev/cu.usbmodem101` (macOS; use your actual port), `--port /dev/ttyACM0` (Linux), or `--port COM3` (Windows). You can change the local HTTP port with `--http-port 8898`. Restart the Python server after editing `live_dashboard.py`; the separate HTML page is read when each browser page loads.

The Live page shows current ESP32 hesitation risk above the stage. My Voice shows the four adaptation instructions. After choosing Adapt to My Voice, follow the live step and captured-sample count reported by the firmware. Risk is hidden during adaptation because regular inference telemetry pauses; it resumes afterward. These scores are current device readings, not a validated prediction of future fillers. Visual filler bubbles use the firmware's `filler_event` signal; a browser microphone is not used to detect fillers.

For dashboard checks (Node.js is used only to syntax-check its inline JavaScript):

```sh
python3 ml/tests/test_live_dashboard.py
```
