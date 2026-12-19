# embedded-ml-project

## Fluent demo

[Final report](report/Fluent_Combined.pdf) · [LaTeX](report/Fluent_Combined.tex)

Start a Live Studio session with observation off. The third filler pops the bubble and sends `v` to the speech board (DRV2605L, SDA 5/SCL 6). Pace reminders use a double pulse. Posture uses the camera light, not vibration. The camera CNN drives coaching cues; after calibration, MoveNet slouching can also affect the light and body score.

- [Five-class camera CNN](ml/artifacts/vision_atique_fixed_v2) is compiled into the camera firmware. This fixed-camera model is sensitive to framing. `looking_down` uses 0.60; other classes use 0.80. The [original four-class model](ml/artifacts/vision) is a baseline. Verify the demo bundle with `python3 ml/scripts/model_bundle.py --check`.
- [South Asian English experiment](ml/artifacts/southasian_candidate_v5_deploy) includes the fine-tuned Keras checkpoint, TFLite export and evaluation at export time. Most labels were automatic. This is not the default speech model: it lacks the forecast head and needs a larger tensor arena. The speech firmware retains the podcast classifier and personal word enrollment.

Rebuild both firmware targets and restart Live Studio to use this revision. A Git update does not change connected boards.

See the [firmware and dashboard guide](firmware/README.md), [ML and Live Studio setup](ml/README.md), and [audio-visual plan](AUDIO_VISUAL_PLAN.md) for current startup commands, offline model bundle setup (`ml/scripts/model_bundle.py`, `ml/scripts/launch_coach.py`), and the one-command test runner (`python3 scripts/check_project.py`).

# firmware/
Root directory for PlatformIO project. Contains platformio.ini & source code for collecting and preprocessing audio samples.

## src/

### main.cpp
Defines `setup()` and `loop()`. Setup initializes the model, profiles, Wi-Fi dashboard, inference task, and microphone. Core 1 reads `HOP_SIZE` (320) PCM samples per iteration and extracts features. Core 0 performs inference and serves HTTP/serial commands. See the firmware guide for the complete data flow.

### Microphone.cpp
Implementations for `Microphone` class.

### utils.cpp
Implementations for audio preprocessing utility functions defined in utils.h.

## include/

### AudioConfig.h
Defines constants for `AudioConfig` namespace used for audio sample collection & preprocessing.

### Microphone.h
Defines public and private members for `Microphone` class.

### utils.h
Declarations for audio preprocessing utility functions.
