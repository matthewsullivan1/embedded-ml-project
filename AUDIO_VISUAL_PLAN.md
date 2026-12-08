# Two-board audio-visual presentation coach

## Branch and baseline

Work happens in this repository on `codex/audio-visual-coach`, created from
`origin/main` (`383e813`). The existing `feature/rijul-self-learning` work was
merged to retain calibration, corrections, custom fillers, and Live Studio.
No existing audio model needs replacement for this extension.

## Current checkpoint

- Implemented separate camera firmware, raw-frame collection, INT8 training/export,
  held-out session evaluator, two-port dashboard transport, conservative fusion,
  and presentation feedback UI.
- 38 targeted Python/dashboard/vision checks pass, including JavaScript syntax
  checks and firmware-to-exporter TFLite Micro op verification.
- Fixed TFLite export to use static `Reshape` with `batch_size=1` instead of
  dynamic `Flatten`, keeping the exported op set strictly within
  `VisionModel.cpp` (`CONV_2D`, `FULLY_CONNECTED`, `RESHAPE`, `SOFTMAX`).
- Collected 400 real 96x96 grayscale camera frames across three sessions:
  `presenter_train_1` (240 frames), `presenter_val_1` (80 frames), and
  `teammate_train_1` (80 frames from a second teammate; preserved the failed
  1-person cross-participant baseline at `ml/artifacts/vision_spatial_baseline/`).
- Trained the two-person INT8 model (`66,040` bytes): 100% INT8 accuracy
  (`80/80`) on `presenter_val_1`, with 100% accepted accuracy at confidence >=
  0.80 (`arms_crossed` 20/20, `turned_away` 20/20, `front_facing` 5/20, `unknown`
  0/20 false positives).
- Compiled and flashed the model-enabled firmware to the confirmed camera board
  (`e0:72:a1:fb:57:5c`, `/dev/cu.usbmodem2101`): internal SRAM 34,120 bytes
  (10.4%), flash 642,579 bytes (19.2%).
- Verified live on-device inference over USB: `status: "ready"`, median
  `inference_ms = 32.5 ms` (range `32-33 ms` across 10 consecutive frames),
  `capture_age_ms = 32-33 ms`, and raw `'j'` frame capture still works while
  inference runs.
- Collected fresh held-out session `teammate_test_1` (80 frames, 20 per class;
  480 total frames across 4 sessions with 0 cross-session exact duplicates) and
  evaluated the frozen two-person model with `ml/training/eval_vision.py`
  (`ml/artifacts/vision/teammate_test_1_eval.json`):
  - Overall INT8 accuracy: **87.5%** (`70/80`), up from 50.0% on the 1-person
    baseline.
  - Accepted accuracy at confidence >= 0.80: **100.0%** (`37/37`, 0 false
    positives; `turned_away` 20/20 at >= 0.996 confidence, `front_facing` 17/20
    accepted with 20/20 argmax, `unknown` 0/20 false accepts with 19/20 argmax).
  - Known gap: teammate 2 `arms_crossed` scored 11/20 argmax and 0/20 at >= 0.80
    (max 0.707), matching the 3:1 training imbalance (`20` vs `60` frames/class)
    and presenter-1-only early stopping. Default `turned_away` coaching works on
    both presenters; `--posture-cues` would need balanced teammate 2 training
    data (`teammate_train_2`) to fire reliably for teammate 2.
- Verified simultaneous two-board Live Studio operation over USB:
  - Speech board: `/dev/cu.usbmodem101` (MAC `1c:db:d4:74:49:c8`), streaming
    `type: "step"` packets (`profile: "user1"`, `DEVICE LIVE`).
  - Camera board: `/dev/cu.usbmodem2101` (MAC `e0:72:a1:fb:57:5c`), upgraded to
    capture 240x240 RGB565, downsample to 96x96 grayscale for the on-device
    INT8 CNN (`32 ms` inference, 15.7% SRAM / 19.6% Flash), and stream live
    240x240 color JPEG frames (`@JPG64`) over USB alongside `@JSON` telemetry.
  - Companion Pose & Gesture Analyzer (`ml/scripts/pose_analyzer.py`, running
    offline Google MoveNet Thunder FP16 on the laptop at ~11-12 ms/frame —
    explicitly labeled as companion pose analytics, not on-device ESP32 pose):
    extracts 17 COCO keypoints to compute posture score, slouching, shoulder
    tilt, crossed arms, chest gesture-zone presence, and rolling hand-motion
    energy, with 1-click upright posture calibration (`/vision/calibrate-posture`).
  - Upgraded Live Studio UI (`ml/scripts/live_dashboard.html`) with dual board
    indicators, 6 KPI tiles (3 speech + 3 vision), live double-buffered camera
    viewport (`/vision/frame.jpg?s=<seq>`) with color-coded 17-point skeleton,
    upright reference line, speaker gesture zone box, and on-body coaching
    callouts.
  - 111 automated Python tests and 4 C++ firmware host suites pass via
    `python3 scripts/check_project.py`.
- Coaching reliability hardening (`codex/coaching-reliability`):
  - Shared session lease (`firmware/include/CoachingGate.h`, `POST /session`,
    3 s firmware lease, 5 s server heartbeat): Pause, End, observation mode, or
    losing the dashboard connection mutes automatic on-screen and haptic cues
    across browser, server, and speech board.
  - Single decision engine (`ml/scripts/coach_fusion.py`): pose observations
    route through `CoachFusion` using the same active-session, speaking, 3 s
    dwell, 12 s cooldown, and `--posture-cues` opt-in rules. Passive pose UI
    text and skeleton overlays are descriptive only; unvalidated 0-100 posture
    and gesture grades were replaced with measured shoulder tilt (degrees),
    hand speed (shoulder widths/sec), and landmark visibility.
  - Stricter pose geometry and calibration (`ml/scripts/pose_analyzer.py`):
    requires reliable shoulders (`>= 0.45`) and both crossed wrists/elbows
    (`>= 0.45` / `>= 0.35`) before flagging crossed arms; requires 5 fresh,
    stable front-facing frames for upright posture calibration and clears
    calibration on speaker profile changes or camera disconnect.
  - Versioned camera preprocessing (`native-gray96-v1` vs
    `rgb565240-gray96-v1`): current 66 KB CNN was trained on `native-gray96-v1`
    and is **not validated** on `rgb565240-gray96-v1` firmware frames, so CNN
    coaching is disabled until fresh `rgb565240-gray96-v1` recordings are
    collected from both presenters (including balanced teammate-2
    `arms_crossed` training and held-out validation).
  - Reproducible local setup: `ml/requirements-dashboard.txt`,
    `ml/model_manifest.json`, `ml/scripts/model_bundle.py`,
    `ml/scripts/launch_coach.py` (identifies both boards by USB serial ID),
    `pytest.ini`, and `scripts/check_project.py`.
  - Hardware-verified on both flashed boards (`/dev/cu.usbmodem101` MAC
    `1c:db:d4:74:49:c8` and `/dev/cu.usbmodem2101` MAC `e0:72:a1:fb:57:5c`):
    Pause suppresses haptics even with `obs=false`, Start activates firmware
    `session_active=true` and permits live cues, Pause mutes immediately,
    missing heartbeats auto-mute firmware in `2.92 s`, and the camera board's
    `rgb565240-gray96-v1` vs `native-gray96-v1` mismatch sets
    `vision_compatible=false` as intended.
- Remaining live rehearsal checks before presenting: switch off silent
  observation mode and start a session to observe a live `Face your audience`
  cue while speaking turned away (> 3 s), verify camera obstruction falls back to
  `View uncertain`, and test unplug/reconnect of each board independently.

## Approved first demonstration

- Board A: existing microphone, speech inference, and personal adaptation.
- Board B: XIAO ESP32-S3 Sense camera, independent image classification.
- Visual classes: `front_facing` (arms relaxed), `arms_crossed`, `turned_away`.
  Collect a fourth `unknown` class for empty, obscured, and unusable views.
- These are whole-frame presentation states, not independent body landmarks,
  hand tracking, gaze estimation, emotions, or confidence assessments.
- Live Studio combines recent observations and shows one actionable cue.
- USB carries small JSON results from each board. The laptop runs the dashboard
  and explicit fusion rules; inference remains on the boards.

## Implementation sequence

1. **Transport and fusion:** explicit audio/vision ports; independent reconnects;
   validate vision packets, reject stale/uncertain results, preserve audio-only
   operation and route all existing commands only to the audio board.
2. **Dashboard:** vision readiness, observed state, confidence, and one combined
   cue. Camera failure must not appear as bad posture. Respect observation mode.
3. **Vision firmware:** separate PlatformIO project, camera capture, model loader,
   bounded telemetry, and labeled-image capture workflow. Report `model_missing`
   until a genuine model has been exported; never generate fake predictions.
4. **Collect/train/export:** short recordings in each class, separate capture
   sessions for validation/test, compact INT8 CNN, matching image preprocessing,
   operator and tensor checks before using an exported model on-device.
5. **Hardware validation:** identify ports, flash only the camera board, measure
   inference latency/memory, check the held-out confusion matrix and idle false
   cues; exercise unplug/reconnect and camera obstruction.

## Two-day priorities

Day 1: establish camera capture, both telemetry streams, and a first real model.
Day 2: test unseen recordings, tune uncertainty/dwell thresholds, rehearse a
short audio-only versus audio+vision demonstration, then freeze features.
Facial expressions, detailed pose, hand trajectories, and a learned fusion model
are later extensions. A rules engine must not be described as learned fusion.

## Timing and feedback contract

Vision packets carry schema version, boot ID, sequence, capture timestamp,
capture age, model readiness, state and probability. Host monotonic arrival time
minus reported capture age provides approximate alignment; it is not a shared
hardware clock. Audio currently uses host receipt time. Fusion is deliberately
limited to sustained behaviors across seconds, not phoneme/gesture alignment.
Require recent audio and vision, sufficient confidence, and a stable condition
before showing a cue. Discard expired cues and reset on calibration, profile
changes, restarts, and disconnects. Suppress combined cues in observation mode.
Arms-crossed feedback is opt-in for an open-posture practice exercise.

## Acceptance checks

- Existing single-board command, correction, enrollment and dashboard tests pass.
- Vision traffic cannot mark the audio board connected or receive audio commands.
- No vision model, invalid packets, stale frames, or low confidence => unavailable
  or unknown, never a posture judgment.
- Repeated snapshots do not count as new observations for dwell confirmation.
- Only one combined cue; sustained evidence, cooldown, and conservative fallbacks.
- Hold out entire capture sessions, not adjacent frames from the same recording.
- Hardware results and dataset-dependent accuracy remain explicitly unverified
  until measured. Camera frames alone do not establish emotional state.

## Research and hardware references

- [Presentation Trainer](https://www.mdpi.com/1424-8220/19/16/3457):
  multimodal observations and one feedback instruction at a time.
- [Rhema](https://roc-hci.com/wp-content/uploads/iui15_rhema.pdf): sparse feedback.
- [XIAO camera wiring](https://wiki.seeedstudio.com/xiao_esp32s3_camera_usage/).
- [Seeed image classification](https://wiki.seeedstudio.com/tinyml_course_Image_classification_project/).
- [ESP-DL pose benchmark](https://github.com/espressif/esp-dl/tree/master/models/coco_pose):
  the listed 640x640 S3 model is too slow for this live demo; use a compact classifier.
