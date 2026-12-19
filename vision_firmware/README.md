# Vision board: first implementation

This is a separate firmware project for the **second** XIAO ESP32-S3 Sense.
The existing speech project remains in `firmware/`. Board identity confirmed in
this session: camera board `/dev/cu.usbmodem2101`, MAC `e0:72:a1:fb:57:5c`.
USB paths may change after reconnection; verify the identity before uploading.

Close all dashboard processes and serial monitors before uploading. An older
dashboard may auto-connect to this board even though it is the camera device;
competing readers can cause flashing to fail midway with serial packet errors.

## Build and upload

From the repository root:

```sh
~/.platformio/penv/bin/pio run -d vision_firmware
~/.platformio/penv/bin/pio run -d vision_firmware -t upload --upload-port /dev/cu.usbmodem2101
```

Without `include/vision_model_data.h`, the firmware captures real camera frames
but reports `model_missing`. This is an intentional working collection mode,
not a classifier. It never fabricates posture predictions.

The camera captures 240x240 RGB565 frames, downsamples them to 96x96 grayscale
for on-device INT8 inference, and streams base64-encoded 240x240 color JPEGs
(`@JPG64`) over USB for Live Studio's camera viewport and companion skeleton
overlay. Training uses those exact 96x96 grayscale pixels (captured with `'j'`),
normalized by 255; inference applies the exported INT8 scale and zero point.
The fixed-camera classifier recognizes whole-frame states, not body landmarks:

1. `front_facing`: facing the camera with arms relaxed.
2. `arms_crossed`: facing the camera with arms crossed.
3. `turned_away`: head/upper body turned away.
4. `unknown`: empty view, obscured camera, unsuitable framing or other states.
5. `looking_down`: proxy for slouching in the fixed-camera demo.

## Collect data

Close Live Studio and serial monitors while the capture script owns the port.
Mount the camera so the frame contains the head, torso, and arms. Use the same
orientation for data collection and inference. A small classifier will not
automatically generalize to a new camera position, person, outfit or room.

```sh
ml/.venv/bin/python ml/scripts/capture_vision.py --port /dev/cu.usbmodem2101 --session rijul_train_1 --label front_facing --count 60
```

Repeat for `arms_crossed`, `turned_away`, `unknown`, and `looking_down`. Images are written under
`ml/datasets/vision/<session>/<label>/` (git-ignored). Inspect several images for
framing and incorrect labels. Vary pose slightly without leaving the label.
Collect additional sessions with other teammates, distances and lighting.

Collect **separate** validation and test sessions (all five labels in each),
for example `rijul_val_1` and `rijul_test_1`. Do not randomly split adjacent
frames from one capture into training and test. Five frames per class is only a
script sanity minimum, not sufficient evidence of useful model accuracy.

## Train and export

```sh
ml/.venv/bin/python -m ml.training.train_vision --data ml/datasets/vision --train rijul_train_1 --validation rijul_val_1 --test rijul_test_1 --output ml/artifacts/vision_trial
cp ml/artifacts/vision_trial/vision_model_data.h vision_firmware/include/vision_model_data.h
~/.platformio/penv/bin/pio run -d vision_firmware -t upload --upload-port /dev/cu.usbmodem2101
```

The training report contains the held-out INT8 confusion matrix, accuracy,
coverage/accuracy at the 0.8 confidence threshold, and model size. Hardware
latency is deliberately unset until measured. Review this report before using
the model for feedback. Model headers and captured images are not auto-committed.

## Connect both boards to Live Studio

Replace `AUDIO_PORT` with the actual speech board's distinct port:

```sh
ml/.venv/bin/python ml/scripts/live_dashboard.py --port AUDIO_PORT --vision-port /dev/cu.usbmodem2101 --http-port 8901
```

Open http://127.0.0.1:8901. The Presentation view card reports the camera/model
status and observations. Start a session and enable live cues using the existing
observation-mode control to see combined guidance. Add `--posture-cues` to enable
arms-crossed reminders specifically for an open-posture exercise. Facing-away
guidance is available by default in live-cue mode.

Fusion requires at least three new frames and three seconds of a consistent
condition, fresh audio, recent camera capture, and confidence >= 0.60
for `looking_down` or >= 0.80 otherwise. On-screen cues last
four seconds with at least twelve seconds between cue starts. No emotion,
confidence-of-speaker, or eye-contact scores are inferred from the image.

## Serial contract

Firmware sends one `@JSON` object per line:

```json
{"type":"vision","schema":1,"source":"vision","boot_id":"unique-per-boot","seq":1,"capture_ms":1000,"capture_age_ms":60,"inference_ms":60,"status":"ready","state":"front_facing","confidence":0.93}
```

`status` is `ready`, `model_missing`, `model_error` or `camera_error`.
`seq` increases for each observation. The host rejects duplicate/out-of-order
sequences within a boot. Capture age is measured before serial transmission;
host alignment is approximate and does not compensate for arbitrary USB backlog.
The acquisition timestamp is taken when a fresh frame is obtained, so sensor
exposure/readout time is not included in capture age.

Sending byte `j` requests a raw 96x96 grayscale image for the dedicated
collection client: `@FRAME 9216 96 96\n`, followed by exactly 9216 grayscale
bytes and a newline. Never use a line-based reader for the binary payload.
Sending byte `v` toggles live `@JPG64 <base64>\n` color preview streaming.

## Verification

```sh
ml/.venv/bin/python -m pytest ml/tests/test_coach_fusion.py ml/tests/test_vision_transport.py ml/tests/test_live_dashboard.py -q
```

Before presenting, measure the camera model's latency, inspect unknown rejection,
unplug/reconnect each device independently, and compare useful/irrelevant cues
in audio-only and audio+vision sessions. Claim only results actually measured.
