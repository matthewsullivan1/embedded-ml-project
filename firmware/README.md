# Firmware and dashboard

## Start the dashboard

The ESP32-S3 hosts the complete web application. It starts automatically on boot
after the model initializes. There is no npm server, cloud deployment, or required
Python process. `ml/scripts/live_dashboard.py` is a separate USB/serial dashboard.

From the repository root, with PlatformIO installed:

```powershell
pio run -d firmware
pio run -d firmware -t upload
pio device monitor -d firmware -b 115200
```

If multiple serial ports are present, specify `--upload-port COMx` for upload and
`--port COMx` for the monitor. Close other serial monitors before uploading.

1. Power the XIAO ESP32-S3 with the speaking-coach firmware installed.
2. Join Wi-Fi **ESP32-SpeakingCoach**, password **coach1234**, from a phone or laptop.
3. Stay connected even if the OS says the network has no Internet.
4. Open **http://192.168.4.1/**. The serial boot log also prints the actual address.
5. Stay quiet during the initial microphone noise calibration, then speak.

Once flashed, USB is only needed for power or optional serial diagnostics. The
hotspot does not need an existing router. This is a normal HTTP page, not a captive
portal; open the address explicitly. UI source changes require rebuilding and
flashing the firmware, then reloading the page.

## Which files do what?

| File | Responsibility |
| --- | --- |
| `src/WifiDashboard.cpp` | Entire interface in `kDashboardHtml`: HTML layout, CSS, buttons, JavaScript polling, canvas timeline; also AP startup and HTTP handlers |
| `include/WifiDashboard.h` | SSID/password, telemetry API, 1,024-byte cached JSON response |
| `src/main.cpp` | Startup, tasks, shared serial/web command dispatcher, telemetry assembly |
| `src/ModelRunner.cpp`, `include/ModelRunner.h` | TFLite inference, tensor arena and output tensors |
| `include/model_data.h` | Compiled model bytes in flash; replacing `ml/artifacts/model.tflite` alone does not update firmware |
| `src/FeatureExtractor.cpp`, `src/utils.cpp`, `include/AudioConfig.h` | Streaming PCM-to-MFCC preprocessing and audio dimensions |
| `src/SpeechCoach.cpp`, `include/SpeechCoach.h` | Filler events, pauses, risk, expressiveness and fluency history |
| `include/SpeechMetrics.h`, `include/CoachingEngine.h` | DC-filtered loudness/pace detection and saved per-user pace baseline |
| `src/PersonalAdapter.cpp`, `include/PersonalAdapter.h` | Voice calibration, residual SGD and per-user weights in NVS flash |
| `src/Microphone.cpp` | PDM/I2S audio and DMA overflow reporting |
| `platformio.ini` | Board, framework, dependencies and build flags |

The browser requests `GET /` for the page and `GET /status` for cached JSON.
Buttons issue `POST /cmd?c=<character>`, which calls the same dispatcher used by
serial commands. The ESP32 sends metrics, not raw audio. Drawing and the 180-entry
timeline history run in the browser's memory. HTML is served from flash with
`send_P`; no filesystem upload is needed.

| Button / serial command | Action |
| --- | --- |
| User 1/2/3 / `1`, `2`, `3` | Select an existing profile; load voice weights and pace baseline |
| Adapt Voice / `c` | Capture silence, speech, uh, um examples and train the residual classifier |
| Pace Baseline / `p` | Learn the selected user's speaking pace over 60 seconds |
| Reset Voice / `r` | Delete the selected user's voice weights; preserves the pace baseline |
| Reset Stats / `x` | Clear rolling speaking statistics |
| Serial `s` | Print the last coaching report |
| Serial `m` | Print internal free/minimum/largest heap block, tensor arena usage, and inference stack minimum free space |

Core 1 reads 320 samples (20 ms at 16 kHz), updates acoustic metrics and MFCCs.
After a full 50-frame window is available, every 12 chunks (~240 ms) it copies
the features and notifies Core 0 if inference is idle. Core 0 runs inference,
adaptation, coaching, and HTTP/serial service. The task wakes at least every 15 ms
when idle; this is not a guarantee of HTTP latency while inference or SGD runs.
The browser waits 300 ms after each status request finishes before starting
another, so slow responses do not accumulate overlapping polls.

## RAM optimization pass

Measured on 2026-12-07 against main commit `a5052f0`, using the same installed
Espressif32 9.0.0 / Arduino 4.0.0 / ESP_TF 2.1.2 toolchain for both builds:

| PlatformIO static allocation | Before | After | Saved |
| --- | ---: | ---: | ---: |
| RAM (327,680-byte budget) | 188,076 B (57.4%) | 177,676 B (54.2%) | 10,400 B |
| Flash | 1,181,824 B | 1,178,660 B | 3,164 B |

ELF symbols confirm feature extraction shrank from 25,876 to 19,480 bytes and
the coach from 8,032 to 4,032 bytes. The extra four bytes of total RAM savings
come from layout/alignment. The tensor arena remains 98,304 bytes. Both the
model array and HTML are in `.flash.rodata`.

The major explicit reservation is the **96 KiB tensor arena**. Other costs include
feature extraction tables/buffers, coaching history, the 2,600-byte inference
snapshot, Wi-Fi/TCP allocations, and task stacks. The inference task requests
10,240 bytes of stack. Voice capture temporarily allocates 32 calibration samples
(8,832 bytes before allocator overhead) and frees them after training or cancel.
The 87,184-byte model and dashboard HTML are read-only flash data.

This pass keeps the model and its arena size unchanged:

- Preprocessing retains one 480-float frame instead of a 2,079-float staging
  array: **6,396 bytes less buffer storage**, while preserving supported input
  chunks up to 1,600 samples, pre-emphasis continuity, and frame overlap.
- Coaching history stores a steady-speech flag instead of four probabilities
  that were only used for one threshold check. Records shrink from 32 to 16
  bytes over 250 entries: **4,000 bytes saved**.
- Status JSON is sent directly from its fixed buffer, avoiding a temporary
  heap-allocated body `String` on every poll. HTTP header allocations remain.
- Browser polling is serialized and reports connection errors.
- Serial `m` adds runtime measurements; inference task allocation failure is
  checked before audio capture can notify an invalid task handle.

PlatformIO's RAM percentage measures static allocations at link time. It does
not include the full runtime cost of Wi-Fi, task stacks, or calibration buffers.
Use runtime measurements as well as the build report before reducing reserves.

## Next measurements and review findings

1. **Tensor arena and stack sizing:** record the model's `arena used` boot line,
   then issue `m` after sustained inference, page reloads, profile switching,
   voice calibration, and pace calibration. Reduce arena/stack only with measured
   headroom and a full device retest. Host tests cannot measure ESP-NN scratch
   allocation or validate microphone timing.
2. **Inference timing and HTTP:** synchronous HTTP and SGD share the inference
   task. Slow clients and training can postpone predictions. The coaching
   history assumes 250 updates equal 60 seconds and each step equals 240 ms;
   these durations drift when updates are delayed. Before adding features,
   measure actual prediction intervals and consider timestamp-based history
   and cooperative training/HTTP scheduling.
3. **Cross-core communication:** `inferenceBusy` and the acoustic snapshot use
   `volatile`, which is not C++ synchronization. Replace with an explicit
   synchronized handoff and coherent snapshot in a concurrency-focused change.
4. **Calibration status:** `updateCalibration()` hardcodes `calibrating:true`
   even after allocation failure or training completion. A subsequent inference
   normally refreshes it, but errors can show a misleading progress state.
5. **Build reproducibility:** `platform = espressif32` is unpinned. Record and pin
   the team's known-good platform/framework before comparing memory across
   machines; the microphone API depends on the installed Arduino core.

## Host checks

From the repository root, using a GNU C++ compiler (quote include paths in PowerShell):

```powershell
New-Item -ItemType Directory -Force firmware/.build | Out-Null
g++ -std=gnu++17 -O2 '-Ifirmware/test/stubs' '-Ifirmware/include' firmware/test/buffer_test.cpp firmware/src/FeatureExtractor.cpp firmware/src/SpeechCoach.cpp firmware/src/utils.cpp -o firmware/.build/buffer-tests.exe
./firmware/.build/buffer-tests.exe
g++ -std=gnu++17 -O2 '-Ifirmware/test/stubs' '-Ifirmware/include' firmware/test/host_test.cpp -o firmware/.build/host-tests.exe
./firmware/.build/host-tests.exe
```

The buffer tests compare streaming MFCCs with independent batch DSP across six
chunk sizes, verify reset/invalid-input behavior, exercise history expiry and
replay 1,500 coaching updates. `--trace` emits deterministic feature/snapshot
values for before/after comparisons. Arduino logging is stubbed only for host
tests. Run `pio run -d firmware` separately to validate the actual firmware.

Validation for this pass: baseline and optimized firmware builds passed; the
existing host tests and new buffer tests passed; before/after traces matched
exactly across all six chunk sizes and 1,500 coaching steps. A Node VM check
verified JavaScript syntax and that success, early-return, and error paths
schedule one subsequent poll only after the request finishes. No board was
detected and no firmware was flashed, so live HTTP, microphone timing, inference
accuracy, and runtime memory peaks remain device checks.
