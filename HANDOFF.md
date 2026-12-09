# EECS 635 Adaptive Speech Feedback System: Project Handoff

## December 9, 2026 checkpoint (current)

**Branch:** `feature/look-down-posture` @ `0f845e16` · **PR #12 (draft)** → `main` · `main` untouched at `b5727b02` (PR #11 UI merge). Nothing merged, nothing flashed today.

**Scope of PR #12** (6 commits, 14 files, +618 / −49):
- camera-board posture light (`p`/`q`) and speech-board LED blink while posture is off
- combined speech + body session score (`CoachScore.h`, board telemetry, laptop posture relay, score shown only after End)
- dashboard: prompt in top bar, equal compact cards, score beside pace, `AGENTS.md` and task state
- **Dec 9 fixes:** the calibration gate no longer rejects turned or tilted shoulders, so an angled speaker can set an upright reference; the skeleton overlay now draws on the frame MoveNet actually analyzed (`pose_frame_seq`), so the shoulder dots stay on the shoulders.

**Verification (Dec 9):** 66 Python tests pass (`test_pose_analyzer`, `test_live_dashboard`, `test_coach_fusion`, `test_vision_transport`). Live dashboard run at `:8901` with both boards: mic fillers counted, session start/stop, upright reference set, and `slouching: true` with board `posture_alert: true` while speaking and slouched. New tests: `test_stable_angled_speaker_can_set_reference_and_detect_head_drop`, `test_skeleton_uses_the_frame_that_was_analyzed`.

**Hardware state:** speech board `1C:DB:D4:74:49:C8` (`/dev/cu.usbmodem101`) runs the session-control/score image (`session_control: 1`, score fields present). Camera board `E0:72:A1:FB:57:5C` (`/dev/cu.usbmodem1101`) streams video and accepts `p` / `q` for the amber posture light, but reports `model_missing` — no vision model is flashed (`vision_firmware/include/vision_model_data.h` does not exist).

**Two gotchas found Dec 9:**
1. Fillers look dead when the board is in silent observation mode — step packets carry `obs: true` and the counters are muted. Toggle with `POST /cmd?c=o` (query parameter, not a JSON body).
2. Sessions are lease-based: the dashboard tab heartbeats every 2 s and a session without a heartbeat auto-pauses after ~5 s. Automation must post `{"action": "start" | "heartbeat" | "end", "owner": "<id>"}` to `/session` with `Origin: http://127.0.0.1:8901`.

**Not done / next:**
- **Posture decisions now come only from our camera CNN** (Mari, Dec 9). MoveNet only feeds the dashboard skeleton lines (cards/colors still MoveNet — pending). `looking_down` = slouching; `turned_away` = bad; `front_facing`/`arms_crossed` = good; unknown/low-confidence/no model → posture unknown, body score `—`. Uneven-shoulder and gesture cues removed. Camera firmware loads a 4-class or 5-class model. **Teammates merging a 4-class model: keep the 5 labels, `kMaxClasses`, and CNN-only `coach_fusion.py`; retrain/export with `rgb565240-gray96-v1` to get `looking_down`.**
- Camera-board 5-class CNN with `looking_down` is **not deployed**. The pilot at `ml/artifacts/vision_standing_pilot_1` scored 60/130 on Mari's validation set, 0/80 on the volunteer2 holdout, and never exceeded the 0.8 confidence gate — it does not generalize to a new person. Retraining needs multi-person, close-framed, torso-and-up data; volunteer3's batch was discarded as too distant.
- Amber light end to end (speak + slouch → visible flash) still needs human confirmation; the relay was verified in telemetry only.
- Dashboard server and session were stopped at end of day; port `8901` is free.

**Uncommitted working tree:** 70 entries (55 untracked datasets/scripts, 15 modified). **Never stage or build with** `firmware/include/ModelRunner.h`, `firmware/include/model_data.h`, or untracked `ml/datasets/*` and `ml/scripts/*` — unrelated in-flight work. `ml/artifacts/*` and `vision_firmware/include/vision_model_data.h` are gitignored.

**Run it:**
```bash
ml/.venv-accent/bin/python ml/scripts/live_dashboard.py \
  --port /dev/cu.usbmodem101 --vision-port /dev/cu.usbmodem1101 --http-port 8901
python3 scripts/check_project.py
```

See [tasks/todo.md](tasks/todo.md) for the task sequence.

## Historical checkpoint (Dec 7–8, 2026): session score + posture light

Superseded by the December 9 checkpoint above; kept for history.

- Local branch `feature/session-score`, stacked on `feature/posture-light` and `main`. **Nothing pushed; only the speech board was flashed after approval.** `main` is unchanged.
- UI commit `038aa923` places the speaking prompt beside Practice, removes the greeting, and uses compact equal-width Detected patterns / Pace & score cards. Dashboard score labels expect `snapshot.score`.
- Uncommitted on-board scoring work: `firmware/include/CoachScore.h`, `firmware/test/test_coach_score.cpp`, `firmware/src/main.cpp`; laptop relay in `ml/scripts/coach_fusion.py`, `ml/scripts/live_dashboard.py`, tests, and `scripts/check_project.py`. Speech board computes 50/50 combined score from time-weighted fluency and fresh good-position percentage while speaking; 3 s minimum per metric, -1 sentinel before ready, final on End, pause holds, next session resets. Laptop sends posture state 0/1/2 to speech board every 0.5 s or on change. Speech board returns score fields and `posture_alert`; laptop relays the alert to camera board's existing `p`/`q` light. Observe mode no longer suppresses the posture light, but a running session and speech still gate it.
- Verification: 63 targeted Python tests and C++ scorer host test passed; isolated clean-worktree PlatformIO speech build passed. After explicit approval, the isolated speech image was flashed to USB ID `1C:DB:D4:74:49:C8` (`/dev/cu.usbmodem101`); esptool verified its hash. Dashboard restarted at `http://127.0.0.1:8901/`, live `step` telemetry now includes `score`, `score_final`, and `posture_alert`; Start→End round-trip gave `score_final:true` with `-1` scores on an empty session. Browser checks with synthetic final telemetry show the score only after End. **Not yet verified:** real speaker combined score and slouch-and-speak camera LED end to end. Built-in camera LED is amber, not red.
- **Isolation:** `firmware/include/ModelRunner.h` and `firmware/include/model_data.h` are unrelated uncommitted model changes; many untracked datasets/scripts are unrelated. Never stage them or use them in a firmware build/flash. The speech image was built in a detached clean worktree with only `main.cpp` and `CoachScore.h` copied from this working tree; the running dashboard serves the current uncommitted Python/HTML.
- See [tasks/todo.md](tasks/todo.md) for the current task sequence. The rest of this document is a historical speech-only snapshot.

**Date:** December 7, 2026
**Branch:** `feature/rijul-self-learning` (HEAD at `ea23160`, branched off `a5052f0`, merged `origin/dashboard` at `60c9d4c`)
**Hardware:** Seeed Studio XIAO ESP32-S3 (240 MHz dual-core, 320 KB internal SRAM, 8 MB Flash, 8 MB PSRAM, built-in PDM mic)
**Team:** Mariska Rai, Matthew Sullivan, Atique Danial, Rijul Poudel

This document summarizes the exact state of the repository, verified hardware and benchmark numbers, every file changed on this branch, known issues, and open design decisions for follow-up work or review with Codex.

---

## 1. Project goal and core differentiation

The system is an offline TinyML speech coach running on the Seeed Studio XIAO ESP32-S3. Rather than a static keyword spotter that only counts fixed words, the firmware runs:

1. **Frozen multi-task DS-CNN inference** (85 KB INT8 TFLite Micro model) outputting 4 class probabilities (`silence`, `speech`, `uh`, `um`), a 64-dim acoustic embedding, and a base pre-filler risk scalar.
2. **On-device continual classification adaptation (`PersonalAdapter`)** with 260 mutable float32 residual parameters (`W[4][64] + b[4]`), trained on-device via L2-regularized cross-entropy SGD during voice calibration and updated incrementally from confirmed user corrections using a bounded replay buffer without erasing prior learning.
3. **On-device self-supervised hesitation forecasting (`PersonalPredictor` + `OutcomeMatcher`)** with 65 mutable float32 residual parameters (`w[64] + bias`, plus bias-only fallback mode), trained automatically from delayed future filler onsets in silent observation mode with strict temporal causality and prequential Brier/BCE tracking.
4. **Speaker-relative coaching and isolated profiles (`CoachingEngine`, `SpeechMetrics`, `SpeechCoach`)** storing per-user speaking pace baselines and versioned adapter weights across reboots (`user1`, `user2`, `user3`).
5. **Dual dashboards:** Mariska's **Fluent Live Studio** over USB serial (`ml/scripts/live_dashboard.py` + `live_dashboard.html`) integrated with Rijul's self-learning controls, plus a standalone Wi-Fi SoftAP dashboard (`ESP32-SpeakingCoach`, `http://192.168.4.1`).

---

## 2. Git state and branch inventory

Current local branch: `feature/rijul-self-learning` (not pushed to remote).

```text
*   ea23160 merge: integrate Mariska's Fluent Live Studio dashboard with self-learning controls
|\
| * 60c9d4c (origin/dashboard) feat(dashboard): enlarge bubble stage and steady feedback
| * f538d64 fix(dashboard): show hesitation risk prominently on Live
| * 4c319ab feat(dashboard): share USB Live Studio with voice guidance
* | cebac5a feat(demo): add self-learning controls, corrections, and learning log to live dashboard
* | 50c7c02 feat(ml): add Step 9 held-out classification and pre-filler evaluation suite
* | 037c122 test: add self-learning firmware host tests and Python parity helpers
* | 177a39c feat(firmware): wire correction history, predictor learning, and observation mode
* | d3bb74c feat(firmware): add PersonalPredictor and delayed OutcomeMatcher
* | 2e35f34 feat(firmware): add continual classification learning with replay buffer
* | 48dbfe9 fix(firmware): harden voice calibration and add versioned NVS persistence
|/
* a5052f0 (local main) chore(ml): track exported 85KB int8 model.tflite while ignoring large training caches
```

**Unmerged remote branch to know about:**
- `origin/main` is now at `ea4f6d5` ("Merge pull request #6 from matthewsullivan1/feature/memory-optimization"), which touches `firmware/include/FeatureExtractor.h`, `SpeechCoach.h`, `WifiDashboard.h`, `firmware/src/FeatureExtractor.cpp`, `SpeechCoach.cpp`, `WifiDashboard.cpp`, `main.cpp`, `firmware/test/buffer_test.cpp`, and `firmware/test/stubs/Arduino.h`. Merging `origin/main` into `feature/rijul-self-learning` will need a small conflict resolution in `SpeechCoach`, `WifiDashboard`, `main.cpp`, and `stubs/Arduino.h`.

---

## 3. Architecture and files changed on this branch

### Firmware (`firmware/`)

| File | Role and changes |
|---|---|
| `firmware/include/ModelRunner.h`, `firmware/src/ModelRunner.cpp` | Added 32-bit FNV-1a `modelFingerprint()` over `g_model_data` (`0xe2640512` for current export) so any new model export automatically invalidates incompatible saved NVS profiles. |
| `firmware/include/PersonalAdapter.h`, `firmware/src/PersonalAdapter.cpp` | Fixed calibration gating (class 0 rejects voiced frames; classes 1-3 reject silent frames; NaN/Inf rejection; spacing + cosine similarity anti-duplicate gate; clean timeout failure without overwriting prior profile; `cancelCalibration()`; candidate training before swap). Added versioned NVS blob (`magic`, `schemaVersion`, `numClasses`, `embDim`, `modelFingerprint`, `correctionCount`, `weights`). Added `learnFromCorrection()` with conservative incremental SGD (`lr=0.01`, `l2=0.01`, `steps=3`, gradient clipping, atomic rollback) and a static 16-sample per-class replay buffer (`4/class`). Added `saveIfDirty()` checkpoint flushing. |
| `firmware/include/PersonalPredictor.h`, `firmware/src/PersonalPredictor.cpp` | New 65-parameter residual binary logistic predictor (`w[64] + bias`) layered on `log(p0/(1-p0))` of the CNN pre-filler head, with stable sigmoid, BCE online updates (`lr=0.01`, `l2=0.005`), optional bias-only fallback (`setBiasOnly(bool)`), atomic validation, and versioned per-user NVS persistence (`voice_pred` namespace, key `prd_<profile>`). |
| `firmware/include/OutcomeMatcher.h`, `firmware/src/OutcomeMatcher.cpp` | New fixed-size 16-slot causal ring buffer matching forecasts to future filler onsets inside `(audioEndMs, audioEndMs + 1000 ms]` after a `480 ms` confirmation grace period. Enforces strict causality, single-match event deduplication (invalidating overlapping windows covering the same onset so they are never trained as negatives), skips silence-only horizons, audio gaps, coaching interventions, uncertain frames, and profile mismatches, and logs prequential Brier/BCE before each weight update. |
| `firmware/include/CorrectionHistory.h` | New 24-slot bounded ring buffer storing recent filler detections and sampled normal-speech windows (every `2000 ms`) with unique `eventId`, audio timestamp, embedding, base probabilities, profile ID, and model fingerprint. Validates expiry, profile, model fingerprint, and rejects duplicate corrections. |
| `firmware/include/SpeechCoach.h`, `firmware/src/SpeechCoach.cpp` | Added slower 3-4 s risk-trend smoothing, persistent risk gating (`3` steps), ~`12 s` cue cooldown (`50` steps), silent observation mode (`observationMode`), and exposed `ongoingFiller`, `uncertainFillerFrame`, `isVoiced`, and `fillerStreak` on `CoachSnapshot`. |
| `firmware/include/WifiDashboard.h`, `firmware/src/WifiDashboard.cpp` | Added `LearningTelemetry`, `/events` and `/correct` HTTP endpoints, self-learning counters, observation mode toggle, cancel calibration, and post-session correction table on `http://192.168.4.1`. |
| `firmware/src/main.cpp` | Wired Core 1 sample-accurate audio clock (`g_audioClockMs`, `20 ms` per `HOP_SIZE` chunk) and DMA gap flag (`g_audioGapOccurred`) to Core 0 serialized inference and learning loop. Defaults to silent observation mode (`g_observationMode = true`). Added periodic `30 s` NVS checkpoint flush, profile-switch flush and buffer clear, and serial commands (`1/2/3`, `c`, `k`, `p`, `r`, `x`, `o`, `b`, `f`, `s`, `events`, `label <id> <cls>`, `correct <id> <cls>`, `{"event_id":N,"correct_class":C}`). |
| `firmware/test/stubs/Arduino.h`, `firmware/test/stubs/Preferences.h` | Host stubs supporting `millis()`, `Serial`, and full `Preferences` blob storage/failure injection for compiling firmware C++ directly with `g++`. |
| `firmware/test/test_self_learning.cpp` | Deterministic C++ host test suite covering every unit test item in `Rijul_Self_Learning_Implementation.md` Section 13. |

### ML, evaluation, and USB dashboard (`ml/`)

| File | Role and changes |
|---|---|
| `ml/scripts/live_dashboard.py` | Merged Mariska's HTML file serving and same-origin checks with Rijul's full command set (`1/2/3/c/k/p/r/s/x/o/b/f`) and same-origin `POST /correct` endpoint. |
| `ml/scripts/live_dashboard.html` | Merged Mariska's **Fluent Live Studio** (bubble stage, steady pace/trend/feedback cards, Practice tab, My Voice guidance) and wired Rijul's self-learning status, profile controls, post-session correction table, and live learning event log into the **My Voice** tab. |
| `ml/tests/test_live_dashboard.py` | Mariska's dashboard test suite (DOM checks + Node.js inline script syntax verification), passing cleanly with all self-learning additions. |
| `ml/training/eval_adaptation.py` | Added Python reference mirrors of firmware `learnFromCorrection` (`step_incremental_residual_sgd`) and `PersonalPredictor` (`predict_residual_prefiller`, `step_residual_prefiller`). |
| `ml/training/eval_step9.py` | Full Step 9 benchmark suite comparing Base vs Calibrated vs Continual classification on unseen PodcastFillers shows, Fixed vs Constant-Rate vs Personal-65 vs Bias-Only pre-filler forecasting on `prefiller_mfcc.npz` (prequential and frozen 50/50 split), plus `--wav` + `--annotations` mode for custom annotated speaker recordings. |
| `ml/tests/test_personal_sgd.py` | Added tests for incremental correction retention, pre-filler prequential Brier improvement on shifted speakers, and Step 9 metric helpers. |

---

## 4. Verified hardware and memory measurements

Measured directly on the connected Seeed Studio XIAO ESP32-S3 (`/dev/cu.usbmodem1101`) after flashing `feature/rijul-self-learning`:

| Metric | Measured value |
|---|---|
| Firmware RAM usage (build) | `204,724 / 327,680` bytes (`62.5%`) |
| Firmware Flash usage (build) | `1,423,186 / 3,342,336` bytes (`42.6%`) |
| Exported model size | `87,184` bytes (`model_data.h`, fp `0xe2640512`) |
| TFLite tensor arena used | `51,032 / 98,304` bytes |
| Runtime free heap (Wi-Fi SoftAP + TFLite + adapters active) | `91,184 - 92,200` bytes |
| Inference latency per `240 ms` hop | `55 - 57 ms` (median `56 ms`, `0` DMA overflows) |
| Flash partition table (`partitions.bin`) | `nvs`: `20.0 KB`, `app0`: `3,264 KB`, `app1`: `3,264 KB`, `spiffs`: `1,536 KB` (unused), `coredump`: `64 KB` |
| Reboot persistence & profile isolation | Verified across hardware RTS reset (`PersonalPredictor [user1]` reloaded `updates=139, pos=1, neg=138, bias=-0.213`; `user2` stayed isolated at `0`) |

---

## 5. Step 9 offline benchmark results (`eval_step9.py`)

### Classification on held-out unseen speakers (PodcastFillers test split)
`19` unseen shows, `4,464` strictly held-out clips (disjoint from 8-shot calibration and independent correction stream; `31` confirmed corrections applied):

| Metric | Base | Calibrated (8-shot) | Continual (+ corrections) |
|---|---:|---:|---:|
| 4-class accuracy | 90.39% | 90.32% | 90.32% |
| Filler precision (`uh` + `um`) | 97.26% | 97.25% | 97.28% |
| Filler recall (`uh` + `um`) | 96.22% | 96.13% | 96.13% |
| Filler F1 | 96.73% | 96.69% | 96.70% |
| False positives / min | 1.26 | 1.26 | 1.25 |

### Pre-filler prediction on held-out `prefiller_mfcc.npz` (`946` windows, `473` positives)

Prequential (every forecast scored before updating):

| Model | Precision | Recall | F1 | PR-AUC | Brier | BCE |
|---|---:|---:|---:|---:|---:|---:|
| `fixed_base` | 0.755 | 0.729 | 0.742 | 0.799 | 0.1766 | 0.5283 |
| `constant_rate` | 0.460 | 0.402 | 0.429 | 0.468 | 0.2522 | 0.7097 |
| `personal_65` | 0.751 | 0.746 | 0.749 | 0.801 | 0.1765 | 0.5281 |
| `bias_only` | 0.749 | 0.734 | 0.741 | 0.801 | 0.1765 | 0.5280 |

Frozen chronological 50/50 holdout (adapted on first `473` windows, frozen, scored on last `473`):

| Model | Precision | Recall | F1 | PR-AUC | Brier | BCE |
|---|---:|---:|---:|---:|---:|---:|
| `fixed_base` | 0.801 | 0.733 | 0.765 | 0.841 | 0.1647 | 0.5030 |
| `constant_rate` | 0.499 | 1.000 | 0.666 | 0.510 | 0.2500 | 0.6932 |
| `personal_65` | 0.792 | 0.742 | 0.766 | 0.841 | 0.1642 | 0.5017 |
| `bias_only` | 0.797 | 0.733 | 0.764 | 0.841 | 0.1645 | 0.5023 |

**Interpretation:** On in-domain PodcastFillers speakers, the frozen CNN already achieves `96.73%` filler F1, so calibration and continual updates preserve performance without forgetting. Demonstrating larger accuracy gains requires out-of-domain real-speaker recordings (non-native / South Asian English speakers recorded on the XIAO PDM mic).

---

## 6. Commands to build, test, flash, and run

```bash
# 1. C++ host unit tests (both original and self-learning suites)
g++ -std=c++17 -Wall -Wextra -Ifirmware/test/stubs -Ifirmware/include firmware/test/host_test.cpp -o /tmp/host_test && /tmp/host_test
g++ -std=c++17 -Wall -Wextra -Ifirmware/test/stubs -Ifirmware/include \
  firmware/src/PersonalAdapter.cpp firmware/src/PersonalPredictor.cpp \
  firmware/src/OutcomeMatcher.cpp firmware/src/SpeechCoach.cpp \
  firmware/test/test_self_learning.cpp -o /tmp/test_self_learning && /tmp/test_self_learning

# 2. Dashboard tests (DOM checks + Node.js syntax check)
python3 ml/tests/test_live_dashboard.py

# 3. Python ML test suite (54+ tests)
cd ml && .venv/bin/python -m pytest tests/ -v

# 4. Step 9 held-out evaluation benchmark
cd ml && .venv/bin/python -m training.eval_step9

# 5. Custom annotated WAV evaluation
cd ml && .venv/bin/python -m training.eval_step9 --wav artifacts/eval.wav --annotations artifacts/eval.csv

# 6. Build and flash ESP32-S3 firmware
~/.platformio/penv/bin/pio run -d firmware
~/.platformio/penv/bin/pio run -d firmware -t upload --upload-port /dev/cu.usbmodem1101

# 7. Run USB Live Studio dashboard (close Serial Monitor first)
ml/.venv/bin/python ml/scripts/live_dashboard.py --port /dev/cu.usbmodem1101 --http-port 8901
```

---

## 7. Known issues, caveats, and open decisions for Codex review

1. **Class imbalance in continuous `OutcomeMatcher` operation:**
   During live desk testing in observation mode, normal/background speech generated many negative updates (`pos=1, neg=138`, driving `bias=-0.213`). Consider subsampling negative updates (for example keeping at most 1 negative update per `2-3 s` or weighting positives/negatives carefully) and evaluating whether that improves calibration or hurts probability calibration (Brier score).
2. **Real-speaker Step 9 evaluation still needed:**
   We have offline PodcastFillers + `prefiller_mfcc.npz` benchmarks, plus verified live hardware execution, but we still need independent calibration and held-out annotated recordings from consenting real speakers (ideally multiple South Asian / non-native English speakers) to fill out the final before/after report table.
3. **Merging Matthew's PR #6 (`origin/main`, `ea4f6d5`):**
   Matthew's memory-optimization PR is merged on `origin/main` and touches overlapping firmware files (`SpeechCoach`, `WifiDashboard`, `main.cpp`, `stubs/Arduino.h`). Merge `origin/main` into `feature/rijul-self-learning` before opening a PR back to `main`.
4. **Teammate interface alignment (Mariska's next model export):**
   Current `model_data.h` is still the 4-class `silence / speech / uh / um` export. Confirm whether Mariska is keeping 4 grouped classes (`uh/ah/eh/er` -> class 2, `um/uhm` -> class 3) with the same `(50, 13, 1)` input and `(4, 64, 1)` outputs. Once she exports a new `model_data.h`, `ModelRunner::modelFingerprint()` will automatically reject old NVS profiles.
5. **No haptic/LED hardware pin wired yet:**
   Feedback is currently dashboard/serial only; once a vibration motor driver or LED GPIO pin is selected, hook it into `main.cpp` where `earlyWarning` / `newFillerEvent` fire when `!g_observationMode`.
6. **Optional stretch feature (FR13: user-defined custom filler words like Nepali `"ani"`):**
   Discussed feasibility on ESP32-S3:
   - Typing a word alone cannot detect it without ASR; user must enroll 5-6 spoken examples (~10-15 s) plus ~5 s normal speech.
   - Banded Subsequence DTW over `int8` MFCC templates (`~1.1 KB` per word, `2-4 ms` per word per hop) fits easily in RAM (`~91 KB` free) and either NVS (2-3 words/profile) or the unused `1.5 MB` `spiffs` partition (LittleFS).
   - Strategic trade-off to weigh with Codex: avoid framing custom words as a standalone keyword spotter; if built, keep it secondary and wire detected custom-word events into `OutcomeMatcher` and `CorrectionHistory` so it feeds the self-learning hesitation predictor.
