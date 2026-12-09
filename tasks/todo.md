# Current tasks: audio-visual coach

Order of work: 1 → 2 → 3.

- [ ] **1. Posture light** — blink a light on the **camera board** when the speaker slouches or their position breaks.
  - Built on branch `feature/posture-light` (not merged). Camera board flashed; LED blink verified on hardware via direct `p`/`q` test.
  - Behavior: blinks camera board user LED (GPIO21, amber) 250 ms on/off while speaking in a running coaching session and pose shows slouch (needs "Set upright posture"), uneven shoulders, turned away, or nobody in frame for ≥1 s; stops as soon as fixed; stops on its own if the laptop goes quiet for 1.5 s.
  - Path: `pose_analyzer.py` → `CoachFusion.posture_alert()` → `live_dashboard.py` sends `p` (every 0.5 s) / `q` to camera board → `PostureAlert` + FreeRTOS blink task in `vision_firmware/src/main.cpp`.
  - Remaining: end-to-end test with both boards + a person (speech board was disconnected); reflash speech board with `main` (it still has the unused first draft); open PR.
- [ ] **2. Combined score** — one score built from vision (posture/gesture) and speech (fillers/pace).
  - Built on branch `feature/session-score` (stacked on `feature/posture-light`, not merged). Tests pass; not yet tried with both boards.
  - Score = 50% speech + 50% body. Speech = time-weighted speech-board `fluency` (0–100) while speaking. Body = % of speaking time upright (vs. reference), level shoulders, facing camera, in frame.
  - Live score shown in the dashboard; frozen as "Final score" on End; Pause keeps it; next Start resets. Shows after 3 s of measured speaking.
  - Uncommitted, not by the agent (appeared 00:35–00:40): score moved into the pace card ("Pace & score"), vision view 3:2, test updated; dashboard tests pass. Awaiting Mari's OK to commit.
- [ ] **3. Torso-crop preprocessing** — crop the frame to the torso before analysis and use the crop to track the speaker's movement.

## Session state (source of truth for restarts)

- Branch chain: `main` (b5727b0, PR #11) → `feature/posture-light` (a20eda0, 5d2671a) → `feature/session-score` (78c3b4e, checked out). None pushed.
- Never commit/flash Mari's uncommitted `firmware/include/ModelRunner.h` + `model_data.h` or untracked ML scripts/datasets. Build firmware from a clean worktree (`$TMPDIR/wt-main-flash`).
- Boards (by USB ID, ports can swap): speech `1C:DB:D4:74:49:C8`, camera `E0:72:A1:FB:57:5C`. Camera = posture-light firmware. Speech = first-draft a20eda0 firmware → reflash with `main`.
- Dashboard: `ml/.venv-accent/bin/python ml/scripts/live_dashboard.py --port <speech> --vision-port <camera> --http-port 8901` → http://127.0.0.1:8901/. MoveNet at `ml/artifacts/movenet_thunder_fp16.tflite` (gitignored); camera classifier bundle missing.
- Verify: `ml/.venv-accent/bin/python -m pytest ml/tests/test_coach_fusion.py ml/tests/test_vision_transport.py ml/tests/test_live_dashboard.py ml/tests/test_pose_analyzer.py -q`; host tests via `python3 scripts/check_project.py`. Known unrelated failure: untracked `test_train_southasian_robust.py`.
- Open decisions: red light needs an external LED (board LED is amber only); final score not saved to browser history.

---

# Retired React dashboard starter tasks

Historical record only: `dashboard/` was removed; the current USB Python/HTML dashboard lives in `ml/scripts/`.

- [x] Scaffold React/Vite project and localhost proxy to actual ESP32 `/status` endpoint. Verified `npm install` and config loads; no firmware or global repo config changes.
- [x] Wrote failing UI tests for connecting, live data, offline/recovery, and timeout; implemented the small React page and CSS. Verified `npm test`.
- [x] Documented local use and verified `npm run build` and localhost HTTP response. Device testing remains pending.

Checkpoint: [x] No device commands, audio, fabricated app measurements, or public network binding; working tree contains only intended dashboard and task files.
