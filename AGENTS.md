# AGENTS.md — embedded-ml-project

Two-board ESP32-S3 speaking coach: speech board (mic, filler model) + camera board (video, posture light), with a laptop dashboard that fuses both.

## Layout
- `firmware/` — speech board (PlatformIO env `seeed_xiao_esp32s3`)
- `vision_firmware/` — camera board (PlatformIO env `vision_xiao_esp32s3`)
- `ml/scripts/live_dashboard.py` + `.html` — dashboard server/UI; `coach_fusion.py` — cues, posture light, score; `pose_analyzer.py` — MoveNet pose
- `tasks/todo.md` — current tasks and session state (read first)

## Commands
- Tests (fast): `ml/.venv-accent/bin/python -m pytest ml/tests/test_coach_fusion.py ml/tests/test_vision_transport.py ml/tests/test_live_dashboard.py ml/tests/test_pose_analyzer.py -q`
- All tests + firmware host tests: `python3 scripts/check_project.py`
- Dashboard JS syntax: `node -e "const h=require('fs').readFileSync('ml/scripts/live_dashboard.html','utf8');new Function(h.split('<script>')[1].split('</script>')[0])"`
- Find boards: `ml/.venv-accent/bin/python ml/scripts/launch_coach.py --list-ports`
- Run dashboard: `ml/.venv-accent/bin/python ml/scripts/live_dashboard.py --port <speech> --vision-port <camera> --http-port 8901` → http://127.0.0.1:8901/
- Flash: `~/.platformio/penv/bin/pio run -d firmware -e seeed_xiao_esp32s3 -t upload --upload-port <speech>` / `-d vision_firmware -e vision_xiao_esp32s3 ... <camera>`

## Boards — identify by USB ID, never by port (ports swap)
- Speech: `1C:DB:D4:74:49:C8`
- Camera: `E0:72:A1:FB:57:5C`

## Rules
- Never push or merge to `main` directly; work on a feature branch and open a PR.
- Never commit or flash uncommitted model files (`firmware/include/model_data.h`, `ModelRunner.h`) or untracked ML scripts/datasets/venvs. Build firmware from a clean worktree of the branch.
- Ask before flashing boards, pushing, or stopping someone's running dashboard.
- Keep `main`'s coaching session lease (`sessionRequest(...)` → `/session`) intact in any dashboard change.
- Model files (`ml/artifacts/*`, `vision_firmware/include/vision_model_data.h`) are gitignored; verify against `ml/model_manifest.json`.
- Write tests first; dashboard tests are string checks on the HTML.
