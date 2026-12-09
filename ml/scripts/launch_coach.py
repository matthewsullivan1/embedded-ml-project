"""Identify the two boards by USB serial number and start a checked local dashboard."""
import argparse
import importlib.util
import os
from pathlib import Path
import re
import sys

from serial.tools import list_ports
from model_bundle import installed_errors

ROOT = Path(__file__).resolve().parents[2]


def identity(value):
    return re.sub(r"[^a-z0-9]", "", (value or "").lower())


def resolve_board(serial_id, ports):
    matches = [p.device for p in ports if identity(p.serial_number) == identity(serial_id)]
    if not identity(serial_id) or len(matches) != 1:
        raise ValueError(f"Expected exactly one connected board with USB ID {serial_id}; found {len(matches)}")
    return matches[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio-id", default="1c:db:d4:74:49:c8")
    parser.add_argument("--vision-id", default="e0:72:a1:fb:57:5c")
    parser.add_argument("--audio-only", action="store_true")
    parser.add_argument("--no-pose", action="store_true")
    parser.add_argument("--posture-cues", action="store_true")
    parser.add_argument("--list-ports", action="store_true")
    parser.add_argument("--http-port", type=int, default=8901)
    args = parser.parse_args()
    ports = list(list_ports.comports())
    if args.list_ports:
        for port in ports:
            print(f"{port.device}  USB ID={port.serial_number}  {port.description}")
        return
    modules = ["numpy", "PIL"]
    if not args.audio_only and not args.no_pose:
        modules.append("tensorflow")
    missing = [m for m in modules if importlib.util.find_spec(m) is None]
    if missing:
        parser.error(f"Missing dependencies: {', '.join(missing)}. Install ml/requirements-dashboard.txt (and TensorFlow for companion pose).")
    try:
        audio_port = resolve_board(args.audio_id, ports)
        vision_port = None if args.audio_only else resolve_board(args.vision_id, ports)
    except ValueError as exc:
        parser.error(str(exc) + "; use --list-ports to inspect connected devices.")
    if audio_port == vision_port:
        parser.error("Audio and camera must be different boards")
    if vision_port:
        errors = installed_errors(include_pose=not args.no_pose)
        if errors:
            parser.error("Model preflight failed. Run model_bundle.py --install PATH_TO_BUNDLE.\n" + "\n".join(errors))
    command = [sys.executable, str(ROOT / "ml/scripts/live_dashboard.py"), "--port", audio_port,
               "--http-port", str(args.http_port)]
    if vision_port:
        command.extend(["--vision-port", vision_port])
    if args.no_pose or args.audio_only:
        command.append("--no-pose")
    if args.posture_cues:
        command.append("--posture-cues")
    print(f"Audio: {audio_port}; camera: {vision_port or 'disabled'}", flush=True)
    os.execv(sys.executable, command)


if __name__ == "__main__":
    main()
