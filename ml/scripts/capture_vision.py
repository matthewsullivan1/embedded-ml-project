"""Capture actual 96x96 grayscale camera frames over USB, with session labels."""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
import re
import time

import serial
from PIL import Image

LABELS = ("front_facing", "arms_crossed", "turned_away", "unknown", "looking_down")


def read_preprocessing(port):
    deadline = time.monotonic() + 8
    while time.monotonic() < deadline:
        line = port.readline()
        if line.startswith(b"@JSON "):
            try:
                packet = json.loads(line[6:])
            except (ValueError, UnicodeError):
                continue
            if packet.get("type") == "vision" and packet.get("preprocessing") in {"native-gray96-v1", "rgb565240-gray96-v1"}:
                return packet["preprocessing"]
    raise RuntimeError("Camera does not report a preprocessing version. Upload current vision firmware first.")


def capture_frame(port):
    port.reset_input_buffer()
    port.write(b"j")
    deadline = time.monotonic() + 8
    while time.monotonic() < deadline:
        line = port.readline()
        if not line.startswith(b"@FRAME "):
            continue
        try:
            length, width, height = map(int, line.split()[1:])
        except ValueError as exc:
            raise RuntimeError("Malformed camera frame header") from exc
        if (length, width, height) != (9216, 96, 96):
            raise RuntimeError(f"Unexpected camera frame: {length}, {width}x{height}")
        pixels = port.read(length)
        if len(pixels) != length:
            raise RuntimeError("Incomplete camera frame; close other serial clients and retry")
        if port.read(1) != b"\n":
            raise RuntimeError("Camera frame terminator missing")
        return Image.frombytes("L", (width, height), pixels)
    raise RuntimeError("No camera frame received. Check vision firmware and camera connection.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", required=True)
    parser.add_argument("--session", required=True, help="Independent capture session, e.g. rijul_train_1")
    parser.add_argument("--label", required=True, choices=LABELS)
    parser.add_argument("--count", type=int, default=60)
    parser.add_argument("--interval", type=float, default=0.5)
    parser.add_argument("--output", type=Path, default=Path("ml/datasets/vision"))
    parser.add_argument("--yes", action="store_true", help="Skip the ready prompt")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", args.session):
        parser.error("Session must contain 1–64 letters, numbers, underscores or hyphens")
    if not 1 <= args.count <= 2000 or not 0.1 <= args.interval <= 10:
        parser.error("Use count 1–2000 and interval 0.1–10 seconds")
    destination = args.output / args.session / args.label
    destination.mkdir(parents=True, exist_ok=True)
    print(f"Capturing {args.label} to {destination}. Close Live Studio/serial monitor first.")
    print("Frame your upper body and hands. Vary position slightly; keep the requested state.")
    if not args.yes:
        input("Press Enter when ready. Capture begins after three seconds. ")
    with serial.Serial(args.port, 115200, timeout=3, write_timeout=3, exclusive=True) as port:
        time.sleep(3)
        version = read_preprocessing(port)
        metadata = destination.parent / "session.json"
        if metadata.exists():
            if json.loads(metadata.read_text()).get("preprocessing") != version:
                raise RuntimeError("Preprocessing changed; use a new capture session name")
        elif any(destination.parent.glob("*/*.png")):
            raise RuntimeError("Existing session has unversioned images; use a new session name")
        else:
            metadata.write_text(json.dumps({"preprocessing": version, "created_at": datetime.now(timezone.utc).isoformat()}, indent=2) + "\n")
        for index in range(args.count):
            frame = capture_frame(port)
            name = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%f")
            frame.save(destination / f"{name}.png")
            print(f"{index + 1}/{args.count}", flush=True)
            if index + 1 < args.count:
                time.sleep(args.interval)


if __name__ == "__main__":
    main()
