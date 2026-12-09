import argparse
import base64
import binascii
import glob
import json
import queue
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import cast
from urllib.parse import parse_qs, urlparse

import serial
from coach_fusion import CoachFusion
from pose_analyzer import PoseAnalyzer


def find_default_port() -> str | None:
    matches = sorted(glob.glob("/dev/cu.usbmodem*") + glob.glob("/dev/ttyACM*"))
    return matches[0] if len(matches) == 1 else None


def parse_json_line(line: str) -> dict | None:
    prefix = "@JSON "
    idx = line.find(prefix)
    if idx == -1:
        return None
    try:
        payload = json.loads(line[idx + len(prefix) :].strip())
        return payload if isinstance(payload, dict) else None
    except json.JSONDecodeError:
        return None


def parse_jpg64_line(line: str) -> bytes | None:
    prefix = "@JPG64 "
    if not line.startswith(prefix):
        return None
    body = line[len(prefix) :].strip()
    if not body:
        return None
    try:
        raw = base64.b64decode(body, validate=True)
    except (binascii.Error, ValueError):
        return None
    return raw if len(raw) >= 16 and raw[:2] == b"\xff\xd8" else None


class SerialHub:
    def __init__(self, port: str | None, baud: int = 115200, *, role="audio",
                 on_payload=None, on_disconnect=None, on_frame=None):
        self.role = role
        self.on_payload = on_payload
        self.on_disconnect = on_disconnect
        self.on_frame = on_frame
        self.requested_port = port
        self.port = port or find_default_port()
        self.baud = baud
        self.ser: serial.Serial | None = None
        self.lock = threading.Lock()
        self.clients: list[queue.Queue] = []
        self.last_cw_list_msg: bytes | None = None
        self.running = True
        self._try_connect()
        self.thread = threading.Thread(target=self._reader_loop, daemon=True)
        self.thread.start()

    def _try_connect(self) -> bool:
        target = self.requested_port or find_default_port()
        if not target:
            return False
        try:
            ser = serial.Serial(target, self.baud, timeout=0.5, write_timeout=0.5, exclusive=True)
            with self.lock:
                if not self.running:
                    ser.close()
                    return False
                self.ser = ser
                self.port = target
            print(f"Connected to {self.role} ESP32-S3 on {target}", flush=True)
            if self.role == "audio":
                self.send_custom_word({"coach_session": 0})
                self.send_command("w")
            return True
        except serial.SerialException:
            return False

    def _reader_loop(self):
        while self.running:
            with self.lock:
                reader = self.ser
            if reader is None:
                if not self._try_connect():
                    time.sleep(1.2)
                continue
            try:
                raw = reader.readline().decode("utf-8", errors="replace")
            except (serial.SerialException, OSError):
                with self.lock:
                    try:
                        if self.ser is not None:
                            self.ser.close()
                    except Exception:
                        pass
                    self.ser = None
                if self.on_disconnect:
                    self.on_disconnect()
                time.sleep(1.0)
                continue
            if not raw:
                continue
            if self.role == "vision" and raw.startswith("@JPG64 "):
                frame_bytes = parse_jpg64_line(raw)
                if frame_bytes is not None and self.on_frame:
                    self.on_frame(frame_bytes)
                continue
            payload = parse_json_line(raw)
            if payload is None:
                continue
            if (payload.get("type") == "vision") != (self.role == "vision"):
                continue
            msg = f"data: {json.dumps(payload)}\n\n".encode("utf-8")
            with self.lock:
                if payload.get("type") == "cw_list":
                    self.last_cw_list_msg = msg
                for q in list(self.clients):
                    try:
                        q.put_nowait(msg)
                    except queue.Full:
                        pass
            if self.on_payload:
                self.on_payload(payload)

    def subscribe(self) -> queue.Queue:
        q: queue.Queue = queue.Queue(maxsize=64)
        with self.lock:
            self.clients.append(q)
            if self.last_cw_list_msg is not None:
                try:
                    q.put_nowait(self.last_cw_list_msg)
                except queue.Full:
                    pass
        # Ask the board for its current custom word list so freshly opened tabs sync immediately
        self.send_command("w")
        return q

    def unsubscribe(self, q: queue.Queue) -> None:
        with self.lock:
            if q in self.clients:
                self.clients.remove(q)

    def send_command(self, ch: str) -> None:
        if self.role != "audio":
            return
        if ch in {"1", "2", "3", "c", "k", "p", "r", "s", "x", "o", "b", "f", "w", "h", "j"}:
            with self.lock:
                if self.ser is not None:
                    try:
                        self.ser.write(ch.encode("ascii"))
                    except (serial.SerialException, OSError):
                        pass

    def send_posture_alert(self, on: bool) -> None:
        """Camera board LED: 'p' keeps it blinking (1.5 s lease), 'q' stops it."""
        if self.role != "vision":
            return
        with self.lock:
            if self.ser is not None:
                try:
                    self.ser.write(b"p" if on else b"q")
                except (serial.SerialException, OSError):
                    pass

    def send_correction(self, event_id: int, correct_class: int) -> None:
        if self.role != "audio":
            return
        line = json.dumps({"event_id": int(event_id), "correct_class": int(correct_class)}) + "\n"
        with self.lock:
            if self.ser is not None:
                try:
                    self.ser.write(line.encode("utf-8"))
                except (serial.SerialException, OSError):
                    pass

    def send_custom_word(self, payload: dict) -> None:
        if self.role != "audio":
            return
        line = json.dumps(payload) + "\n"
        with self.lock:
            if self.ser is not None:
                try:
                    self.ser.write(line.encode("utf-8"))
                except (serial.SerialException, OSError):
                    pass

    def close(self) -> None:
        self.running = False
        self.thread.join(timeout=1.5)
        with self.lock:
            if self.ser is not None:
                self.ser.close()
                self.ser = None


class CoachHub:
    """Two independent readers, one SSE stream; commands always go to audio."""

    def __init__(self, audio_port, vision_port=None, baud=115200, posture_cues=False, pose_enabled=True):
        self.lock = threading.Lock()
        self.control_lock = threading.Lock()
        self.session_owner = None
        self.session_heartbeat = float("-inf")
        self.last_lease = float("-inf")
        self.profile = None
        self.clients = []
        self.engine = CoachFusion(posture_cues=posture_cues)
        self.pose = PoseAnalyzer()
        if not pose_enabled:
            self.pose._load_error = "Companion pose disabled"
        self.last_cw_list = None
        self.stop = threading.Event()
        self.latest_jpg: bytes | None = None
        self.frame_seq = 0
        self.frame_at = float("-inf")
        self.pose_jpg: bytes | None = None
        self.pose_frame_seq = 0
        self.pose_frame_at = float("-inf")
        self._last_haptic_event = None
        self._last_posture_alert = False
        self._last_alert_sent = float("-inf")
        self._last_posture_sent = float("-inf")
        self._last_posture_state = None
        self.frame_cond = threading.Condition()
        self._pose_event = threading.Event()
        self._pending_jpg: bytes | None = None
        self.audio = SerialHub(audio_port, baud, on_payload=self._audio_packet,
                               on_disconnect=lambda: self._disconnect("audio"))
        self.vision = (SerialHub(vision_port, baud, role="vision", on_payload=self._vision_packet,
                                on_disconnect=lambda: self._disconnect("vision"),
                                on_frame=self._vision_frame)
                       if vision_port else None)
        self.pose_thread = threading.Thread(target=self._pose_loop, daemon=True)
        self.pose_thread.start()
        self.thread = threading.Thread(target=self._tick, daemon=True)
        self.thread.start()

    def _snapshot_locked(self):
        snap = self.engine.snapshot()
        has_video = self.latest_jpg is not None and (time.monotonic() - self.frame_at) <= 3.0
        snap["has_video"] = has_video
        snap["frame_seq"] = (self.pose_frame_seq if self.pose_jpg is not None and
                             time.monotonic() - self.pose_frame_at <= 3.0 else self.frame_seq) if has_video else 0
        snap["pose"] = self.pose.snapshot()
        return snap

    def _vision_frame(self, jpg_bytes: bytes):
        with self.frame_cond:
            self.latest_jpg = jpg_bytes
            self.frame_seq += 1
            self.frame_at = time.monotonic()
            self._pending_jpg = jpg_bytes
            self.frame_cond.notify_all()
        self._pose_event.set()

    def _pose_loop(self):
        while not self.stop.is_set():
            if not self._pose_event.wait(timeout=0.5):
                continue
            self._pose_event.clear()
            if self.stop.is_set():
                break
            with self.frame_cond:
                jpg = self._pending_jpg
                self._pending_jpg = None
                frame_at, frame_seq = self.frame_at, self.frame_seq
            if not jpg:
                continue
            with self.lock:
                audio = self.engine.audio
                audio_fresh = audio is not None and (self.engine.clock() - self.engine.audio_at) <= self.engine.STALE_S
                is_speaking = bool(audio_fresh and audio.get("label") in {"speech", "uh", "um"})
                vision = self.engine.vision
                vision_fresh = vision is not None and (self.engine.clock() - self.engine.vision_at) <= self.engine.STALE_S
                compatible = vision_fresh and self.engine.vision_compatible()
                esp_state = vision["state"] if (compatible and vision.get("status") == "ready") else "unknown"
                esp_conf = float(vision["confidence"]) if (compatible and vision.get("status") == "ready") else 0.0
            result = self.pose.analyze_jpeg(jpg, is_speaking=is_speaking, esp_state=esp_state,
                                            esp_confidence=esp_conf, captured_at=frame_at)
            with self.lock:
                self.engine.ingest_pose(result, frame_at, frame_seq)
                with self.frame_cond:
                    self.pose_jpg = jpg if result.get("status") == "ready" else None
                    self.pose_frame_seq = frame_seq if self.pose_jpg is not None else 0
                    self.pose_frame_at = frame_at

    def get_latest_frame(self, expected_seq=None):
        with self.frame_cond:
            if self.latest_jpg is None or (time.monotonic() - self.frame_at) > 5.0:
                return None, 0
            matched = self.pose_jpg is not None and time.monotonic() - self.pose_frame_at <= 3.0
            jpg, seq = (self.pose_jpg, self.pose_frame_seq) if matched else (self.latest_jpg, self.frame_seq)
            return (jpg, seq) if expected_seq is None or expected_seq == seq else (None, 0)

    def wait_next_frame(self, last_seq: int, timeout: float = 2.0):
        with self.frame_cond:
            if self.frame_seq == last_seq:
                self.frame_cond.wait(timeout=timeout)
            if self.latest_jpg is None or self.frame_seq == last_seq:
                return None, last_seq
            return self.latest_jpg, self.frame_seq

    def calibrate_posture(self):
        return self.pose.calibrate_upright()

    def reset_posture_calibration(self):
        self.pose.reset_calibration()

    def _publish_locked(self, packet):
        msg = f"data: {json.dumps(packet, allow_nan=False)}\n\n".encode("utf-8")
        for client in self.clients:
            try:
                client.put_nowait(msg)
            except queue.Full:
                # Drop the oldest message, not the newest status.
                try:
                    client.get_nowait()
                    client.put_nowait(msg)
                except (queue.Empty, queue.Full):
                    pass

    def _audio_packet(self, packet):
        # Firmware JSON is expected to contain finite numbers only.
        try:
            json.dumps(packet, allow_nan=False)
        except (TypeError, ValueError):
            return
        with self.lock:
            if packet.get("type") == "step" and packet.get("profile") != self.profile:
                self.profile = packet.get("profile")
                self.pose.reset_calibration()
                self.pose.clear_live()
                self.engine.clear_pose()
            self.engine.ingest_audio(packet)
            if packet.get("type") == "cw_list":
                self.last_cw_list = packet
            self._publish_locked(packet)

    def _vision_packet(self, packet):
        with self.lock:
            self.engine.ingest_vision(packet)

    def _disconnect(self, source):
        with self.lock:
            self.engine.disconnect(source)
            if source == "audio":
                self.engine.set_session(False)
        if source == "vision":
            self.pose.clear_live()
            self.pose.reset_calibration()
            with self.frame_cond:
                self.latest_jpg = None
                self._pending_jpg = None
                self.pose_jpg = None
                self.pose_frame_seq = 0
                self.frame_cond.notify_all()

    def _tick(self):
        while not self.stop.wait(0.18):
            self.tick_once()

    def tick_once(self):
        # Serialize leases/cues with Pause so an old tick cannot re-arm the board.
        with self.control_lock:
            now = time.monotonic()
            with self.lock:
                if now - self.session_heartbeat > 5.0:
                    self.engine.set_session(False)
                snap = self._snapshot_locked()
                last_ev = self.engine.events[-1] if self.engine.events else None
                trigger = bool(last_ev and last_ev is not self._last_haptic_event
                               and snap["session_active"] and snap["cue"] and not snap["observation_mode"])
                if trigger:
                    self._last_haptic_event = last_ev
                alert = snap["posture_alert"] = self.engine.posture_alert()
                self._publish_locked(snap)
            if now - self.last_lease >= 0.8:
                self.audio.send_custom_word({"coach_session": int(snap["session_active"])})
                self.last_lease = now
            posture = self.engine.posture_state()
            if posture != self._last_posture_state or now - self._last_posture_sent >= 0.5:
                self.audio.send_custom_word({"posture": posture})
                self._last_posture_state = posture
                self._last_posture_sent = now
            # Camera-board posture light: refresh while on (board lease 1.5 s), one 'q' when fixed.
            if self.vision and (alert != self._last_posture_alert or (alert and now - self._last_alert_sent >= 0.5)):
                self.vision.send_posture_alert(alert)
                self._last_posture_alert = alert
                self._last_alert_sent = now
            if trigger:
                self.audio.send_command("j")

    def session_action(self, action, owner):
        if action not in {"start", "heartbeat", "pause", "end"} or not isinstance(owner, str) or not 1 <= len(owner) <= 64:
            return False, "Invalid session request."
        with self.control_lock:
            with self.lock:
                if self.engine.session_active and self.session_owner != owner:
                    return False, "A session is active in another dashboard tab."
                if action == "start":
                    audio = self.engine.audio
                    if (not audio or self.engine.clock() - self.engine.audio_at > self.engine.STALE_S
                            or audio.get("session_control") != 1):
                        return False, "Connect the speech board with session-control firmware before starting."
                    self.session_owner = owner
                    self.session_heartbeat = time.monotonic()
                    self.engine.set_session(True)
                elif action == "heartbeat":
                    if not self.engine.session_active or self.session_owner != owner:
                        return False, "Session is paused. Press Resume to continue."
                    self.session_heartbeat = time.monotonic()
                elif action == "end":
                    self.engine.set_session(False)
                else:
                    self.engine.set_session(False)
                active = self.engine.session_active
            self.audio.send_custom_word({"coach_session": int(active), "coach_end": int(action == "end")})
            self.last_lease = time.monotonic()
        return True, "Session running." if active else "Coaching paused."

    def subscribe(self):
        client = queue.Queue(maxsize=64)
        with self.lock:
            self.clients.append(client)
            packets = [self._snapshot_locked()]
            if self.last_cw_list:
                packets.append(self.last_cw_list)
            for packet in packets:
                client.put_nowait(f"data: {json.dumps(packet)}\n\n".encode("utf-8"))
        self.audio.send_command("w")
        return client

    def unsubscribe(self, client):
        with self.lock:
            if client in self.clients:
                self.clients.remove(client)

    def send_command(self, command):
        with self.control_lock:
            if command in {"h", "j"}:
                with self.lock:
                    snap = self.engine.snapshot()
                    if not snap["session_active"] or snap["observation_mode"]:
                        return
            self.audio.send_command(command)

    def send_correction(self, event_id, correct_class):
        self.audio.send_correction(event_id, correct_class)

    def send_custom_word(self, payload):
        self.audio.send_custom_word(payload)

    def close(self):
        self.stop.set()
        with self.control_lock:
            self.audio.send_custom_word({"coach_session": 0})
        self._pose_event.set()
        with self.frame_cond:
            self.frame_cond.notify_all()
        self.audio.close()
        if self.vision:
            self.vision.close()
        self.pose_thread.join(timeout=2)
        self.thread.join(timeout=2)


def make_handler(hub):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

        def _is_same_origin(self) -> bool:
            port = cast(ThreadingHTTPServer, self.server).server_port
            allowed_origins = {f"http://127.0.0.1:{port}", f"http://localhost:{port}"}
            return self.headers.get("Origin") in allowed_origins

        def do_GET(self):
            parsed = urlparse(self.path)
            if parsed.path == "/":
                body = Path(__file__).with_name("live_dashboard.html").read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif parsed.path == "/vision/frame.jpg":
                seq = parse_qs(parsed.query).get("s", [None])[0]
                jpg, _ = hub.get_latest_frame(expected_seq=int(seq) if seq and seq.isdigit() else None)
                if not jpg:
                    self.send_response(204)
                    self.end_headers()
                    return
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(jpg)))
                self.end_headers()
                self.wfile.write(jpg)
            elif parsed.path == "/vision/stream":
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.send_header("Cache-Control", "no-cache, no-store, must-revalidate")
                self.send_header("Connection", "keep-alive")
                self.end_headers()
                last_seq = 0
                try:
                    jpg, last_seq = hub.get_latest_frame()
                    if jpg:
                        header = (
                            f"--frame\r\nContent-Type: image/jpeg\r\n"
                            f"Content-Length: {len(jpg)}\r\n\r\n"
                        ).encode("ascii")
                        self.wfile.write(header + jpg + b"\r\n")
                        self.wfile.flush()
                    while not hub.stop.is_set():
                        jpg, new_seq = hub.wait_next_frame(last_seq, timeout=2.0)
                        if jpg and new_seq != last_seq:
                            last_seq = new_seq
                            header = (
                                f"--frame\r\nContent-Type: image/jpeg\r\n"
                                f"Content-Length: {len(jpg)}\r\n\r\n"
                            ).encode("ascii")
                            self.wfile.write(header + jpg + b"\r\n")
                            self.wfile.flush()
                except Exception:
                    pass
            elif parsed.path == "/events":
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "keep-alive")
                self.end_headers()
                q = hub.subscribe()
                try:
                    while True:
                        msg = q.get(timeout=15.0)
                        self.wfile.write(msg)
                        self.wfile.flush()
                except Exception:
                    pass
                finally:
                    hub.unsubscribe(q)
            else:
                self.send_error(404)

        def do_POST(self):
            parsed = urlparse(self.path)
            if parsed.path == "/session":
                if not self._is_same_origin():
                    self.send_error(403, "Same-origin dashboard request required")
                    return
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                    if not 0 < length <= 2048:
                        raise ValueError("Invalid request size")
                    request = json.loads(self.rfile.read(length))
                    ok, message = hub.session_action(request.get("action"), request.get("owner"))
                except (ValueError, AttributeError, TypeError):
                    ok, message = False, "Invalid session request."
                body = json.dumps({"ok": ok, "message": message}).encode()
                self.send_response(200 if ok else 409)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif parsed.path == "/cmd":
                if not self._is_same_origin():
                    self.send_error(403, "Same-origin dashboard request required")
                    return
                params = parse_qs(parsed.query)
                ch = params.get("c", [""])[0]
                hub.send_command(ch)
                self.send_response(204)
                self.end_headers()
            elif parsed.path == "/correct":
                if not self._is_same_origin():
                    self.send_error(403, "Same-origin dashboard request required")
                    return
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length).decode("utf-8", errors="replace")
                try:
                    body = json.loads(raw)
                    ev_id = int(body["event_id"])
                    cls = int(body["correct_class"])
                    if ev_id > 0 and 0 <= cls < 4:
                        hub.send_correction(ev_id, cls)
                        self.send_response(200)
                        self.send_header("Content-Type", "application/json")
                        self.end_headers()
                        self.wfile.write(b'{"ok":true}')
                        return
                except Exception:
                    pass
                self.send_response(400)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"ok":false}')
            elif parsed.path == "/custom-word":
                if not self._is_same_origin():
                    self.send_error(403, "Same-origin dashboard request required")
                    return
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length).decode("utf-8", errors="replace")
                try:
                    body = json.loads(raw)
                    action = str(body.get("action", "")).strip().lower()
                    if action == "enroll":
                        word = str(body.get("word", "")).strip()[:15]
                        if len(word) >= 2:
                            hub.send_custom_word({"cw_action": "enroll", "word": word})
                            self.send_response(200)
                            self.send_header("Content-Type", "application/json")
                            self.end_headers()
                            self.wfile.write(b'{"ok":true}')
                            return
                    elif action in {"cancel", "list"}:
                        hub.send_custom_word({"cw_action": action})
                        self.send_response(200)
                        self.send_header("Content-Type", "application/json")
                        self.end_headers()
                        self.wfile.write(b'{"ok":true}')
                        return
                    elif action in {"delete", "fp", "missed"}:
                        slot = int(body["slot"])
                        if 0 <= slot < 3:
                            hub.send_custom_word({"cw_action": action, "slot": slot})
                            self.send_response(200)
                            self.send_header("Content-Type", "application/json")
                            self.end_headers()
                            self.wfile.write(b'{"ok":true}')
                            return
                    elif action == "toggle":
                        slot = int(body["slot"])
                        enabled = 1 if body.get("enabled") else 0
                        if 0 <= slot < 3:
                            hub.send_custom_word({"cw_action": "toggle", "slot": slot, "enabled": enabled})
                            self.send_response(200)
                            self.send_header("Content-Type", "application/json")
                            self.end_headers()
                            self.wfile.write(b'{"ok":true}')
                            return
                except Exception:
                    pass
                self.send_response(400)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"ok":false}')
            elif parsed.path == "/vision/calibrate-posture":
                if not self._is_same_origin():
                    self.send_error(403, "Same-origin dashboard request required")
                    return
                ok, message = hub.calibrate_posture()
                body = json.dumps({"ok": ok, "message": message}).encode("utf-8")
                self.send_response(200 if ok else 400)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif parsed.path == "/vision/reset-posture":
                if not self._is_same_origin():
                    self.send_error(403, "Same-origin dashboard request required")
                    return
                hub.reset_posture_calibration()
                body = b'{"ok":true,"message":"Upright posture baseline cleared."}'
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            else:
                self.send_error(404)

    return Handler


def main():
    parser = argparse.ArgumentParser(description="Live web dashboard for ESP32-S3 Speaking Coach")
    parser.add_argument("--port", type=str, default=None, help="USB serial port (auto-detected if omitted)")
    parser.add_argument("--baud", type=int, default=115200)
    parser.add_argument("--vision-port", help="Second board's USB port; requires explicit --port for audio")
    parser.add_argument("--posture-cues", action="store_true", help="Enable arms-crossed reminders for open-posture practice")
    parser.add_argument("--no-pose", action="store_true", help="Disable optional laptop pose inference")
    parser.add_argument("--http-port", type=int, default=8899)
    args = parser.parse_args()
    if args.vision_port and not args.port:
        parser.error("Use --port AUDIO_PORT with --vision-port VISION_PORT to identify both boards safely")
    if args.vision_port and args.port.replace('/dev/tty.', '/dev/cu.') == args.vision_port.replace('/dev/tty.', '/dev/cu.'):
        parser.error("Audio and vision must use different USB ports")

    port = args.port or find_default_port()
    if port:
        print(f"Connecting to ESP32-S3 on {port} (close VS Code Serial Monitor first)...", flush=True)
    else:
        print("Waiting for ESP32-S3 USB connection (will auto-connect when plugged in)...", flush=True)
    hub = CoachHub(args.port, args.vision_port, args.baud, args.posture_cues, pose_enabled=not args.no_pose)
    server = ThreadingHTTPServer(("127.0.0.1", args.http_port), make_handler(hub))
    print(f"Live dashboard running at: http://127.0.0.1:{args.http_port}", flush=True)
    print("Press Ctrl+C to stop.", flush=True)

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down dashboard.")
    finally:
        server.server_close()
        hub.close()


if __name__ == "__main__":
    main()
