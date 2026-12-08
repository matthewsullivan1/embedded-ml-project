import argparse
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


class SerialHub:
    def __init__(self, port: str | None, baud: int = 115200, *, role="audio",
                 on_payload=None, on_disconnect=None):
        self.role = role
        self.on_payload = on_payload
        self.on_disconnect = on_disconnect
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
            ser = serial.Serial(target, self.baud, timeout=0.5, exclusive=True)
            with self.lock:
                if not self.running:
                    ser.close()
                    return False
                self.ser = ser
                self.port = target
            print(f"Connected to {self.role} ESP32-S3 on {target}", flush=True)
            if self.role == "audio":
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
        if ch in {"1", "2", "3", "c", "k", "p", "r", "s", "x", "o", "b", "f", "w"}:
            with self.lock:
                if self.ser is not None:
                    try:
                        self.ser.write(ch.encode("ascii"))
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

    def __init__(self, audio_port, vision_port=None, baud=115200, posture_cues=False):
        self.lock = threading.Lock()
        self.clients = []
        self.engine = CoachFusion(posture_cues=posture_cues)
        self.last_cw_list = None
        self.stop = threading.Event()
        self.audio = SerialHub(audio_port, baud, on_payload=self._audio_packet,
                               on_disconnect=lambda: self._disconnect("audio"))
        self.vision = (SerialHub(vision_port, baud, role="vision", on_payload=self._vision_packet,
                                on_disconnect=lambda: self._disconnect("vision"))
                       if vision_port else None)
        self.thread = threading.Thread(target=self._tick, daemon=True)
        self.thread.start()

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

    def _tick(self):
        while not self.stop.wait(0.25):
            with self.lock:
                self._publish_locked(self.engine.snapshot())

    def subscribe(self):
        client = queue.Queue(maxsize=64)
        with self.lock:
            self.clients.append(client)
            packets = [self.engine.snapshot()]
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
        self.audio.send_command(command)

    def send_correction(self, event_id, correct_class):
        self.audio.send_correction(event_id, correct_class)

    def send_custom_word(self, payload):
        self.audio.send_custom_word(payload)

    def close(self):
        self.stop.set()
        self.audio.close()
        if self.vision:
            self.vision.close()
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
            if parsed.path == "/cmd":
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
            else:
                self.send_error(404)

    return Handler


def main():
    parser = argparse.ArgumentParser(description="Live web dashboard for ESP32-S3 Speaking Coach")
    parser.add_argument("--port", type=str, default=None, help="USB serial port (auto-detected if omitted)")
    parser.add_argument("--baud", type=int, default=115200)
    parser.add_argument("--vision-port", help="Second board's USB port; requires explicit --port for audio")
    parser.add_argument("--posture-cues", action="store_true", help="Enable arms-crossed reminders for open-posture practice")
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
    hub = CoachHub(args.port, args.vision_port, args.baud, args.posture_cues)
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
