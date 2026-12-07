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


def find_default_port() -> str | None:
    matches = sorted(glob.glob("/dev/cu.usbmodem*") + glob.glob("/dev/ttyACM*"))
    return matches[0] if matches else None


def parse_json_line(line: str) -> dict | None:
    prefix = "@JSON "
    idx = line.find(prefix)
    if idx == -1:
        return None
    try:
        return json.loads(line[idx + len(prefix) :].strip())
    except json.JSONDecodeError:
        return None


class SerialHub:
    def __init__(self, port: str, baud: int = 115200):
        self.port = port
        self.baud = baud
        self.ser = serial.Serial(port, baud, timeout=0.5)
        self.lock = threading.Lock()
        self.clients: list[queue.Queue] = []
        self.running = True
        self.thread = threading.Thread(target=self._reader_loop, daemon=True)
        self.thread.start()

    def _reader_loop(self):
        while self.running:
            try:
                raw = self.ser.readline().decode("utf-8", errors="replace")
            except serial.SerialException:
                time.sleep(0.5)
                continue
            if not raw:
                continue
            payload = parse_json_line(raw)
            if payload is None:
                continue
            msg = f"data: {json.dumps(payload)}\n\n".encode("utf-8")
            with self.lock:
                for q in list(self.clients):
                    try:
                        q.put_nowait(msg)
                    except queue.Full:
                        pass

    def subscribe(self) -> queue.Queue:
        q: queue.Queue = queue.Queue(maxsize=64)
        with self.lock:
            self.clients.append(q)
        return q

    def unsubscribe(self, q: queue.Queue) -> None:
        with self.lock:
            if q in self.clients:
                self.clients.remove(q)

    def send_command(self, ch: str) -> None:
        if ch in {"1", "2", "3", "c", "k", "p", "r", "s", "x", "o", "b", "f"}:
            with self.lock:
                self.ser.write(ch.encode("ascii"))

    def send_correction(self, event_id: int, correct_class: int) -> None:
        line = json.dumps({"event_id": int(event_id), "correct_class": int(correct_class)}) + "\n"
        with self.lock:
            self.ser.write(line.encode("utf-8"))

    def close(self) -> None:
        self.running = False
        self.ser.close()


def make_handler(hub: SerialHub):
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
            else:
                self.send_error(404)

    return Handler


def main():
    parser = argparse.ArgumentParser(description="Live web dashboard for ESP32-S3 Speaking Coach")
    parser.add_argument("--port", type=str, default=None, help="USB serial port (auto-detected if omitted)")
    parser.add_argument("--baud", type=int, default=115200)
    parser.add_argument("--http-port", type=int, default=8899)
    args = parser.parse_args()

    port = args.port or find_default_port()
    if not port:
        raise RuntimeError("No ESP32-S3 USB serial port found. Plug in the board or pass --port.")

    print(f"Connecting to ESP32-S3 on {port} (close VS Code Serial Monitor first)...")
    hub = SerialHub(port, args.baud)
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
