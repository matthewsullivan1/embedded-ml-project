import argparse
import glob
import json
import queue
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import serial

DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>ESP32-S3 Adaptive Speaking Coach</title>
  <style>
    :root {
      --bg: #0f172a; --card: #1e293b; --border: #334155;
      --fg: #f8fafc; --muted: #94a3b8;
      --blue: #38bdf8; --green: #34d399; --amber: #fbbf24; --red: #f87171; --purple: #a78bfa;
    }
    * { box-sizing: border-box; }
    body { margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; background: var(--bg); color: var(--fg); }
    .wrap { max-width: 1080px; margin: 0 auto; padding: 20px; display: flex; flex-direction: column; gap: 16px; }
    .row { display: grid; gap: 16px; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); }
    .card { background: var(--card); border: 1px solid var(--border); border-radius: 14px; padding: 18px; }
    .header { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 12px; }
    h1 { margin: 0; font-size: 20px; }
    h2 { margin: 0 0 12px 0; font-size: 14px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.05em; }
    .sub { color: var(--muted); font-size: 13px; margin-top: 4px; }
    .btns { display: flex; flex-wrap: wrap; gap: 8px; }
    button { border: 1px solid var(--border); background: #0f172a; color: var(--fg); padding: 8px 14px; border-radius: 8px; cursor: pointer; font-size: 13px; font-weight: 600; }
    button.primary { background: var(--blue); color: #0f172a; border-color: var(--blue); }
    button:hover { opacity: 0.9; }
    .badge { display: inline-block; padding: 3px 10px; border-radius: 999px; font-size: 12px; font-weight: 700; }
    .b-base { background: #334155; color: #e2e8f0; }
    .b-adapt { background: #065f46; color: #6ee7b7; }
    .big { font-size: 46px; font-weight: 800; line-height: 1.05; font-variant-numeric: tabular-nums; }
    .bar-row { margin-bottom: 10px; }
    .bar-head { display: flex; justify-content: space-between; font-size: 13px; margin-bottom: 4px; font-family: ui-monospace, monospace; }
    .track { height: 10px; background: #0f172a; border-radius: 999px; overflow: hidden; }
    .fill { height: 100%; border-radius: 999px; transition: width 0.15s ease; }
    .stats { display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px; }
    .stat { background: #0f172a; border: 1px solid var(--border); border-radius: 10px; padding: 10px; }
    .stat-k { font-size: 11px; color: var(--muted); }
    .stat-v { font-size: 20px; font-weight: 700; margin-top: 2px; font-variant-numeric: tabular-nums; }
    #cal-banner { display: none; background: #1e3a8a; border: 1px solid var(--blue); border-radius: 12px; padding: 14px 18px; font-size: 15px; font-weight: 600; }
    #alert-pill { font-size: 14px; font-weight: 700; padding: 6px 12px; border-radius: 8px; background: #0f172a; border: 1px solid var(--border); display: inline-block; margin-top: 8px; }
    canvas { width: 100%; height: 130px; display: block; background: #0f172a; border-radius: 10px; border: 1px solid var(--border); }
  </style>
</head>
<body>
  <div class="wrap">
    <div class="card header">
      <div>
        <h1>ESP32-S3 Adaptive Speaking Coach</h1>
        <div class="sub">
          On-device DS-CNN + 64-dim voice adaptation + 60-second temporal coach |
          <span id="profile-badge" class="badge b-base">GENERAL MODEL</span>
          <span id="speed-text" style="margin-left:8px;">Waiting for board...</span>
        </div>
      </div>
      <div class="btns">
        <button class="primary" onclick="sendCmd('c')">Adapt to My Voice</button>
        <button onclick="sendCmd('r')">Reset Voice</button>
        <button onclick="sendCmd('x')">Reset 1-Min Stats</button>
      </div>
    </div>

    <div id="cal-banner"></div>

    <div class="row">
      <div class="card">
        <h2>Fluency rating (last 60s)</h2>
        <div class="sub" style="margin-top:-6px; margin-bottom:10px;">Starts at 100. Drops when you say um/uh, freeze mid-sentence, or sound flat.</div>
        <div style="display:flex; align-items:baseline; gap:12px;">
          <div id="fluency-num" class="big">100</div>
          <div style="color:var(--muted); font-size:16px;">/ 100</div>
          <span id="style-badge" class="badge b-base" style="margin-left:auto;">READY</span>
        </div>
        <div id="alert-pill">Listening...</div>
        <div class="bar-row" style="margin-top:16px;">
          <div class="bar-head"><span>Early hesitation risk (stalling / dragging vowels)</span><span id="risk-pct">0%</span></div>
          <div class="track"><div id="risk-bar" class="fill" style="width:0%; background:var(--amber);"></div></div>
        </div>
        <div class="bar-row" style="margin-bottom:0;">
          <div class="bar-head"><span>Expressiveness (0=monotone robot, 100=lively)</span><span id="expr-pct">--</span></div>
          <div class="track"><div id="expr-bar" class="fill" style="width:0%; background:var(--purple);"></div></div>
        </div>
      </div>

      <div class="card">
        <h2>Live 1-second probabilities</h2>
        <div class="bar-row"><div class="bar-head"><span>silence</span><span id="p0">0%</span></div><div class="track"><div id="b0" class="fill" style="width:0%; background:#64748b;"></div></div></div>
        <div class="bar-row"><div class="bar-head"><span>speech</span><span id="p1">0%</span></div><div class="track"><div id="b1" class="fill" style="width:0%; background:var(--blue);"></div></div></div>
        <div class="bar-row"><div class="bar-head"><span>uh</span><span id="p2">0%</span></div><div class="track"><div id="b2" class="fill" style="width:0%; background:var(--amber);"></div></div></div>
        <div class="bar-row"><div class="bar-head"><span>um</span><span id="p3">0%</span></div><div class="track"><div id="b3" class="fill" style="width:0%; background:var(--red);"></div></div></div>
      </div>
    </div>

    <div class="card">
      <h2>60-second delivery summary</h2>
      <div class="stats">
        <div class="stat"><div class="stat-k">Fillers / min</div><div id="s-fpm" class="stat-v">0.0</div></div>
        <div class="stat"><div class="stat-k">"Uh" count</div><div id="s-uh" class="stat-v">0</div></div>
        <div class="stat"><div class="stat-k">"Um" count</div><div id="s-um" class="stat-v">0</div></div>
        <div class="stat"><div class="stat-k">Awkward pauses (>=2s)</div><div id="s-pauses" class="stat-v">0</div></div>
        <div class="stat"><div class="stat-k">Early warnings</div><div id="s-warns" class="stat-v">0</div></div>
        <div class="stat"><div class="stat-k">Chip inference</div><div id="s-ms" class="stat-v">-- ms</div></div>
      </div>
    </div>

    <div class="card">
      <h2>Live 60-second timeline (bars = detected class, yellow line = hesitation risk)</h2>
      <canvas id="timeline" width="1020" height="130"></canvas>
    </div>
  </div>

  <script>
    const history = [];
    const MAX_PTS = 200;
    const COLORS = { silence: "#475569", speech: "#38bdf8", uh: "#fbbf24", um: "#f87171" };

    function sendCmd(c) {
      fetch("/cmd?c=" + encodeURIComponent(c), { method: "POST" });
    }

    function drawTimeline() {
      const canvas = document.getElementById("timeline");
      const ctx = canvas.getContext("2d");
      const w = canvas.width, h = canvas.height;
      ctx.clearRect(0, 0, w, h);
      if (!history.length) return;

      const stepW = w / MAX_PTS;
      history.forEach((pt, i) => {
        const x = i * stepW;
        const barH = Math.max(8, pt.conf * (h - 24));
        ctx.fillStyle = COLORS[pt.label] || "#64748b";
        ctx.fillRect(x, h - barH, Math.max(1, stepW - 1), barH);
      });

      // Overlay hesitation risk curve
      ctx.beginPath();
      ctx.strokeStyle = "#fde047";
      ctx.lineWidth = 2;
      history.forEach((pt, i) => {
        const x = i * stepW + stepW / 2;
        const y = h - 8 - pt.risk * (h - 20);
        if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      });
      ctx.stroke();
    }

    const es = new EventSource("/events");
    es.onmessage = (e) => {
      const d = JSON.parse(e.data);
      const banner = document.getElementById("cal-banner");

      if (d.type === "cal") {
        banner.style.display = "block";
        const progress = (d.captured !== undefined && d.needed) ? ` [${d.captured}/${d.needed} captured]` : "";
        banner.textContent = `Step ${d.step}/${d.total} (${d.class})${progress}: ${d.prompt}`;
        return;
      }
      if (d.type === "cal_done") {
        banner.style.display = "block";
        if (d.train_ms !== undefined && d.loss_before !== undefined) {
          banner.textContent = `On-device SGD trained ${d.epochs} epochs in ${d.train_ms} ms (loss ${d.loss_before.toFixed(3)} -> ${d.loss_after.toFixed(3)}) and saved to ESP32-S3 flash!`;
        } else {
          banner.textContent = "Personal voice & accent adaptation saved to ESP32-S3 flash!";
        }
        setTimeout(() => { banner.style.display = "none"; }, 6000);
        return;
      }
      if (d.type !== "step") return;

      const badge = document.getElementById("profile-badge");
      badge.textContent = d.adapted ? "PERSONAL VOICE ADAPTED" : "GENERAL MODEL";
      badge.className = "badge " + (d.adapted ? "b-adapt" : "b-base");

      document.getElementById("speed-text").textContent = `${d.ms} ms on ESP32-S3`;
      document.getElementById("fluency-num").textContent = Math.round(d.fluency);
      document.getElementById("style-badge").textContent = d.style;

      const riskPct = Math.round(d.risk * 100);
      document.getElementById("risk-pct").textContent = riskPct + "%";
      document.getElementById("risk-bar").style.width = riskPct + "%";

      const exprPct = Math.round(d.express);
      document.getElementById("expr-pct").textContent = exprPct + " / 100";
      document.getElementById("expr-bar").style.width = exprPct + "%";

      d.probs.forEach((p, idx) => {
        const pct = Math.round(p * 100);
        document.getElementById("p" + idx).textContent = pct + "%";
        document.getElementById("b" + idx).style.width = pct + "%";
      });

      const pill = document.getElementById("alert-pill");
      if (d.filler_event) {
        pill.textContent = `FILLER DETECTED: "${d.label.toUpperCase()}"`;
        pill.style.borderColor = "var(--red)";
        pill.style.color = "var(--red)";
      } else if (d.early_warn) {
        pill.textContent = "EARLY WARNING: Slow down & pause cleanly";
        pill.style.borderColor = "var(--amber)";
        pill.style.color = "var(--amber)";
      } else if (d.long_pause) {
        pill.textContent = "LONG PAUSE (>= 2.0s)";
        pill.style.borderColor = "var(--purple)";
        pill.style.color = "var(--purple)";
      } else {
        pill.textContent = `Listening: ${d.label}`;
        pill.style.borderColor = "var(--border)";
        pill.style.color = "var(--fg)";
      }

      document.getElementById("s-fpm").textContent = d.fpm.toFixed(1);
      document.getElementById("s-uh").textContent = d.uh;
      document.getElementById("s-um").textContent = d.um;
      document.getElementById("s-pauses").textContent = d.pauses;
      document.getElementById("s-warns").textContent = d.warns;
      document.getElementById("s-ms").textContent = d.ms + " ms";

      history.push({ label: d.label, conf: Math.max(...d.probs), risk: d.risk });
      if (history.length > MAX_PTS) history.shift();
      drawTimeline();
    };
  </script>
</body>
</html>
"""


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
        if ch in {"c", "r", "s", "x"}:
            with self.lock:
                self.ser.write(ch.encode("ascii"))

    def close(self) -> None:
        self.running = False
        self.ser.close()


def make_handler(hub: SerialHub):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

        def do_GET(self):
            parsed = urlparse(self.path)
            if parsed.path == "/":
                body = DASHBOARD_HTML.encode("utf-8")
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
                params = parse_qs(parsed.query)
                ch = params.get("c", [""])[0]
                hub.send_command(ch)
                self.send_response(204)
                self.end_headers()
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
    print(f"Live dashboard running at: http://127.0.0.1:{args.http_port}")
    print("Press Ctrl+C to stop.")

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down dashboard.")
    finally:
        server.server_close()
        hub.close()


if __name__ == "__main__":
    main()
