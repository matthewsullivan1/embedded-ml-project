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
  <title>ESP32-S3 Adaptive Speaking Coach — Live Demo</title>
  <style>
    :root {
      --bg: #0f172a; --card: #1e293b; --border: #334155;
      --fg: #f8fafc; --muted: #94a3b8;
      --blue: #38bdf8; --green: #34d399; --amber: #fbbf24; --red: #f87171; --purple: #a78bfa;
    }
    * { box-sizing: border-box; }
    body { margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; background: var(--bg); color: var(--fg); }
    .wrap { max-width: 1120px; margin: 0 auto; padding: 18px; display: flex; flex-direction: column; gap: 14px; }
    .row { display: grid; gap: 14px; grid-template-columns: repeat(auto-fit, minmax(290px, 1fr)); }
    .card { background: var(--card); border: 1px solid var(--border); border-radius: 14px; padding: 16px; }
    .header { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 12px; }
    h1 { margin: 0; font-size: 20px; }
    h2 { margin: 0 0 10px 0; font-size: 13px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.05em; }
    .sub { color: var(--muted); font-size: 13px; margin-top: 4px; }
    .btns { display: flex; flex-wrap: wrap; gap: 7px; align-items: center; }
    button { border: 1px solid var(--border); background: #0f172a; color: var(--fg); padding: 7px 12px; border-radius: 8px; cursor: pointer; font-size: 12px; font-weight: 600; }
    button.primary { background: var(--blue); color: #0f172a; border-color: var(--blue); }
    button.act { background: #065f46; color: #6ee7b7; border-color: #10b981; }
    button.warn { background: #78350f; color: #fde68a; border-color: #f59e0b; }
    button.sm { padding: 4px 8px; font-size: 11px; border-radius: 6px; }
    button:hover { opacity: 0.9; }
    .badge { display: inline-block; padding: 3px 10px; border-radius: 999px; font-size: 11px; font-weight: 700; }
    .b-base { background: #334155; color: #e2e8f0; }
    .b-adapt { background: #065f46; color: #6ee7b7; }
    .b-obs { background: #78350f; color: #fde68a; }
    .big { font-size: 44px; font-weight: 800; line-height: 1.05; font-variant-numeric: tabular-nums; }
    .bar-row { margin-bottom: 9px; }
    .bar-head { display: flex; justify-content: space-between; font-size: 12px; margin-bottom: 4px; font-family: ui-monospace, monospace; }
    .track { height: 9px; background: #0f172a; border-radius: 999px; overflow: hidden; }
    .fill { height: 100%; border-radius: 999px; transition: width 0.15s ease; }
    .stats { display: grid; grid-template-columns: repeat(auto-fit, minmax(140px, 1fr)); gap: 9px; }
    .stat { background: #0f172a; border: 1px solid var(--border); border-radius: 10px; padding: 10px; }
    .stat-k { font-size: 11px; color: var(--muted); }
    .stat-v { font-size: 18px; font-weight: 700; margin-top: 2px; font-variant-numeric: tabular-nums; }
    #cal-banner { display: none; background: #1e3a8a; border: 1px solid var(--blue); border-radius: 12px; padding: 13px 16px; font-size: 14px; font-weight: 600; }
    #alert-pill { font-size: 13px; font-weight: 700; padding: 6px 12px; border-radius: 8px; background: #0f172a; border: 1px solid var(--border); display: inline-block; margin-top: 8px; }
    canvas { width: 100%; height: 120px; display: block; background: #0f172a; border-radius: 10px; border: 1px solid var(--border); }
    table { width: 100%; border-collapse: collapse; font-size: 12px; }
    th, td { padding: 7px 8px; border-bottom: 1px solid var(--border); text-align: left; }
    th { color: var(--muted); font-size: 11px; text-transform: uppercase; }
    #log-box { background: #0f172a; border: 1px solid var(--border); border-radius: 10px; padding: 10px; font-family: ui-monospace, monospace; font-size: 12px; max-height: 150px; overflow-y: auto; line-height: 1.5; color: #cbd5e1; }
  </style>
</head>
<body>
  <div class="wrap">
    <div class="card header">
      <div>
        <h1>ESP32-S3 Adaptive Speaking Coach</h1>
        <div class="sub">
          Profile: <strong id="profile-name" style="color:var(--fg)">user1</strong> |
          <span id="profile-badge" class="badge b-base">GENERAL MODEL</span>
          <span id="obs-badge" class="badge b-obs" style="margin-left:4px">OBSERVATION MODE</span>
          <span id="speed-text" style="margin-left:8px;">Connecting to ESP32-S3...</span>
        </div>
      </div>
      <div class="btns">
        <button id="u1" class="act" onclick="switchProfile('1')">User 1</button>
        <button id="u2" onclick="switchProfile('2')">User 2</button>
        <button id="u3" onclick="switchProfile('3')">User 3</button>
        <button class="primary" onclick="sendCmd('c')">Adapt Voice</button>
        <button onclick="sendCmd('k')">Cancel Cal</button>
        <button id="obs-btn" class="warn" onclick="sendCmd('o')">Toggle Observe</button>
        <button onclick="sendCmd('f')">Save NVS</button>
        <button onclick="sendCmd('r')">Reset Profile</button>
        <button onclick="sendCmd('x')">Reset Stats</button>
      </div>
    </div>

    <div id="cal-banner"></div>

    <div class="row">
      <div class="card">
        <h2>Fluency rating (last 60s)</h2>
        <div style="display:flex; align-items:baseline; gap:12px;">
          <div id="fluency-num" class="big">100</div>
          <div style="color:var(--muted); font-size:16px;">/ 100</div>
          <span id="style-badge" class="badge b-base" style="margin-left:auto;">READY</span>
        </div>
        <div id="alert-pill">Listening...</div>
        <div class="bar-row" style="margin-top:14px;">
          <div class="bar-head"><span>Personalized hesitation risk trend</span><span id="risk-pct">0%</span></div>
          <div class="track"><div id="risk-bar" class="fill" style="width:0%; background:var(--amber);"></div></div>
        </div>
        <div class="bar-row" style="margin-bottom:0;">
          <div class="bar-head"><span>Expressiveness</span><span id="expr-pct">--</span></div>
          <div class="track"><div id="expr-bar" class="fill" style="width:0%; background:var(--purple);"></div></div>
        </div>
      </div>

      <div class="card">
        <h2>Live 1-second probabilities</h2>
        <div class="bar-row"><div class="bar-head"><span>silence</span><span id="p0">0%</span></div><div class="track"><div id="b0" class="fill" style="width:0%; background:#64748b;"></div></div></div>
        <div class="bar-row"><div class="bar-head"><span>speech</span><span id="p1">0%</span></div><div class="track"><div id="b1" class="fill" style="width:0%; background:var(--blue);"></div></div></div>
        <div class="bar-row"><div class="bar-head"><span>uh / vowel filler</span><span id="p2">0%</span></div><div class="track"><div id="b2" class="fill" style="width:0%; background:var(--amber);"></div></div></div>
        <div class="bar-row" style="margin-bottom:0;"><div class="bar-head"><span>um / nasal filler</span><span id="p3">0%</span></div><div class="track"><div id="b3" class="fill" style="width:0%; background:var(--red);"></div></div></div>
      </div>
    </div>

    <div class="card">
      <h2>On-device self-learning telemetry</h2>
      <div class="stats">
        <div class="stat"><div class="stat-k">Confirmed corrections</div><div id="s-corr" class="stat-v">0</div></div>
        <div class="stat"><div class="stat-k">Predictor updates</div><div id="s-pupd" class="stat-v">0</div></div>
        <div class="stat"><div class="stat-k">Base vs pers. risk</div><div id="s-prisk" class="stat-v">0% / 0%</div></div>
        <div class="stat"><div class="stat-k">Preq. Brier (base)</div><div id="s-brier" class="stat-v">--</div></div>
        <div class="stat"><div class="stat-k">Fillers / min</div><div id="s-fpm" class="stat-v">0.0</div></div>
        <div class="stat"><div class="stat-k">"Uh" / "Um"</div><div id="s-uhum" class="stat-v">0 / 0</div></div>
        <div class="stat"><div class="stat-k">Chip inference</div><div id="s-ms" class="stat-v">-- ms</div></div>
      </div>
    </div>

    <div class="row">
      <div class="card">
        <h2>Recent candidate windows (click to correct on-device)</h2>
        <table>
          <thead><tr><th>ID</th><th>Time</th><th>Predicted</th><th>Submit label</th></tr></thead>
          <tbody id="cand-body"><tr><td colspan="4" style="color:var(--muted)">Speak into the XIAO ESP32-S3 mic to record candidate windows...</td></tr></tbody>
        </table>
      </div>
      <div class="card">
        <h2>On-device learning log (delayed outcomes &amp; weight updates)</h2>
        <div id="log-box">Waiting for learning events...</div>
      </div>
    </div>

    <div class="card">
      <h2>Live timeline (bars = class, yellow line = personalized risk trend)</h2>
      <canvas id="timeline" width="1060" height="120"></canvas>
    </div>
  </div>

  <script>
    const history = [];
    const candidates = [];
    const logs = [];
    const MAX_PTS = 200;
    const COLORS = { silence: "#475569", speech: "#38bdf8", uh: "#fbbf24", um: "#f87171" };

    function addLog(text) {
      const ts = new Date().toLocaleTimeString();
      logs.unshift(`[${ts}] ${text}`);
      if (logs.length > 30) logs.pop();
      document.getElementById("log-box").innerHTML = logs.map(l => `<div>${l}</div>`).join("");
    }

    function sendCmd(c) {
      fetch("/cmd?c=" + encodeURIComponent(c), { method: "POST" });
      if (c === "r") {
        candidates.length = 0;
        renderCandidates();
        addLog("Sent reset command for active profile.");
      } else if (c === "f") {
        addLog("Requested NVS flash checkpoint save.");
      }
    }

    function switchProfile(num) {
      candidates.length = 0;
      renderCandidates();
      sendCmd(num);
      addLog(`Switched to user${num}.`);
    }

    async function sendCorrection(eventId, correctClass) {
      const names = ["silence", "speech", "uh", "um"];
      const res = await fetch("/correct", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ event_id: eventId, correct_class: correctClass }),
      });
      if (res.ok) {
        const item = candidates.find(x => x.id === eventId);
        if (item) item.corrected = names[correctClass];
        renderCandidates();
        addLog(`Sent correction: event #${eventId} -> ${names[correctClass]}`);
      }
    }

    function renderCandidates() {
      const tb = document.getElementById("cand-body");
      if (!candidates.length) {
        tb.innerHTML = '<tr><td colspan="4" style="color:var(--muted)">Speak into the XIAO ESP32-S3 mic to record candidate windows...</td></tr>';
        return;
      }
      tb.innerHTML = candidates.slice(0, 8).map(c => `
        <tr>
          <td>#${c.id}</td>
          <td>${(c.t_ms / 1000).toFixed(1)}s</td>
          <td>${c.label}${c.filler ? " (filler)" : ""}</td>
          <td>${c.corrected
            ? `<span class="badge b-adapt">LEARNED: ${c.corrected}</span>`
            : `<button class="sm" onclick="sendCorrection(${c.id},0)">Silence</button>
               <button class="sm" onclick="sendCorrection(${c.id},1)">Speech</button>
               <button class="sm" onclick="sendCorrection(${c.id},2)">UH</button>
               <button class="sm" onclick="sendCorrection(${c.id},3)">UM</button>`
          }</td>
        </tr>`).join("");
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
        banner.style.background = "#1e3a8a";
        banner.style.borderColor = "var(--blue)";
        const progress = (d.captured !== undefined && d.needed) ? ` [${d.captured}/${d.needed} captured]` : "";
        banner.textContent = `Step ${d.step}/${d.total} (${d.class})${progress}: ${d.prompt}`;
        return;
      }
      if (d.type === "cal_failed") {
        banner.style.display = "block";
        banner.style.background = "#7f1d1d";
        banner.style.borderColor = "var(--red)";
        banner.textContent = `Calibration failed (${d.reason}) on ${d.class} [${d.captured}/${d.needed}] — previous profile preserved.`;
        addLog(`Calibration aborted (${d.reason}); existing weights preserved=${d.preserved}.`);
        setTimeout(() => { banner.style.display = "none"; }, 7000);
        return;
      }
      if (d.type === "cal_done") {
        banner.style.display = "block";
        banner.style.background = "#064e3b";
        banner.style.borderColor = "var(--green)";
        banner.textContent = `On-device SGD trained ${d.epochs} epochs in ${d.train_ms} ms (loss ${d.loss_before.toFixed(3)} -> ${d.loss_after.toFixed(3)}), saved=${d.saved}`;
        addLog(`Calibration complete: ${d.epochs} epochs in ${d.train_ms} ms, loss ${d.loss_before.toFixed(3)} -> ${d.loss_after.toFixed(3)}.`);
        setTimeout(() => { banner.style.display = "none"; }, 8000);
        return;
      }
      if (d.type === "correction_applied") {
        addLog(`Adapter updated [${d.profile}] -> ${d.label} | loss ${d.loss_before.toFixed(3)} -> ${d.loss_after.toFixed(3)} | ||dW||=${d.delta_norm.toFixed(4)} | replay=${d.replay}`);
        return;
      }
      if (d.type === "pred_update") {
        document.getElementById("s-brier").textContent = `${d.brier.toFixed(4)} (${d.base_brier.toFixed(4)})`;
        addLog(`Predictor update #${d.updates} [${d.profile}] | forecast=${(d.forecast*100).toFixed(1)}% -> outcome=${d.outcome} | brier=${d.brier.toFixed(4)} (base ${d.base_brier.toFixed(4)})`);
        return;
      }
      if (d.type !== "step") return;

      if (d.profile) {
        document.getElementById("profile-name").textContent = d.profile;
        ["u1", "u2", "u3"].forEach((id, i) => {
          document.getElementById(id).className = (d.profile === "user" + (i + 1)) ? "act" : "";
        });
      }

      const badge = document.getElementById("profile-badge");
      badge.textContent = d.adapted ? "ON-DEVICE SGD ADAPTED" : "GENERAL MODEL";
      badge.className = "badge " + (d.adapted ? "b-adapt" : "b-base");

      const obsBadge = document.getElementById("obs-badge");
      obsBadge.textContent = d.obs ? "OBSERVATION MODE" : "LIVE CUES";
      obsBadge.className = "badge " + (d.obs ? "b-obs" : "b-adapt");
      document.getElementById("obs-btn").className = d.obs ? "warn" : "";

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
      if (d.obs) {
        pill.textContent = `Silent observation (${d.label}) — logging & learning`;
        pill.style.borderColor = "var(--amber)";
        pill.style.color = "var(--amber)";
      } else if (d.filler_event) {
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

      document.getElementById("s-corr").textContent = d.corr ?? 0;
      document.getElementById("s-pupd").textContent = d.pred_upd ?? 0;
      const bRisk = Math.round((d.base_risk ?? 0) * 100);
      const pRisk = Math.round((d.pers_risk ?? 0) * 100);
      document.getElementById("s-prisk").textContent = `${bRisk}% / ${pRisk}%`;
      document.getElementById("s-fpm").textContent = d.fpm.toFixed(1);
      document.getElementById("s-uhum").textContent = `${d.uh} / ${d.um}`;
      document.getElementById("s-ms").textContent = d.ms + " ms";

      if (d.event_id && d.event_id > 0) {
        candidates.unshift({
          id: d.event_id,
          t_ms: d.t_ms || 0,
          label: d.label,
          filler: Boolean(d.filler_event),
          corrected: null,
        });
        if (candidates.length > 24) candidates.pop();
        renderCandidates();
      }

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
            elif parsed.path == "/correct":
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
