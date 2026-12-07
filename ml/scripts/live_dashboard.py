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

DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>ESP32-S3 Adaptive Speaking Coach</title>
  <style>
    :root { --bg:#08050e; --panel:#170c29; --edge:#443466; --fg:#f0ebff; --muted:#bda5db; --purple:#875cff; --light:#d9ccff; --red:#ff889b; color-scheme:dark; }
    * { box-sizing:border-box; }
    body { margin:0; min-height:100vh; font:14px/1.45 "Plus Jakarta Sans",system-ui,sans-serif; color:var(--fg); background:radial-gradient(60% 50% at 70% 0,rgba(111,66,255,.22),transparent 70%),#08050e; }
    button { font:inherit; cursor:pointer; }
    button:focus-visible { outline:2px solid var(--light); outline-offset:3px; }
    .app { display:grid; grid-template-columns:224px minmax(0,1fr); min-height:100vh; }
    .side { display:flex; flex-direction:column; padding:20px 14px; background:linear-gradient(#170c29,#08050e); border-right:1px solid #34244b; }
    .logo { font-size:19px; font-weight:700; padding:4px 10px 28px; }
    .logo i { display:inline-block; width:24px; height:24px; margin-right:10px; vertical-align:-6px; border-radius:9px; background:radial-gradient(circle at 30% 25%,white 0 5%,#a17bff 28%,#6f42ff 70%); box-shadow:0 0 18px #6f42ff; }
    .nav { padding:12px; border-radius:13px; background:linear-gradient(135deg,#5636a0,#32205a); font-weight:600; }
    .sidefoot { margin-top:auto; display:grid; gap:12px; }
    .device,.profile { padding:12px; border-radius:13px; background:#21143a; }
    .device { font:12px ui-monospace,monospace; color:var(--light); }
    .device:before { content:""; display:inline-block; width:8px; height:8px; margin-right:9px; border-radius:50%; background:var(--red); }
    .device.live:before { background:#8cf0c0; }
    .profile small { display:block; color:var(--muted); }
    main { min-width:0; max-width:1300px; width:100%; margin:auto; padding:28px; }
    .heading { display:flex; justify-content:space-between; align-items:center; gap:14px; margin-bottom:20px; }
    h1 { margin:0; font-size:30px; line-height:1.1; letter-spacing:-.03em; }
    .heading p,.hint { color:var(--muted); margin:5px 0 0; }
    .pill { padding:8px 13px; border-radius:30px; background:#312050; color:var(--light); white-space:nowrap; font:12px ui-monospace,monospace; }
    .layout { display:grid; grid-template-columns:minmax(0,2fr) minmax(270px,1fr); gap:16px; align-items:start; }
    .left,.right { display:grid; gap:16px; min-width:0; }
    .card { padding:20px; border-radius:22px; background:linear-gradient(160deg,rgba(45,27,74,.9),rgba(27,14,46,.94)); border:1px solid rgba(189,165,255,.12); box-shadow:0 14px 34px rgba(0,0,0,.25); }
    .card h2 { margin:0 0 16px; font-size:16px; }
    .stage { position:relative; min-height:390px; display:flex; flex-direction:column; align-items:center; justify-content:center; gap:18px; overflow:hidden; background:radial-gradient(50% 50% at 50% 60%,rgba(111,66,255,.32),transparent 75%),#0b0714; }
    .stage-label { position:absolute; top:20px; left:20px; font:12px ui-monospace,monospace; text-transform:uppercase; letter-spacing:.08em; color:var(--light); }
    .stage strong { font-size:34px; text-transform:capitalize; }
    .stage .hint { position:absolute; bottom:18px; text-align:center; padding:0 15px; }
    .bubble-zone { position:relative; display:grid; place-items:center; height:62px; width:100%; }
    .filler-bubbles { display:flex; justify-content:center; gap:8px; }
    .filler-bubble { display:grid; place-items:center; width:48px; height:48px; border-radius:50%; background:#875cff; color:#fff; border:2px solid #d9ccff; box-shadow:0 10px 25px rgba(0,0,0,.35); font-size:17px; font-weight:700; }
    .pop-label { position:absolute; color:var(--light); font-size:22px; font-weight:700; }
    .pop-label[hidden] { display:none; }
    .activity { display:flex; align-items:center; justify-content:center; gap:13px; height:150px; width:100%; }
    .activity span { width:16%; max-width:65px; min-height:10px; height:10px; border-radius:35px; background:linear-gradient(180deg,#f0ebff,#875cff 30%,#4b2f97 75%,#bda5ff); box-shadow:0 0 22px rgba(135,92,255,.5); transition:height .25s; }
    .metrics { display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:16px; }
    .metric small { display:block; margin-bottom:4px; color:var(--muted); }
    .metric strong { font-size:26px; font-variant-numeric:tabular-nums; }
    .bar-row { display:grid; grid-template-columns:52px 1fr 45px; align-items:center; gap:10px; margin:12px 0; }
    .bar-row small { color:var(--muted); }
    .track { height:6px; border-radius:6px; background:#100719; overflow:hidden; }
    .fill { display:block; width:0; height:100%; background:linear-gradient(90deg,#6f42ff,#bda5ff); transition:width .3s; }
    .bar-row em { font:12px ui-monospace,monospace; font-style:normal; text-align:right; }
    .note { color:var(--light); margin:10px 0 0; }
    .btns { display:flex; flex-wrap:wrap; gap:8px; margin-top:16px; }
    .btns button { padding:8px 12px; color:var(--fg); background:#30204e; border:1px solid var(--edge); border-radius:9px; }
    .btns .primary { background:var(--purple); border-color:var(--purple); }
    .btns button:disabled { opacity:.5; cursor:not-allowed; }
    canvas { display:block; width:100%; height:130px; background:#100719; border-radius:10px; }
    #cal-banner { display:none; margin-bottom:16px; border-color:var(--purple); }
    .alert { margin:0; color:var(--light); }
    @media(max-width:900px) { .app { grid-template-columns:1fr; } .side { flex-direction:row; align-items:center; gap:16px; padding:12px 16px; } .logo { padding:0; } .nav { display:none; } .sidefoot { margin-left:auto; display:flex; } .profile { display:none; } main { padding:18px; } .layout { grid-template-columns:1fr; } }
    @media(max-width:530px) { .heading { align-items:flex-start; flex-direction:column; } .stage { min-height:430px; padding-top:42px; } .stage .hint { position:static; margin:0; } .filler-bubbles { gap:5px; } .filler-bubble { width:42px; height:42px; font-size:15px; } .metrics { gap:8px; } .metric strong { font-size:21px; } .side { gap:6px; } }
    @media(prefers-reduced-motion:reduce) { .activity span,.fill { transition:none; } }
  </style>
</head>
<body>
  <div class="app">
    <aside class="side" aria-label="Dashboard">
      <div class="logo"><i aria-hidden="true"></i>Fluent</div>
      <div class="nav" aria-current="page">Live</div>
      <div class="sidefoot">
        <div id="device" class="device" role="status">DEVICE OFFLINE</div>
        <div class="profile"><strong id="profile-side">—</strong><small>Active device profile</small></div>
      </div>
    </aside>
    <main>
      <header class="heading"><div><h1>Live Studio</h1><p>Listening for speech patterns in real time</p></div><span class="pill" id="mode">WAITING FOR DEVICE</span></header>
      <div id="cal-banner" class="card" role="status"></div>
      <div class="layout">
        <div class="left">
          <section class="card stage" aria-label="Live detection">
            <span class="stage-label">Detected class · device model</span>
            <div class="activity" aria-label="Class confidence, not a microphone waveform"><span id="a0"></span><span id="a1"></span><span id="a2"></span><span id="a3"></span></div>
            <div class="bubble-zone"><div id="filler-bubbles" class="filler-bubbles" aria-label="Detected filler words"></div><span id="pop-label" class="pop-label" role="status" hidden>Pop! Five fillers detected</span></div>
            <strong id="detected">Waiting for device</strong>
            <p class="hint">Bars show model confidence for silence, speech, uh, and um. No raw audio leaves the device.</p>
          </section>
          <section class="card" aria-label="Speech metrics"><h2>Speaking metrics</h2>
            <div class="metrics">
              <div class="metric"><small>Pace</small><strong id="pace">—</strong></div>
              <div class="metric"><small>Fillers / min</small><strong id="fpm">—</strong></div>
              <div class="metric"><small>Fluency / 100</small><strong id="fluency">—</strong></div>
              <div class="metric"><small>Inference latency</small><strong id="latency">—</strong></div>
            </div>
          </section>
          <section class="card"><h2>Delivery signals</h2>
            <div class="metrics"><div class="metric"><small>Hesitation risk</small><strong id="risk">—</strong></div><div class="metric"><small>Expressiveness / 100</small><strong id="express">—</strong></div></div>
            <p class="note">Delivery style: <span id="style">—</span></p>
            <p class="hint">Recent detections; line shows hesitation risk.</p>
            <canvas id="timeline" width="640" height="130" role="img" aria-label="Recent detected classes and hesitation risk"></canvas>
          </section>
        </div>
        <div class="right">
          <section class="card"><h2>Current detection</h2>
            <div class="bar-row"><small>silence</small><div class="track"><i class="fill" id="b0"></i></div><em id="p0">—</em></div>
            <div class="bar-row"><small>speech</small><div class="track"><i class="fill" id="b1"></i></div><em id="p1">—</em></div>
            <div class="bar-row"><small>uh</small><div class="track"><i class="fill" id="b2"></i></div><em id="p2">—</em></div>
            <div class="bar-row"><small>um</small><div class="track"><i class="fill" id="b3"></i></div><em id="p3">—</em></div>
          </section>
          <section class="card"><h2>Detected patterns</h2>
            <div class="metrics">
              <div class="metric"><small>Uh</small><strong id="uh">—</strong></div><div class="metric"><small>Um</small><strong id="um">—</strong></div>
              <div class="metric"><small>Long pauses</small><strong id="pauses">—</strong></div><div class="metric"><small>Early warnings</small><strong id="warns">—</strong></div>
            </div>
          </section>
          <section class="card"><h2>Personal profile</h2><div class="metric"><small>Active ESP32 profile</small><strong id="profile">—</strong></div>
            <p class="note" id="pace-tip">Pace guidance appears when the device reports it.</p>
            <p class="hint">Saved baseline is not included in the USB telemetry stream.</p>
            <div class="btns"><button type="button" class="primary" data-command="c" disabled>Adapt to My Voice</button><button type="button" data-command="r" disabled>Reset Voice</button><button type="button" data-command="x" disabled>Reset 1-Min Stats</button></div>
          </section>
          <p class="alert" id="alert" aria-live="polite">Connect the ESP32 over USB to see live readings.</p>
        </div>
      </div>
    </main>
  </div>

  <script>
    const history = [];
    const MAX_PTS = 200;
    const COLORS = { silence:"#5d4a7e", speech:"#875cff", uh:"#d9ccff", um:"#ff889b" };
    function drawTimeline() {
      const canvas = $("timeline"), ctx = canvas.getContext("2d"), w = canvas.width, h = canvas.height;
      ctx.clearRect(0, 0, w, h);
      const step = w / MAX_PTS;
      history.forEach((pt, i) => {
        const height = Math.max(8, pt.conf * (h - 24));
        ctx.fillStyle = COLORS[pt.label] || "#5d4a7e";
        ctx.fillRect(i * step, h - height, Math.max(1, step - 1), height);
      });
      if (!history.length) return;
      ctx.beginPath(); ctx.strokeStyle = "#d9ccff"; ctx.lineWidth = 2;
      history.forEach((pt, i) => {
        const x = i * step + step / 2, y = h - 8 - pt.risk * (h - 20);
        if (i) ctx.lineTo(x, y); else ctx.moveTo(x, y);
      });
      ctx.stroke();
    }
    const es = new EventSource("/events");
    const $ = (id) => document.getElementById(id);
    const bubbles = $("filler-bubbles");
    let lastReading = 0;
    let popTimer;
    let labelTimer;
    function popBubbles() {
      clearTimeout(popTimer);
      bubbles.replaceChildren();
      $("pop-label").hidden = false;
      clearTimeout(labelTimer);
      labelTimer = setTimeout(() => { $("pop-label").hidden = true; }, 1000);
    }
    document.querySelectorAll("[data-command]").forEach(button => button.addEventListener("click", async () => {
      const command = button.dataset.command;
      if (command !== "c" && !confirm(command === "r" ? "Erase the saved voice adaptation on the ESP32?" : "Clear the current 1-minute stats?")) return;
      try {
        const response = await fetch("/cmd?c=" + command, { method:"POST" });
        if (!response.ok) throw new Error("Device command failed");
      } catch { $("alert").textContent = "Could not send command to the ESP32."; }
    }));
    function disconnected() {
      $("device").classList.remove("live");
      $("device").textContent = "DEVICE OFFLINE";
      $("mode").textContent = "WAITING FOR DEVICE";
      $("detected").textContent = "Waiting for device";
      $("alert").textContent = "Connect the ESP32 over USB to see live readings.";
      ["pace", "fpm", "fluency", "latency", "uh", "um", "pauses", "warns", "profile", "profile-side", "risk", "express", "style"].forEach(id => $(id).textContent = "—");
      $("pace-tip").textContent = "Pace guidance appears when the device reports it.";
      for (let i = 0; i < 4; i++) { $("p" + i).textContent = "—"; $("b" + i).style.width = "0"; $("a" + i).style.height = "10px"; }
      history.length = 0;
      drawTimeline();
      $("cal-banner").style.display = "none";
      clearTimeout(popTimer);
      clearTimeout(labelTimer);
      bubbles.replaceChildren();
      $("pop-label").hidden = true;
      document.querySelectorAll("[data-command]").forEach(button => button.disabled = true);
    }
    setInterval(() => { if (Date.now() - lastReading > 4000) disconnected(); }, 1000);
    es.onerror = disconnected;
    es.onmessage = (e) => {
      let d;
      try { d = JSON.parse(e.data); } catch { return; }
      lastReading = Date.now();
      $("device").classList.add("live");
      $("device").textContent = "DEVICE CONNECTED";
      const banner = $("cal-banner");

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
      if (d.type !== "step" || !Array.isArray(d.probs) || d.probs.length !== 4) return;
      if (d.filler_event && (d.label === "uh" || d.label === "um")) {
        if (bubbles.children.length === 5) popBubbles();
        const bubble = document.createElement("span");
        bubble.className = "filler-bubble";
        bubble.textContent = d.label;
        bubbles.append(bubble);
        if (bubbles.children.length === 5) popTimer = setTimeout(popBubbles, 650);
      }
      document.querySelectorAll("[data-command]").forEach(button => button.disabled = false);
      $("mode").textContent = d.adapted ? "PERSONAL VOICE" : "GENERAL MODEL";
      $("profile").textContent = $("profile-side").textContent = d.profile || "—";
      $("detected").textContent = d.label || "—";
      $("pace").textContent = Number.isFinite(d.pace) ? d.pace.toFixed(2) + " syll/s" : "—";
      $("pace-tip").textContent = d.pace_tip || "No pace guidance available.";
      $("fpm").textContent = Number.isFinite(d.fpm) ? d.fpm.toFixed(1) : "—";
      $("fluency").textContent = Number.isFinite(d.fluency) ? Math.round(d.fluency) : "—";
      $("latency").textContent = Number.isFinite(d.ms) ? d.ms + " ms" : "—";
      $("risk").textContent = Number.isFinite(d.risk) ? Math.round(d.risk * 100) + "%" : "—";
      $("express").textContent = Number.isFinite(d.express) ? Math.round(d.express) : "—";
      $("style").textContent = d.style || "—";
      ["uh", "um", "pauses", "warns"].forEach(id => $(id).textContent = d[id] ?? "—");
      d.probs.forEach((p, i) => {
        const pct = Number.isFinite(p) ? Math.max(0, Math.min(100, Math.round(p * 100))) : 0;
        $("p" + i).textContent = Number.isFinite(p) ? pct + "%" : "—";
        $("b" + i).style.width = pct + "%";
        $("a" + i).style.height = Math.max(10, pct * 1.4) + "px";
      });
      history.push({ label:d.label, conf:Math.max(...d.probs), risk:Number.isFinite(d.risk) ? d.risk : 0 });
      if (history.length > MAX_PTS) history.shift();
      drawTimeline();
      $("alert").textContent = d.filler_event ? `Filler detected: ${d.label}` : d.early_warn ? "Early hesitation warning" : d.long_pause ? "Long pause detected" : `Listening: ${d.label}`;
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
                port = cast(ThreadingHTTPServer, self.server).server_port
                allowed_origins = {f"http://127.0.0.1:{port}", f"http://localhost:{port}"}
                if self.headers.get("Origin") not in allowed_origins:
                    self.send_error(403, "Same-origin dashboard request required")
                    return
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
