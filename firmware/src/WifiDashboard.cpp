#include "WifiDashboard.h"

#include <Arduino.h>
#include <WebServer.h>
#include <WiFi.h>
#include <cstdio>

namespace {
WebServer g_server(80);

const char kDashboardHtml[] PROGMEM = R"HTML(<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>ESP32-S3 Speaking Coach</title>
<style>
:root{--bg:#0f172a;--card:#1e293b;--b:#334155;--fg:#f8fafc;--m:#94a3b8;--bl:#38bdf8;--gn:#34d399;--am:#fbbf24;--rd:#f87171;--pu:#a78bfa}
*{box-sizing:border-box}
body{margin:0;font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;background:var(--bg);color:var(--fg)}
.w{max-width:960px;margin:0 auto;padding:14px;display:flex;flex-direction:column;gap:12px}
.row{display:grid;gap:12px;grid-template-columns:repeat(auto-fit,minmax(260px,1fr))}
.c{background:var(--card);border:1px solid var(--b);border-radius:12px;padding:14px}
.hd{display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:10px}
h1{margin:0;font-size:18px}
h2{margin:0 0 10px 0;font-size:12px;color:var(--m);text-transform:uppercase;letter-spacing:.05em}
.sub{color:var(--m);font-size:12px;margin-top:4px}
.btns{display:flex;flex-wrap:wrap;gap:6px;align-items:center}
button{border:1px solid var(--b);background:#0f172a;color:var(--fg);padding:7px 11px;border-radius:8px;cursor:pointer;font-size:12px;font-weight:600}
button.p{background:var(--bl);color:#0f172a;border-color:var(--bl)}
button.act{background:#065f46;color:#6ee7b7;border-color:#10b981}
.bg{display:inline-block;padding:3px 9px;border-radius:999px;font-size:11px;font-weight:700}
.b0{background:#334155;color:#e2e8f0}.b1{background:#065f46;color:#6ee7b7}
.big{font-size:42px;font-weight:800;line-height:1;font-variant-numeric:tabular-nums}
.br{margin-bottom:9px}
.bh{display:flex;justify-content:space-between;font-size:12px;margin-bottom:3px;font-family:ui-monospace,monospace}
.tr{height:9px;background:#0f172a;border-radius:999px;overflow:hidden}
.fl{height:100%;border-radius:999px;transition:width .15s}
.st{display:grid;grid-template-columns:repeat(auto-fit,minmax(130px,1fr));gap:8px}
.s{background:#0f172a;border:1px solid var(--b);border-radius:9px;padding:9px}
.sk{font-size:10px;color:var(--m)}.sv{font-size:17px;font-weight:700;margin-top:2px;font-variant-numeric:tabular-nums}
#cal{display:none;background:#1e3a8a;border:1px solid var(--bl);border-radius:10px;padding:12px;font-size:14px;font-weight:600}
#al{font-size:13px;font-weight:700;padding:5px 10px;border-radius:8px;background:#0f172a;border:1px solid var(--b);display:inline-block;margin-top:8px}
canvas{width:100%;height:110px;display:block;background:#0f172a;border-radius:9px;border:1px solid var(--b)}
</style>
</head>
<body>
<div class="w">
  <div class="c hd">
    <div>
      <h1>ESP32-S3 Standalone Speaking Coach</h1>
      <div class="sub">
        Profile: <strong id="pr" style="color:var(--fg)">user1</strong> |
        <span id="pb" class="bg b0">GENERAL MODEL</span>
        <span id="sp" style="margin-left:6px">Connecting...</span>
      </div>
    </div>
    <div class="btns">
      <button id="u1" onclick="cmd('1')">User 1</button>
      <button id="u2" onclick="cmd('2')">User 2</button>
      <button id="u3" onclick="cmd('3')">User 3</button>
      <button class="p" onclick="cmd('c')">Adapt Voice (SGD)</button>
      <button onclick="cmd('p')">Pace Baseline (60s)</button>
      <button onclick="cmd('r')">Reset Voice</button>
      <button onclick="cmd('x')">Reset Stats</button>
    </div>
  </div>

  <div id="cal"></div>

  <div class="row">
    <div class="c">
      <h2>Fluency rating (last 60s)</h2>
      <div style="display:flex;align-items:baseline;gap:10px">
        <div id="fl" class="big">100</div>
        <div style="color:var(--m);font-size:15px">/ 100</div>
        <span id="st" class="bg b0" style="margin-left:auto">READY</span>
      </div>
      <div id="al">Listening...</div>
      <div class="br" style="margin-top:12px">
        <div class="bh"><span>Pre-filler risk (ML head)</span><span id="rk">0%</span></div>
        <div class="tr"><div id="rkb" class="fl" style="width:0%;background:var(--am)"></div></div>
      </div>
      <div class="br" style="margin-bottom:0">
        <div class="bh"><span>Expressiveness</span><span id="ex">--</span></div>
        <div class="tr"><div id="exb" class="fl" style="width:0%;background:var(--pu)"></div></div>
      </div>
    </div>
    <div class="c">
      <h2>Live 1-second probabilities</h2>
      <div class="br"><div class="bh"><span>silence</span><span id="p0">0%</span></div><div class="tr"><div id="b0" class="fl" style="width:0%;background:#64748b"></div></div></div>
      <div class="br"><div class="bh"><span>speech</span><span id="p1">0%</span></div><div class="tr"><div id="b1" class="fl" style="width:0%;background:var(--bl)"></div></div></div>
      <div class="br"><div class="bh"><span>uh</span><span id="p2">0%</span></div><div class="tr"><div id="b2" class="fl" style="width:0%;background:var(--am)"></div></div></div>
      <div class="br" style="margin-bottom:0"><div class="bh"><span>um</span><span id="p3">0%</span></div><div class="tr"><div id="b3" class="fl" style="width:0%;background:var(--rd)"></div></div></div>
    </div>
  </div>

  <div class="c">
    <h2>60-second delivery &amp; speaking pace</h2>
    <div class="st">
      <div class="s"><div class="sk">Fillers / min</div><div id="fpm" class="sv">0.0</div></div>
      <div class="s"><div class="sk">"Uh" / "Um"</div><div id="uhum" class="sv">0 / 0</div></div>
      <div class="s"><div class="sk">Pace (syl / s)</div><div id="pace" class="sv">0.0</div></div>
      <div class="s"><div class="sk">Pace baseline</div><div id="pbase" class="sv">Not set</div></div>
      <div class="s"><div class="sk">Pauses (&gt;=2s)</div><div id="pa" class="sv">0</div></div>
      <div class="s"><div class="sk">Early warnings</div><div id="ew" class="sv">0</div></div>
      <div class="s"><div class="sk">Room noise</div><div id="nf" class="sv">--</div></div>
      <div class="s"><div class="sk">Latency / DMA drops</div><div id="ms" class="sv">--</div></div>
    </div>
  </div>

  <div class="c">
    <h2>Live timeline (bars = class, yellow line = pre-filler ML risk)</h2>
    <canvas id="cv" width="900" height="110"></canvas>
  </div>
</div>

<script>
const H=[],M=180,C={silence:"#475569",speech:"#38bdf8",uh:"#fbbf24",um:"#f87171"};
function cmd(c){fetch("/cmd?c="+encodeURIComponent(c),{method:"POST"})}
function draw(){
  const cv=document.getElementById("cv"),x=cv.getContext("2d"),w=cv.width,h=cv.height;
  x.clearRect(0,0,w,h);if(!H.length)return;
  const sw=w/M;
  H.forEach((p,i)=>{const bh=Math.max(6,p.c*(h-20));x.fillStyle=C[p.l]||"#64748b";x.fillRect(i*sw,h-bh,Math.max(1,sw-1),bh)});
  x.beginPath();x.strokeStyle="#fde047";x.lineWidth=2;
  H.forEach((p,i)=>{const px=i*sw+sw/2,py=h-6-p.r*(h-16);i?x.lineTo(px,py):x.moveTo(px,py)});
  x.stroke();
}
async function poll(){
  try{
    const r=await fetch("/status");const d=await r.json();
    if(d.profile){
      document.getElementById("pr").textContent=d.profile;
      ["u1","u2","u3"].forEach((id,i)=>{document.getElementById(id).className=(d.profile==="user"+(i+1))?"act":""});
    }
    const cal=document.getElementById("cal");
    if(d.calibrating){
      cal.style.display="block";
      cal.textContent=`Voice SGD [${d.profile}] Step ${d.cal_step}/${d.cal_total} (${d.cal_class}) [${d.cal_cap}/${d.cal_need}]: ${d.cal_prompt}`;
      return;
    }
    if(d.pace_cal){
      cal.style.display="block";
      cal.textContent=`Learning speaking pace baseline for ${d.profile}... ${d.pace_pct}% (talk normally for 60s)`;
    }else if(d.sgd_ms>0&&d.adapted){
      cal.style.display="block";
      cal.textContent=`On-device SGD [${d.profile}] trained ${d.sgd_ep} epochs in ${d.sgd_ms} ms (loss ${d.sgd_l0.toFixed(3)} -> ${d.sgd_l1.toFixed(3)})`;
    }else{cal.style.display="none"}
    if(!d.ready)return;
    const pb=document.getElementById("pb");
    pb.textContent=d.adapted?"ON-DEVICE SGD ADAPTED":"GENERAL MODEL";
    pb.className="bg "+(d.adapted?"b1":"b0");
    document.getElementById("sp").textContent=`${d.ms} ms on ESP32-S3 | Wi-Fi AP`;
    document.getElementById("fl").textContent=Math.round(d.fluency);
    document.getElementById("st").textContent=d.style;
    const rp=Math.round(d.risk*100);document.getElementById("rk").textContent=rp+"%";document.getElementById("rkb").style.width=rp+"%";
    const ep=Math.round(d.express);document.getElementById("ex").textContent=ep+" / 100";document.getElementById("exb").style.width=ep+"%";
    d.probs.forEach((v,i)=>{const p=Math.round(v*100);document.getElementById("p"+i).textContent=p+"%";document.getElementById("b"+i).style.width=p+"%"});
    const al=document.getElementById("al");
    if(d.filler_event){al.textContent=`FILLER: "${d.label.toUpperCase()}"`;al.style.color="var(--rd)";al.style.borderColor="var(--rd)"}
    else if(d.early_warn){al.textContent="EARLY WARNING: Slow down";al.style.color="var(--am)";al.style.borderColor="var(--am)"}
    else if(d.pace_tip&&d.pace_tip!=="OK"){al.textContent=`PACE TIP: ${d.pace_tip}`;al.style.color="var(--bl)";al.style.borderColor="var(--bl)"}
    else if(d.long_pause){al.textContent="LONG PAUSE (>= 2.0s)";al.style.color="var(--pu)";al.style.borderColor="var(--pu)"}
    else{al.textContent="Listening: "+d.label;al.style.color="var(--fg)";al.style.borderColor="var(--b)"}
    document.getElementById("fpm").textContent=d.fpm.toFixed(1);
    document.getElementById("uhum").textContent=`${d.uh} / ${d.um}`;
    document.getElementById("pace").textContent=d.pace.toFixed(1);
    document.getElementById("pbase").textContent=d.pace_cal?(d.pace_pct+"%"):(d.has_base?(d.base_pace.toFixed(1)+" syl/s"):"Not set");
    document.getElementById("pa").textContent=d.pauses;
    document.getElementById("ew").textContent=d.warns;
    document.getElementById("nf").textContent=Math.round(d.noise);
    document.getElementById("ms").textContent=`${d.ms} ms / ${d.dma}`;
    H.push({l:d.label,c:Math.max(...d.probs),r:d.risk});if(H.length>M)H.shift();draw();
  }catch(e){
    document.getElementById("sp").textContent="Disconnected - retrying...";
  }finally{
    // Only one status request at a time, including while inference/SGD is busy.
    setTimeout(poll,300);
  }
}
poll();
</script>
</body>
</html>)HTML";
}  // namespace

bool WifiDashboard::begin(CommandHandler onCommand) {
    onCommand_ = onCommand;

    WiFi.mode(WIFI_AP);
    if (!WiFi.softAP(kApSsid, kApPass)) {
        Serial.println("WifiDashboard: failed to start Wi-Fi SoftAP.");
        return false;
    }

    g_server.on("/", HTTP_GET, [this]() { handleRoot(); });
    g_server.on("/status", HTTP_GET, [this]() { handleStatus(); });
    g_server.on("/cmd", HTTP_POST, [this]() { handleCmd(); });
    g_server.begin();

    started_ = true;
    Serial.printf(
        "WifiDashboard ready | SSID: %s | PASS: %s | Open: http://%s\n",
        kApSsid,
        kApPass,
        WiFi.softAPIP().toString().c_str()
    );
    return true;
}

void WifiDashboard::handleRoot() {
    g_server.send_P(200, "text/html", kDashboardHtml);
}

void WifiDashboard::handleStatus() {
    // ESP32 flash and RAM share an address space. send_P avoids a temporary
    // heap-allocated String copy of the JSON on every browser poll.
    g_server.sendHeader("Cache-Control", "no-store");
    g_server.send_P(200, "application/json", statusJson_);
}

void WifiDashboard::handleCmd() {
    if (onCommand_ != nullptr && g_server.hasArg("c")) {
        String arg = g_server.arg("c");
        if (arg.length() > 0) {
            onCommand_(arg.charAt(0));
        }
    }
    g_server.send(200, "application/json", "{\"ok\":true}");
}

void WifiDashboard::updateCalibration(const AdapterStatus& st, const char* profileId) {
    snprintf(
        statusJson_,
        sizeof(statusJson_),
        "{\"ready\":false,\"profile\":\"%s\",\"adapted\":%s,\"calibrating\":true,"
        "\"cal_step\":%zu,\"cal_total\":%zu,\"cal_class\":\"%s\","
        "\"cal_cap\":%zu,\"cal_need\":%zu,\"cal_prompt\":\"%s\"}",
        profileId ? profileId : "user1",
        st.calibrated ? "true" : "false",
        st.step,
        st.totalSteps,
        st.className,
        st.captured,
        st.needed,
        st.prompt
    );
}

void WifiDashboard::updateTelemetry(
    const CoachSnapshot& snap,
    const float probs[ModelRunner::kNumClasses],
    const AdapterStatus& st,
    const PaceTelemetry& pace,
    uint32_t inferenceMs,
    uint32_t dmaOverflows,
    bool hasPreFillerHead
) {
    const char* label = ModelRunner::kClassNames[snap.labelIdx];
    snprintf(
        statusJson_,
        sizeof(statusJson_),
        "{\"ready\":true,\"calibrating\":false,\"profile\":\"%s\",\"adapted\":%s,\"ml_prefill\":%s,"
        "\"ms\":%lu,\"dma\":%lu,\"label\":\"%s\","
        "\"probs\":[%.3f,%.3f,%.3f,%.3f],\"risk\":%.3f,\"raw_risk\":%.3f,"
        "\"early_warn\":%s,\"filler_event\":%s,\"long_pause\":%s,"
        "\"fluency\":%.1f,\"express\":%.1f,\"fpm\":%.1f,"
        "\"uh\":%u,\"um\":%u,\"pauses\":%u,\"warns\":%u,\"style\":\"%s\","
        "\"pace\":%.2f,\"base_pace\":%.2f,\"has_base\":%s,\"pace_cal\":%s,"
        "\"pace_pct\":%u,\"pace_tip\":\"%s\",\"noise\":%.1f,"
        "\"sgd_ep\":%zu,\"sgd_ms\":%lu,\"sgd_l0\":%.4f,\"sgd_l1\":%.4f}",
        pace.profileId ? pace.profileId : "user1",
        st.calibrated ? "true" : "false",
        hasPreFillerHead ? "true" : "false",
        static_cast<unsigned long>(inferenceMs),
        static_cast<unsigned long>(dmaOverflows),
        label,
        probs[0], probs[1], probs[2], probs[3],
        snap.hesitationRisk,
        snap.rawPreFillerProb,
        snap.earlyWarning ? "true" : "false",
        snap.newFillerEvent ? "true" : "false",
        snap.longPauseActive ? "true" : "false",
        snap.fluencyScore,
        snap.expressivenessScore,
        snap.fillersPerMin,
        static_cast<unsigned>(snap.uhEvents60s),
        static_cast<unsigned>(snap.umEvents60s),
        static_cast<unsigned>(snap.awkwardPauses60s),
        static_cast<unsigned>(snap.earlyWarnings60s),
        snap.deliveryTag,
        pace.livePaceSps,
        pace.baselinePaceSps,
        pace.hasBaseline ? "true" : "false",
        pace.calibratingPace ? "true" : "false",
        static_cast<unsigned>(pace.paceCalPct),
        pace.paceTip ? pace.paceTip : "OK",
        pace.noiseFloor,
        st.lastEpochs,
        static_cast<unsigned long>(st.lastTrainMs),
        st.lastLossBefore,
        st.lastLossAfter
    );
}

void WifiDashboard::handleClient() {
    if (started_) {
        g_server.handleClient();
    }
}
