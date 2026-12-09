#include "WifiDashboard.h"

#include <Arduino.h>
#include <WebServer.h>
#include <WiFi.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace {
WebServer g_server(80);

bool parseJsonUint(const char* json, const char* key, uint32_t& outVal) {
    if (!json || !key) return false;
    const char* pos = strstr(json, key);
    if (!pos) return false;
    pos = strchr(pos, ':');
    if (!pos) return false;
    pos++;
    while (*pos == ' ' || *pos == '\t') pos++;
    if (*pos < '0' || *pos > '9') return false;
    char* endPtr = nullptr;
    const unsigned long val = strtoul(pos, &endPtr, 10);
    if (endPtr == pos) return false;
    outVal = static_cast<uint32_t>(val);
    return true;
}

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
.w{max-width:980px;margin:0 auto;padding:14px;display:flex;flex-direction:column;gap:12px}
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
button.warn{background:#78350f;color:#fde68a;border-color:#f59e0b}
button.sm{padding:3px 7px;font-size:11px;border-radius:6px}
.bg{display:inline-block;padding:3px 9px;border-radius:999px;font-size:11px;font-weight:700}
.b0{background:#334155;color:#e2e8f0}.b1{background:#065f46;color:#6ee7b7}.b2{background:#78350f;color:#fde68a}
.big{font-size:42px;font-weight:800;line-height:1;font-variant-numeric:tabular-nums}
.br{margin-bottom:9px}
.bh{display:flex;justify-content:space-between;font-size:12px;margin-bottom:3px;font-family:ui-monospace,monospace}
.tr{height:9px;background:#0f172a;border-radius:999px;overflow:hidden}
.fl{height:100%;border-radius:999px;transition:width .15s}
.st{display:grid;grid-template-columns:repeat(auto-fit,minmax(130px,1fr));gap:8px}
.s{background:#0f172a;border:1px solid var(--b);border-radius:9px;padding:9px}
.sk{font-size:10px;color:var(--m)}.sv{font-size:16px;font-weight:700;margin-top:2px;font-variant-numeric:tabular-nums}
#cal{display:none;background:#1e3a8a;border:1px solid var(--bl);border-radius:10px;padding:12px;font-size:14px;font-weight:600}
#al{font-size:13px;font-weight:700;padding:5px 10px;border-radius:8px;background:#0f172a;border:1px solid var(--b);display:inline-block;margin-top:8px}
canvas{width:100%;height:110px;display:block;background:#0f172a;border-radius:9px;border:1px solid var(--b)}
table{width:100%;border-collapse:collapse;font-size:12px}
th,td{padding:6px 8px;border-bottom:1px solid var(--b);text-align:left}
th{color:var(--m);font-size:11px;text-transform:uppercase}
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
        <span id="ob" class="bg b2" style="margin-left:4px">OBSERVATION</span>
        <span id="sp" style="margin-left:6px">Connecting...</span>
      </div>
    </div>
    <div class="btns">
      <button id="u1" onclick="cmd('1')">User 1</button>
      <button id="u2" onclick="cmd('2')">User 2</button>
      <button id="u3" onclick="cmd('3')">User 3</button>
      <button class="p" onclick="cmd('c')">Adapt Voice</button>
      <button onclick="cmd('k')">Cancel Cal</button>
      <button id="obBtn" onclick="cmd('o')">Toggle Observe</button>
      <button onclick="cmd('p')">Pace Baseline</button>
      <button onclick="cmd('f')">Save Now</button>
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
        <div class="bh"><span>Personalized risk trend</span><span id="rk">0%</span></div>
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
      <div class="br"><div class="bh"><span>uh / vowel filler</span><span id="p2">0%</span></div><div class="tr"><div id="b2" class="fl" style="width:0%;background:var(--am)"></div></div></div>
      <div class="br" style="margin-bottom:0"><div class="bh"><span>um / nasal filler</span><span id="p3">0%</span></div><div class="tr"><div id="b3" class="fl" style="width:0%;background:var(--rd)"></div></div></div>
    </div>
  </div>

  <div class="c">
    <h2>On-device self-learning telemetry</h2>
    <div class="st">
      <div class="s"><div class="sk">Corrections</div><div id="corr" class="sv">0</div></div>
      <div class="s"><div class="sk">Predictor updates</div><div id="pupd" class="sv">0</div></div>
      <div class="s"><div class="sk">Pos / Neg outcomes</div><div id="pposneg" class="sv">0 / 0</div></div>
      <div class="s"><div class="sk">Skipped horizons</div><div id="pskip" class="sv">0</div></div>
      <div class="s"><div class="sk">Preq. Brier (base)</div><div id="pbrier" class="sv">--</div></div>
      <div class="s"><div class="sk">Base vs Pers. risk</div><div id="prisk" class="sv">0% / 0%</div></div>
      <div class="s"><div class="sk">Pred. bias / ||w||</div><div id="pbias" class="sv">0.00 / 0.00</div></div>
      <div class="s"><div class="sk">Latency / DMA drops</div><div id="ms" class="sv">--</div></div>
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
    </div>
  </div>

  <div class="c">
    <div class="hd" style="margin-bottom:8px">
      <h2 style="margin:0">Recent candidate windows (post-session correction)</h2>
      <button class="sm" onclick="pollEvents()">Refresh Events</button>
    </div>
    <table>
      <thead><tr><th>ID</th><th>Time (s)</th><th>Predicted</th><th>Correct label</th></tr></thead>
      <tbody id="evb"><tr><td colspan="4" style="color:var(--m)">No events recorded yet.</td></tr></tbody>
    </table>
  </div>

  <div class="c">
    <h2>Live timeline (bars = class, yellow line = personalized risk trend)</h2>
    <canvas id="cv" width="900" height="110"></canvas>
  </div>
</div>

<script>
const H=[],M=180,C={silence:"#475569",speech:"#38bdf8",uh:"#fbbf24",um:"#f87171"};
function cmd(c){fetch("/cmd?c="+encodeURIComponent(c),{method:"POST"})}
async function sendCorr(id,cls){
  const r=await fetch("/correct",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({event_id:id,correct_class:cls})});
  if(r.ok){pollEvents();}
}
async function pollEvents(){
  try{
    const r=await fetch("/events");const arr=await r.json();
    const tb=document.getElementById("evb");
    if(!arr.length){tb.innerHTML='<tr><td colspan="4" style="color:var(--m)">No events recorded yet.</td></tr>';return;}
    tb.innerHTML=arr.map(e=>`<tr><td>#${e.id}</td><td>${(e.t_ms/1000).toFixed(1)}s</td><td>${e.label}${e.filler?" (filler)":""}</td><td>${e.corrected?"<span class='bg b1'>CORRECTED</span>":`<button class="sm" onclick="sendCorr(${e.id},0)">Silence</button> <button class="sm" onclick="sendCorr(${e.id},1)">Speech</button> <button class="sm" onclick="sendCorr(${e.id},2)">UH</button> <button class="sm" onclick="sendCorr(${e.id},3)">UM</button>`}</td></tr>`).join("");
  }catch(e){}
}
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
    if(d.cal_failed){
      cal.style.display="block";
      cal.textContent=`Calibration incomplete (${d.cal_fail_reason}); previous profile preserved.`;
    }else if(d.pace_cal){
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
    const ob=document.getElementById("ob");
    ob.textContent=d.obs?"OBSERVATION MODE":"LIVE CUES";
    ob.className="bg "+(d.obs?"b2":"b1");
    document.getElementById("obBtn").className=d.obs?"warn":"";
    document.getElementById("sp").textContent=`${d.ms} ms on ESP32-S3 | Wi-Fi AP`;
    document.getElementById("fl").textContent=Math.round(d.fluency);
    document.getElementById("st").textContent=d.style;
    const rp=Math.round(d.risk*100);document.getElementById("rk").textContent=rp+"%";document.getElementById("rkb").style.width=rp+"%";
    const ep=Math.round(d.express);document.getElementById("ex").textContent=ep+" / 100";document.getElementById("exb").style.width=ep+"%";
    d.probs.forEach((v,i)=>{const p=Math.round(v*100);document.getElementById("p"+i).textContent=p+"%";document.getElementById("b"+i).style.width=p+"%"});
    const al=document.getElementById("al");
    if(d.obs){al.textContent="Silent observation (logging & learning)";al.style.color="var(--am)";al.style.borderColor="var(--am)"}
    else if(d.filler_event){al.textContent=`FILLER: "${d.label.toUpperCase()}"`;al.style.color="var(--rd)";al.style.borderColor="var(--rd)"}
    else if(d.early_warn){al.textContent="EARLY WARNING: Slow down";al.style.color="var(--am)";al.style.borderColor="var(--am)"}
    else if(d.pace_tip&&d.pace_tip!=="OK"){al.textContent=`PACE TIP: ${d.pace_tip}`;al.style.color="var(--bl)";al.style.borderColor="var(--bl)"}
    else if(d.long_pause){al.textContent="LONG PAUSE (>= 2.0s)";al.style.color="var(--pu)";al.style.borderColor="var(--pu)"}
    else{al.textContent="Listening: "+d.label;al.style.color="var(--fg)";al.style.borderColor="var(--b)"}
    document.getElementById("corr").textContent=d.corr;
    document.getElementById("pupd").textContent=d.p_upd;
    document.getElementById("pposneg").textContent=`${d.p_pos} / ${d.p_neg}`;
    document.getElementById("pskip").textContent=d.p_skip;
    document.getElementById("pbrier").textContent=(d.p_pos+d.p_neg>0)?`${d.p_brier.toFixed(3)} (${d.b_brier.toFixed(3)})`:"--";
    document.getElementById("prisk").textContent=`${Math.round(d.base_risk*100)}% / ${Math.round(d.pers_risk*100)}%`;
    document.getElementById("pbias").textContent=`${d.p_bias.toFixed(2)} / ${d.p_wnorm.toFixed(2)}`;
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
setInterval(pollEvents,2000);
</script>
</body>
</html>)HTML";
}  // namespace

bool WifiDashboard::begin(
    CommandHandler onCommand,
    CorrectionHandler onCorrection,
    const CorrectionHistory* correctionHistory
) {
    onCommand_ = onCommand;
    onCorrection_ = onCorrection;
    correctionHistory_ = correctionHistory;

    WiFi.mode(WIFI_AP);
    if (!WiFi.softAP(kApSsid, kApPass)) {
        Serial.println("WifiDashboard: failed to start Wi-Fi SoftAP.");
        return false;
    }

    g_server.on("/", HTTP_GET, [this]() { handleRoot(); });
    g_server.on("/status", HTTP_GET, [this]() { handleStatus(); });
    g_server.on("/cmd", HTTP_POST, [this]() { handleCmd(); });
    g_server.on("/events", HTTP_GET, [this]() { handleEvents(); });
    g_server.on("/correct", HTTP_POST, [this]() { handleCorrect(); });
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

void WifiDashboard::handleEvents() {
    char buf[1536];
    size_t pos = 0;
    pos += static_cast<size_t>(snprintf(buf + pos, sizeof(buf) - pos, "["));
    if (correctionHistory_ != nullptr) {
        const CorrectionEvent* list[12];
        const size_t n = correctionHistory_->recentEvents(list, 12);
        for (size_t i = 0; i < n && pos + 128 < sizeof(buf); i++) {
            const CorrectionEvent* e = list[i];
            pos += static_cast<size_t>(snprintf(
                buf + pos,
                sizeof(buf) - pos,
                "%s{\"id\":%lu,\"t_ms\":%lu,\"label\":\"%s\",\"filler\":%s,\"corrected\":%s}",
                (i > 0) ? "," : "",
                static_cast<unsigned long>(e->eventId),
                static_cast<unsigned long>(e->audioEndMs),
                ModelRunner::kClassNames[e->predictedClass],
                e->isFillerCandidate ? "true" : "false",
                e->corrected ? "true" : "false"
            ));
        }
    }
    snprintf(buf + pos, sizeof(buf) - pos, "]");
    g_server.send(200, "application/json", buf);
}

void WifiDashboard::handleCorrect() {
    uint32_t eventId = 0;
    uint32_t correctClass = 255;
    bool parsed = false;

    if (g_server.hasArg("id") && g_server.hasArg("c")) {
        eventId = static_cast<uint32_t>(strtoul(g_server.arg("id").c_str(), nullptr, 10));
        correctClass = static_cast<uint32_t>(strtoul(g_server.arg("c").c_str(), nullptr, 10));
        parsed = true;
    } else if (g_server.hasArg("plain")) {
        String body = g_server.arg("plain");
        parsed = parseJsonUint(body.c_str(), "event_id", eventId) &&
                 parseJsonUint(body.c_str(), "correct_class", correctClass);
    }

    bool ok = false;
    if (parsed && onCorrection_ != nullptr && correctClass < ModelRunner::kNumClasses) {
        ok = onCorrection_(eventId, static_cast<uint8_t>(correctClass));
    }
    g_server.send(ok ? 200 : 400, "application/json", ok ? "{\"ok\":true}" : "{\"ok\":false}");
}

void WifiDashboard::updateCalibration(const AdapterStatus& st, const char* profileId) {
    snprintf(
        statusJson_,
        sizeof(statusJson_),
        "{\"ready\":false,\"profile\":\"%s\",\"adapted\":%s,\"calibrating\":%s,"
        "\"cal_failed\":%s,\"cal_fail_reason\":\"%s\","
        "\"cal_step\":%zu,\"cal_total\":%zu,\"cal_class\":\"%s\","
        "\"cal_cap\":%zu,\"cal_need\":%zu,\"cal_prompt\":\"%s\"}",
        profileId ? profileId : "user1",
        st.calibrated ? "true" : "false",
        st.calibrating ? "true" : "false",
        st.lastCalibrationFailed ? "true" : "false",
        st.lastFailReason ? st.lastFailReason : "",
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
    const LearningTelemetry& learning,
    uint32_t inferenceMs,
    uint32_t dmaOverflows,
    bool hasPreFillerHead
) {
    const char* label = ModelRunner::kClassNames[snap.labelIdx];
    snprintf(
        statusJson_,
        sizeof(statusJson_),
        "{\"ready\":true,\"calibrating\":false,\"cal_failed\":%s,\"cal_fail_reason\":\"%s\","
        "\"profile\":\"%s\",\"adapted\":%s,\"ml_prefill\":%s,\"obs\":%s,"
        "\"ms\":%lu,\"dma\":%lu,\"label\":\"%s\","
        "\"probs\":[%.3f,%.3f,%.3f,%.3f],\"risk\":%.3f,\"raw_risk\":%.3f,"
        "\"base_risk\":%.3f,\"pers_risk\":%.3f,"
        "\"early_warn\":%s,\"filler_event\":%s,\"long_pause\":%s,"
        "\"fluency\":%.1f,\"express\":%.1f,\"fpm\":%.1f,"
        "\"uh\":%u,\"um\":%u,\"pauses\":%u,\"warns\":%u,\"style\":\"%s\","
        "\"pace\":%.2f,\"base_pace\":%.2f,\"has_base\":%s,\"pace_cal\":%s,"
        "\"pace_pct\":%u,\"pace_tip\":\"%s\",\"noise\":%.1f,"
        "\"sgd_ep\":%zu,\"sgd_ms\":%lu,\"sgd_l0\":%.4f,\"sgd_l1\":%.4f,"
        "\"corr\":%lu,\"p_upd\":%lu,\"p_pos\":%lu,\"p_neg\":%lu,\"p_skip\":%lu,"
        "\"p_brier\":%.4f,\"b_brier\":%.4f,\"p_bias\":%.3f,\"p_wnorm\":%.3f}",
        st.lastCalibrationFailed ? "true" : "false",
        st.lastFailReason ? st.lastFailReason : "",
        pace.profileId ? pace.profileId : "user1",
        st.calibrated ? "true" : "false",
        hasPreFillerHead ? "true" : "false",
        learning.observationMode ? "true" : "false",
        static_cast<unsigned long>(inferenceMs),
        static_cast<unsigned long>(dmaOverflows),
        label,
        probs[0], probs[1], probs[2], probs[3],
        snap.hesitationRisk,
        snap.rawPreFillerProb,
        learning.basePreFillerRisk,
        learning.personalPreFillerRisk,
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
        st.lastLossAfter,
        static_cast<unsigned long>(st.correctionCount),
        static_cast<unsigned long>(learning.predictor.updateCount),
        static_cast<unsigned long>(learning.outcomes.acceptedPositives),
        static_cast<unsigned long>(learning.outcomes.acceptedNegatives),
        static_cast<unsigned long>(learning.outcomes.totalSkipped()),
        learning.outcomes.meanPrequentialBrier(),
        learning.outcomes.meanBaseBrier(),
        learning.predictor.bias,
        learning.predictor.weightsL2Norm
    );
}

void WifiDashboard::handleClient() {
    if (started_) {
        g_server.handleClient();
    }
}
