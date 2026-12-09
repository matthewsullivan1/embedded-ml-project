import ast
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

from html.parser import HTMLParser
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
HTML = ROOT / "scripts" / "live_dashboard.html"
SOURCE = ROOT / "scripts" / "live_dashboard.py"


class ScriptAndIds(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids = []
        self.scripts = []
        self.inside_script = False

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if "id" in attrs:
            self.ids.append(attrs["id"])
        if tag == "script" and "src" not in attrs:
            self.inside_script = True

    def handle_data(self, data):
        if self.inside_script:
            self.scripts.append(data)

    def handle_endtag(self, tag):
        if tag == "script":
            self.inside_script = False


def test_reference_is_served_and_scripts_parse():
    html = HTML.read_text(encoding="utf-8")
    parser = ScriptAndIds()
    parser.feed(html)
    assert len(parser.ids) == len(set(parser.ids)), "Duplicate DOM ids"
    assert len(parser.scripts) == 2
    assert 'id="page-live"' in html
    assert 'id="page-voice"' in html
    assert 'id="page-practice"' in html
    assert 'new EventSource("/events")' in html
    assert 'id="demo" hidden' in html
    assert 'id="bV2"' in html
    assert "Baseline not in USB telemetry" in html
    for script in parser.scripts:
        subprocess.run(["node", "--check"], input=script, text=True, check=True)

    tree = ast.parse(SOURCE.read_text(encoding="utf-8"))
    handler = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "make_handler")
    assert any(isinstance(n, ast.Constant) and n.value == "live_dashboard.html"
               for n in ast.walk(handler))


def test_only_firmware_filler_events_create_bubbles():
    html = HTML.read_text(encoding="utf-8")
    assert 'd.filler_event && (d.label === \'uh\' || d.label === \'um\')' in html
    assert "F.filler({word:d.label" in html
    assert "col.count+=p.n" in html
    assert "col.count>=S.thr" in html
    assert "o.count=0" in html
    assert 'deviceLevel = Number.isFinite(d.probs[0])' in html
    assert 'devicePace = Number.isFinite(d.pace)' in html


def test_device_readouts_have_full_confidence_and_offline_state():
    html = HTML.read_text(encoding="utf-8")
    live = html.split('<section id="page-voice"')[0]
    voice = html.split('<section id="page-voice"')[1].split('<section id="page-practice"')[0]
    assert 'id="device-risk"' not in live
    for removed in ('fluencyCard', 'device-fluency', 'paceLabel', 'feedbackCard', 'feedbackLabel'):
        assert f'id="{removed}"' not in live
    assert 'class="confidence-details"' not in live
    assert 'class="coaching-bands"' not in live
    assert 'id="voice-risk"' not in voice, "My Voice should only contain adaptation guidance"
    assert 'id="trendCard"' in live and 'id="trendLabel"' in live
    assert "Number.isFinite(d?.risk)" in html
    assert "d.probs" in html
    assert "renderTelemetry()" in html
    assert "deviceDisconnected()" in html
    assert 'id="stage"' in live and 'id="cw"' in live and 'id="cc"' in live
    assert "const count=9" in html
    assert "for(let i=0;i<9;i++)" in html
    assert "1-d.probs[0]" in html, "Speech activity comes from real model voice presence"
    assert "model voice activity, not raw microphone audio" in html
    assert "F.filler({word:d.label" in html, "Device filler events still make bubbles"
    assert "RECENT GROUP" in html
    assert "$('#trendCard').dataset.tone=tone" in html
    assert "settledStatus(displayState.trend,nextTrend,now)" in html
    assert "now-slot.candidateAt>=dwell" in html
    assert "slot.samples>=3" in html
    assert "now-slot.lastSeen>=4500" in html
    assert '.live #patternsCard{grid-area:patterns' in html
    assert '.live .baseline-card{grid-area:pace}' in html
    assert '.live .stage{grid-area:audio' in html
    assert '.live #visionCard{grid-area:video;' in html
    assert '.live #sessionCard{grid-area:audio-summary}' in html
    assert '.live #visionSessionCard{grid-area:video-summary}' in html
    assert '"patterns pace" "audio video" "audio-summary video-summary"' in html
    assert '"patterns" "pace" "audio" "audio-summary" "video" "video-summary"' in html
    assert live.index('id="patternsCard"') < live.index('id="stage"') < live.index('id="sessionCard"') < live.index('id="visionCard"') < live.index('id="visionSessionCard"')
    for metric in ('postureLabel', 'gestureLabel', 'orientationLabel', 'fusionCue'):
        assert live.count(f'id="{metric}"') == 1
    assert "sessionCueBaseline=deviceTelemetry" in html
    assert "pulses-sessionCueBaseline" in html
    assert "$('#mH').textContent=L.haptics" not in html
    assert '.coach-summary .ctl .pbtn{width:100%;height:44px' in html
    assert '.coach-summary .ctl .two .gbtn{flex:1 1 0' in html
    assert "$('#fusionCue').textContent=enabled&&f.cue?f.message" in html
    for action in ("start", "pause", "end", "heartbeat"):
        assert f"sessionRequest('{action}')" in html, "Coaching session lease must survive UI changes"
    patterns = live.split('id="patternsCard"', 1)[1].split('id="stage"', 1)[0]
    assert 'id="trendCard"' in patterns and 'id="trendLabel"' in patterns
    assert 'Per = personal' in patterns
    assert 'counts:{um:0,uh:0,per:0},time:{silence:0,speech:0}' in html
    assert "bucket=Object.hasOwn(L.counts,word)?word:'per'" in html
    assert "d.custom_filler" in html and "d.filler_event && (d.label === 'uh' || d.label === 'um')" in html
    assert "const available=k==='um'||k==='uh'||enrolled||personal||v>0" in html
    assert "['um','uh','silence','speech','per']" in html, "Silence and Speech replace Er and Like"
    assert "d.label==='silence'?'silence':'speech'" in html, "Seconds come from the board's own labels"


def test_live_controls_and_calibration_feedback_are_present():
    html = HTML.read_text(encoding="utf-8")
    assert 'id="sessionPrompt"' in html
    assert 'id="go"' in html and 'disabled>Start session' in html
    assert 'id="end" class="gbtn" disabled>End session' in html
    assert "$('#end').disabled=!L.elapsed&&!L.running" in html
    assert "!connected?'Vision offline'" in html
    assert 'class="card stage is-offline"' in html
    assert 'id="infP" class="card" hidden' in html
    assert '<h3>${esc(e[0])}</h3>' in html and 'Use prompt <svg' in html
    for name in ("pLang", "pGoal", "pCom"):
        assert f'for="{name}"' in html
    assert "d.type==='cal'" in html and "d.type==='cal_done'" in html
    assert 'id="calStep"' in html
    for instruction in ("Stay quiet", "Talk normally", "Say ‘uh’ or ‘ehh’", "Say ‘um’ or ‘umm’"):
        assert instruction in html
    assert "d.prompt" in html and "d.captured" in html and "d.needed" in html
    assert "calibrationState==='progress'?60000:4000" in html
    assert "state.connected&&calibrationState!=='progress'?deviceTelemetry:null" in html
    assert "prefers-reduced-motion: reduce" in html and "reducedMotion.matches" in html


if __name__ == "__main__":
    test_reference_is_served_and_scripts_parse()
    test_only_firmware_filler_events_create_bubbles()
    test_device_readouts_have_full_confidence_and_offline_state()
    test_live_controls_and_calibration_feedback_are_present()

def test_pace_card_only_shows_board_final_score_after_end():
    html = HTML.read_text(encoding="utf-8")
    card = html.split('class="card baseline-card"', 1)[1].split('id="stage"', 1)[0]
    session = html.split('id="sessionCard"', 1)[1].split('<div class="ctl">', 1)[0]
    for element in ('id="mS"', 'id="scoreTitle"', 'id="scoreSub"'):
        assert element in card, "Pace and score sit side by side above the workspace"
        assert element not in session, "Score no longer duplicates inside Current session"
    assert 'id="cV"' in card and 'Pace' in card
    assert 'if(awaitingFinalScore&&f?.score?.final&&lastFusionAt>finalRequestedAt)finalScore=f.score' in html
    assert "Number.isFinite(sc?.combined)?sc.combined:'—'" in html
    assert "`Speech ${sc?.speech??'—'} · Body ${sc?.body??'—'}`" in html
    assert 'awaitingFinalScore=true' in html and 'awaitingFinalScore=false;finalScore=null' in html


def test_speech_and_vision_workspaces_match_height_without_redundant_vision_badges():
    html = HTML.read_text(encoding="utf-8")
    assert '.live .stage,.live #visionCard{height:450px}' in html
    assert '.live #visionCard .vision-viewport{flex:1;min-height:0;aspect-ratio:auto}' in html
    assert 'id="visTxt"' not in html and 'id="visionPill"' not in html
    assert 'id="visionStatus"' in html and 'id="visionOfflineMask"' in html
    assert "$('#visTxt')" not in html and "$('#visionPill')" not in html


def test_silence_and_speech_time_uses_prior_label_and_resets_on_pause():
    html = HTML.read_text(encoding="utf-8")
    assert 'let lastStepAt=0,lastStepLabel=null' in html
    assert "L.time[lastStepLabel]+=" in html
    assert "lastStepLabel=d.label==='silence'?'silence':'speech'" in html
    assert 'lastStepAt=0;lastStepLabel=null' in html
    assert 'performance.now()' in html


def test_skeleton_overlay_tracks_contained_camera_image():
    html = HTML.read_text(encoding="utf-8")
    assert "img.naturalWidth" in html and "img.naturalHeight" in html
    assert "ctx.translate((canvasW-w)/2,(canvasH-h)/2)" in html

def test_render_fusion_declares_frame_seq_outside_the_video_block():
    # seq was block-scoped inside if(img&&mask), so renderFusion threw on every tick
    html = HTML.read_text(encoding="utf-8")
    assert " const seq=Number(f?.frame_seq)||0;\n if(img&&mask){" in html


def test_skeleton_uses_the_frame_that_was_analyzed():
    sys.path.insert(0, str(ROOT / "scripts"))
    from live_dashboard import CoachHub
    hub = CoachHub.__new__(CoachHub)
    hub.lock = threading.RLock()
    hub.frame_cond = threading.Condition()
    hub.latest_jpg = b"newer camera frame"
    hub.frame_seq = 12
    hub.frame_at = time.monotonic()
    hub.pose_jpg = b"analyzed frame"
    hub.pose_frame_seq = 11
    hub.pose_frame_at = time.monotonic()
    hub.pose = SimpleNamespace(snapshot=lambda: {"status": "ready", "person_present": True})
    hub.engine = SimpleNamespace(snapshot=lambda: {})
    with hub.lock:
        snapshot = hub._snapshot_locked()
    assert snapshot["frame_seq"] == 11
    assert hub.get_latest_frame(expected_seq=11) == (b"analyzed frame", 11)
    assert hub.get_latest_frame(expected_seq=12) == (None, 0)
    html = HTML.read_text(encoding="utf-8")
    assert "renderedFrameSeq===seq" in html


def test_header_greeting_removed_and_prompt_centered_beside_practice():
    html = HTML.read_text(encoding="utf-8")
    assert "Find your voice" not in html and 'id="hi"' not in html and "$('#hi')" not in html
    bar = html.split('<header class="side">', 1)[1].split("</header>", 1)[0]
    assert 'id="livePromptBar"' in bar and 'id="sessionPrompt"' in bar
    assert bar.index('data-route="practice"') < bar.index('id="livePromptBar"')
    assert ".side .live-prompt{justify-self:center" in html


def test_patterns_and_score_cards_are_equal_and_compact():
    html = HTML.read_text(encoding="utf-8")
    assert 'grid-template-columns:minmax(0,1fr) minmax(0,1fr);grid-template-rows:auto auto auto;grid-template-areas:"patterns pace"' in html
    assert ".live #patternsCard,.live .baseline-card{min-height:0;padding:12px 18px;align-self:stretch}" in html
