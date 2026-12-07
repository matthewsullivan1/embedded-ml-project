import ast
import subprocess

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
    assert 'deviceLevel = Number.isFinite(d.probs[1])' in html
    assert 'devicePace = Number.isFinite(d.pace)' in html


def test_device_readouts_have_full_confidence_and_offline_state():
    html = HTML.read_text(encoding="utf-8")
    live = html.split('<section id="page-voice"')[0]
    voice = html.split('<section id="page-voice"')[1].split('<section id="page-practice"')[0]
    assert 'id="device-fluency"' in html
    assert 'id="device-risk"' not in live, "The three status cards replace the percentage badge"
    assert 'class="risk-status-row"' in live.split('<div class="live">')[0]
    assert 'id="voice-risk"' not in voice, "My Voice should only contain adaptation guidance"
    for label in ("silence", "speech", "uh", "um"):
        assert f'id="confidence-{label}"' in html
        assert f'id="confidence-{label}-bar"' in html
    assert "d?.fluency" in html and "d?.risk" in html
    assert "d.probs" in html
    assert "renderTelemetry()" in html
    assert "deviceDisconnected()" in html
    assert 'id="trendCard"' in live and 'id="feedbackCard"' in live
    assert 'id="stage"' in live and 'id="cw"' in live and 'id="cc"' in live
    for metric in ("paceLabel", "trendLabel", "feedbackLabel"):
        assert f'id="{metric}"' in live
    assert "$('#trendCard').dataset.tone=tone" in html
    assert "settledStatus(displayState.trend,nextTrend,now)" in html
    assert "now-slot.candidateAt>=dwell" in html
    assert "slot.samples>=3" in html
    assert "now-slot.lastSeen>=4500" in html
    assert 'grid-template-areas:"stage side" "ctl side" "extra side"' in html
    assert '@media(max-width:1180px)' in html
    assert 'grid-template-areas:"stage" "ctl" "side" "extra"' in html
    assert "$('#feedbackLabel').textContent=feedback" in html


def test_live_controls_and_calibration_feedback_are_present():
    html = HTML.read_text(encoding="utf-8")
    assert 'id="sessionPrompt"' in html
    assert 'id="go"' in html and 'disabled>Start session' in html
    assert 'class="card stage is-offline"' in html
    assert 'class="card confidence-details"' in html
    assert '<h2>${e[0]}</h2>' in html and '>Use prompt</button>' in html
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