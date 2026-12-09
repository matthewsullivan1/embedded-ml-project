import io
import sys
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from live_dashboard import CoachHub, SerialHub, parse_jpg64_line, parse_json_line
from capture_vision import capture_frame


class FakeReader:
    def __init__(self, port, baud, **kwargs):
        self.port = port
        self.kwargs = kwargs
        self.commands = []

    def send_command(self, value):
        self.commands.append(value)

    def send_correction(self, event_id, correct_class):
        self.commands.append((event_id, correct_class))

    def send_custom_word(self, value):
        self.commands.append(value)

    def send_posture_alert(self, on):
        self.commands.append(("posture", on))

    def close(self):
        pass


def test_commands_always_target_audio():
    with patch("live_dashboard.SerialHub", FakeReader):
        hub = CoachHub("audio", "vision")
        try:
            hub.send_command("r")
            hub.send_command("h")
            hub.send_command("j")
            hub.send_correction(5, 1)
            hub.send_custom_word({"cw_action": "list"})
            # Manual haptics are also muted without an active coaching session.
            assert hub.audio.commands == ["r", (5, 1), {"cw_action": "list"}]
            assert hub.vision.commands == []
            hub._vision_packet({"type": "vision"})
            assert not hub.engine.snapshot()["audio_ready"]
        finally:
            hub.close()


def test_combined_cue_sends_double_pulse_only_to_audio_board():
    import time

    with patch("live_dashboard.SerialHub", FakeReader):
        clock_val = [0.0]
        hub = CoachHub("audio", "vision")
        hub.stop.set()
        hub.thread.join(timeout=1)
        hub.engine.clock = lambda: clock_val[0]
        try:
            hub._audio_packet(dict(type="step", label="speech", probs=[0, 1, 0, 0],
                                   profile="user1", obs=False, session_control=1))
            assert hub.session_action("start", "test-client")[0]
            for at in (0.0, 1.0, 2.0, 3.5):
                clock_val[0] = at
                hub._audio_packet(dict(
                    type="step", label="speech", probs=[0.01, 0.97, 0.01, 0.01],
                    profile="user1", obs=False, session_control=1,
                ))
                hub._vision_packet(dict(
                    type="vision", schema=1, boot_id="b1", seq=int(at * 10),
                    capture_ms=int(at * 1000), capture_age_ms=10, inference_ms=32,
                    status="ready", state="turned_away", confidence=0.95,
                    preprocessing="rgb565240-gray96-v1", model_preprocessing="rgb565240-gray96-v1",
                ))
            hub.tick_once()
            assert hub.audio.commands.count("j") == 1
            assert hub.vision.commands == []
            assert hub.session_action("pause", "test-client")[0]
            hub.send_command("j")
            hub.tick_once()
            assert hub.audio.commands.count("j") == 1
            assert not hub.engine.session_active
            assert {"coach_session": 0} in hub.audio.commands
        finally:
            hub.close()


def test_json_parser_only_accepts_objects():
    assert parse_json_line('@JSON [1,2]') is None
    assert parse_json_line('@JSON null') is None
    assert parse_json_line('@JSON {broken') is None
    assert parse_json_line('debug @JSON {"type":"vision"}') == {"type": "vision"}


def test_camera_frame_bytes_survive_newlines_and_serial_status():
    pixels = bytes(range(256)) * 36

    class Port(io.BytesIO):
        def reset_input_buffer(self):
            pass

        def write(self, value):
            assert value == b"j"

    stream = Port(b'@JSON {"type":"vision"}\n@FRAME 9216 96 96\n' + pixels + b'\n')
    image = capture_frame(stream)
    assert image.mode == "L" and image.size == (96, 96)
    assert image.tobytes() == pixels


def test_jpg64_parser_accepts_valid_jpeg_and_rejects_garbage():
    import base64

    fake_jpg = b"\xff\xd8\xff\xe0" + b"\x00" * 32 + b"\xff\xd9"
    encoded = base64.b64encode(fake_jpg).decode("ascii")
    assert parse_jpg64_line(f"@JPG64 {encoded}\n") == fake_jpg
    assert parse_jpg64_line("@JPG64 not-base64!!!\n") is None
    assert parse_jpg64_line("@JPG64 " + base64.b64encode(b"not-a-jpeg-header-01234567").decode("ascii")) is None
    assert parse_jpg64_line('@JSON {"type":"vision"}\n') is None


def test_expired_browser_heartbeat_mutes_and_profile_change_resets_pose():
    with patch("live_dashboard.SerialHub", FakeReader):
        hub = CoachHub("audio", "vision")
        hub.stop.set()
        hub.thread.join(timeout=1)
        try:
            packet = dict(type="step", label="speech", probs=[0,1,0,0], profile="one", obs=False, session_control=1)
            hub._audio_packet(packet)
            assert hub.session_action("start", "one-tab")[0]
            assert not hub.session_action("start", "other-tab")[0]
            hub.session_heartbeat -= 6
            hub.tick_once()
            assert not hub.engine.session_active
            assert not hub.session_action("heartbeat", "one-tab")[0]
            hub.pose._baseline_neck_ratio = .6
            hub._audio_packet({**packet, "profile": "two"})
            assert not hub.pose.snapshot()["calibrated"]
        finally:
            hub.close()


def test_posture_light_follows_pose_on_camera_board():
    with patch("live_dashboard.SerialHub", FakeReader):
        clock_val = [0.0]
        hub = CoachHub("audio", "vision")
        hub.stop.set()
        hub.thread.join(timeout=1)
        hub.engine.clock = lambda: clock_val[0]
        speech = dict(type="step", label="speech", probs=[0.01, 0.97, 0.01, 0.01],
                      profile="user1", obs=False, session_control=1)
        pose = dict(status="ready", person_present=True, geometry_ready=True, calibrated=True,
                    slouching=True, uneven_shoulders=False, turned_away=False)
        try:
            hub._audio_packet(speech)
            assert hub.session_action("start", "test-client")[0]
            for seq, at in enumerate((0.0, 1.2), start=1):
                clock_val[0] = at
                hub._audio_packet(speech)
                hub.engine.ingest_pose(pose, at, seq)
                hub.tick_once()
            assert hub.vision.commands == [("posture", True)]
            assert not any(isinstance(c, tuple) and c[0] == "posture" for c in hub.audio.commands)
            hub.engine.ingest_pose({**pose, "slouching": False}, 1.3, 3)
            hub.tick_once()  # fixed: stop is sent at once
            assert hub.vision.commands[-1] == ("posture", False)
            hub.tick_once()
            assert hub.vision.commands.count(("posture", False)) == 1  # idle: nothing more sent
        finally:
            hub.close()


def test_end_session_freezes_final_score_but_pause_does_not():
    with patch("live_dashboard.SerialHub", FakeReader):
        hub = CoachHub("audio", "vision")
        hub.stop.set()
        hub.thread.join(timeout=1)
        try:
            hub._audio_packet(dict(type="step", label="speech", probs=[0.01, 0.97, 0.01, 0.01],
                                   profile="user1", obs=False, session_control=1, fluency=70.0))
            assert hub.session_action("start", "test-client")[0]
            assert hub.session_action("pause", "test-client")[0]
            assert hub.engine.snapshot()["score"]["final"] is False
            assert hub.session_action("start", "test-client")[0]
            assert hub.session_action("end", "test-client")[0]
            assert hub.engine.snapshot()["score"]["final"] is True
        finally:
            hub.close()
