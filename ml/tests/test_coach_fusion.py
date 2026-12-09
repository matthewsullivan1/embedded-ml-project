import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from coach_fusion import CoachFusion, valid_vision


class Clock:
    value = 0.0

    def __call__(self):
        return self.value


def audio(**changes):
    return dict(type="step", label="speech", probs=[0.01, 0.97, 0.01, 0.01],
                profile="user1", obs=False, **changes)


def vision(seq=0, **changes):
    packet = dict(type="vision", schema=1, boot_id="boot1", seq=seq,
                  capture_ms=seq * 1000, capture_age_ms=0, inference_ms=50,
                  status="ready", state="turned_away", confidence=0.95,
                  preprocessing="rgb565240-gray96-v1", model_preprocessing="rgb565240-gray96-v1")
    packet.update(changes)
    return packet


def feed(engine, clock, at, *, active=True, **changes):
    engine.set_session(active)
    clock.value = at
    engine.ingest_audio(audio())
    engine.ingest_vision(vision(int(at * 10), **changes))
    return engine.snapshot()


def test_sustained_pairing_and_cooldown():
    clock = Clock()
    engine = CoachFusion(clock=clock)
    for at in (0, 1, 2):
        assert feed(engine, clock, at)["cue"] is None
    assert feed(engine, clock, 3)["cue"] == "face_audience"
    for at in range(4, 15):
        snapshot = feed(engine, clock, at)
        if at >= 7:
            assert snapshot["cue"] is None
    assert feed(engine, clock, 15)["cue"] == "face_audience"
    assert len(engine.events) == 2


@pytest.mark.parametrize("change", [
    {"confidence": 0.6}, {"state": "unknown"}, {"state": "front_facing"},
    {"status": "model_missing"}, {"status": "camera_error"},
    {"status": "model_error"}, {"capture_age_ms": 4000},
])
def test_no_cues_from_unusable_vision(change):
    clock = Clock()
    engine = CoachFusion(clock=clock)
    for at in range(5):
        assert feed(engine, clock, at, **change)["cue"] is None


def test_audio_only_and_disconnection_clear_cues():
    clock = Clock()
    engine = CoachFusion(clock=clock)
    engine.ingest_audio(audio())
    assert engine.snapshot()["vision_status"] == "disconnected"
    for at in range(4):
        feed(engine, clock, at)
    engine.disconnect("vision")
    snap = engine.snapshot()
    assert snap["audio_ready"] and snap["cue"] is None
    assert snap["vision_state"] == "unknown"


def test_stale_audio_cannot_be_kept_alive_by_camera():
    clock = Clock()
    engine = CoachFusion(clock=clock)
    feed(engine, clock, 0)
    for i in range(1, 7):
        clock.value = i
        engine.ingest_vision(vision(i))
        assert engine.snapshot()["cue"] is None
    assert engine.snapshot()["audio_ready"] is False


def test_repeated_packets_and_snapshots_do_not_count_as_new_frames():
    clock = Clock()
    engine = CoachFusion(clock=clock)
    feed(engine, clock, 0)
    for i in range(1, 10):
        clock.value = i / 2
        engine.ingest_audio(audio())
        assert not engine.ingest_vision(vision(0))
        assert engine.snapshot()["cue"] is None


def test_gap_requires_a_new_dwell_period():
    clock = Clock()
    engine = CoachFusion(clock=clock)
    feed(engine, clock, 0)
    feed(engine, clock, 1)
    feed(engine, clock, 2)
    assert feed(engine, clock, 8)["cue"] is None
    assert feed(engine, clock, 9)["cue"] is None
    assert feed(engine, clock, 10)["cue"] is None
    assert feed(engine, clock, 11)["cue"] == "face_audience"


def test_observation_silence_calibration_and_profile_switch_reset():
    for interruption in (
        {"type": "cal"},
        {**audio(), "obs": True},
        {**audio(), "label": "silence"},
        {**audio(), "profile": "user2"},
    ):
        clock = Clock()
        engine = CoachFusion(clock=clock)
        for at in range(4):
            feed(engine, clock, at)
        engine.ingest_audio(interruption)
        assert engine.snapshot()["cue"] is None


def test_arms_crossed_is_an_opt_in_exercise():
    for enabled in (False, True):
        clock = Clock()
        engine = CoachFusion(clock=clock, posture_cues=enabled)
        for at in range(4):
            snap = feed(engine, clock, at, state="arms_crossed")
        assert snap["cue"] == ("open_posture" if enabled else None)


@pytest.mark.parametrize("change", [
    {"confidence": float("nan")}, {"confidence": float("inf")}, {"confidence": True},
    {"capture_age_ms": -1}, {"capture_age_ms": "5"}, {"seq": True},
    {"state": "nervous"}, {"schema": 99}, {"boot_id": ""},
    {"status": []}, {"state": {}}, {"schema": True}, {"confidence": 10**400},
])
def test_invalid_packets_are_rejected(change):
    assert not valid_vision(vision(**change))


def test_new_boot_resets_dwell_and_accepts_sequence_restart():
    clock = Clock()
    engine = CoachFusion(clock=clock)
    for at in range(4):
        feed(engine, clock, at)
    assert engine.ingest_vision(vision(0, boot_id="boot2"))
    assert engine.snapshot()["cue"] is None


def test_malformed_audio_does_not_stop_fusion():
    engine = CoachFusion()
    for packet in (None, {"type": []}, {**audio(), "label": []},
                   {**audio(), "probs": [10**400, 0, 0, 0]}):
        engine.ingest_audio(packet)
    assert not engine.snapshot()["audio_ready"]


def test_paused_session_and_incompatible_preprocessing_never_cue():
    clock = Clock()
    engine = CoachFusion(clock=clock)
    for at in range(6):
        assert feed(engine, clock, at, active=False)["cue"] is None
    for at in range(6, 12):
        assert feed(engine, clock, at, model_preprocessing="native-gray96-v1")["cue"] is None
    for at in range(12, 16):
        snap = feed(engine, clock, at)
    assert snap["cue"] == "face_audience"
    engine.set_session(False)
    assert engine.snapshot()["cue"] is None


def test_companion_pose_uses_speech_dwell_opt_in_and_observation_gates():
    for opt_in in (False, True):
        clock = Clock()
        engine = CoachFusion(clock=clock, posture_cues=opt_in)
        engine.set_session(True)
        for at in range(4):
            clock.value = at
            engine.ingest_audio(audio())
            engine.ingest_pose(dict(status="ready", person_present=True, arms_crossed=True), at, at)
            snap = engine.snapshot()
            if at < 3:
                assert snap["cue"] is None
        assert snap["cue"] == ("open_posture" if opt_in else None)
        engine.ingest_audio({**audio(), "obs": True})
        assert engine.snapshot()["cue"] is None
        engine.ingest_audio({**audio(), "label": "silence"})
        assert engine.snapshot()["cue"] is None


def good_pose(**changes):
    pose = dict(status="ready", person_present=True, geometry_ready=True, calibrated=True,
                slouching=False, uneven_shoulders=False, turned_away=False)
    pose.update(changes)
    return pose


def alert_at(engine, clock, at, pose, *, label="speech", obs=False, active=True):
    engine.set_session(active)
    clock.value = at
    packet = audio()
    packet.update(label=label, obs=obs)
    engine.ingest_audio(packet)
    engine.ingest_pose(pose, at, int(at * 10))
    return engine.posture_alert()


@pytest.mark.parametrize("bad", [
    {"slouching": True}, {"uneven_shoulders": True}, {"turned_away": True},
    {"person_present": False, "geometry_ready": False},
])
def test_posture_alert_blinks_while_bad_and_stops_when_fixed(bad):
    clock = Clock()
    engine = CoachFusion(clock=clock)
    assert alert_at(engine, clock, 0.0, good_pose(**bad)) is False  # needs ~1 s to filter glitches
    assert alert_at(engine, clock, 1.0, good_pose(**bad)) is True
    assert alert_at(engine, clock, 1.2, good_pose()) is False  # fixed: off immediately


def test_posture_alert_ignores_uncalibrated_slouch_and_uncertain_landmarks():
    clock = Clock()
    engine = CoachFusion(clock=clock)
    for at in (0.0, 1.0, 2.0):
        assert alert_at(engine, clock, at, good_pose(slouching=True, calibrated=False)) is False
        assert alert_at(engine, clock, at, good_pose(geometry_ready=False)) is False


@pytest.mark.parametrize("gate", [{"active": False}, {"obs": True}])
def test_posture_alert_needs_running_coaching_session(gate):
    clock = Clock()
    engine = CoachFusion(clock=clock)
    for at in (0.0, 1.0, 2.0):
        assert alert_at(engine, clock, at, good_pose(slouching=True), **gate) is False


def test_posture_alert_only_while_speaking_with_short_pause_hold():
    clock = Clock()
    engine = CoachFusion(clock=clock)
    alert_at(engine, clock, 0.0, good_pose(slouching=True))
    assert alert_at(engine, clock, 1.0, good_pose(slouching=True)) is True
    assert alert_at(engine, clock, 2.0, good_pose(slouching=True), label="silence") is True  # brief pause
    assert alert_at(engine, clock, 3.0, good_pose(slouching=True), label="silence") is False


def test_posture_alert_off_when_pose_goes_stale():
    clock = Clock()
    engine = CoachFusion(clock=clock)
    alert_at(engine, clock, 0.0, good_pose(slouching=True))
    assert alert_at(engine, clock, 1.0, good_pose(slouching=True)) is True
    clock.value = 4.0
    engine.ingest_audio(audio())
    assert engine.posture_alert() is False  # camera feed lost: never blink on stale pose
