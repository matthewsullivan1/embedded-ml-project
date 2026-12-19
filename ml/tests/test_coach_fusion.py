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


BAD_POSE = dict(status="ready", person_present=True, geometry_ready=True, calibrated=True,
                slouching=True, uneven_shoulders=True, turned_away=True,
                arms_crossed=True, hands_static=True)


def test_movenet_pose_never_drives_cues():
    """MoveNet may light the slouch lamp (posture state) but never fires coaching cues."""
    clock = Clock()
    engine = CoachFusion(clock=clock, posture_cues=True)
    engine.set_session(True)
    for at in range(6):
        clock.value = at
        engine.ingest_audio(audio())
        engine.ingest_pose(BAD_POSE, at, at)
        assert engine.snapshot()["cue"] is None
        assert engine.posture_state() == 2


def test_movenet_slouch_counts_as_bad_posture():
    # Mari's call: the dashboard's MoveNet slouch must also drive the light, not only the camera CNN.
    clock = Clock()
    engine = CoachFusion(clock=clock)
    engine.ingest_pose(BAD_POSE, 0.0, 0)
    assert engine.posture_state() == 2                       # no CNN, MoveNet slouch -> bad
    engine.ingest_vision(vision(0, state="front_facing"))
    assert engine.posture_state() == 2                       # either source saying slouch is enough
    engine.ingest_pose(dict(BAD_POSE, slouching=False), 0.0, 1)
    assert engine.posture_state() == 1                       # both upright -> good
    engine.ingest_pose(dict(BAD_POSE, calibrated=False), 0.0, 2)
    engine.ingest_vision(vision(1, state="unknown"))
    assert engine.posture_state() == 0                       # no upright reference -> unknown
    engine.ingest_pose(BAD_POSE, 0.0, 3)
    clock.value = 3.0
    assert engine.posture_state() == 0                       # stale pose -> unknown


def test_posture_state_from_camera_cnn():
    clock = Clock()
    engine = CoachFusion(clock=clock)
    seq = iter(range(100))
    def state(**changes):
        engine.ingest_vision(vision(next(seq), **changes))
        return engine.posture_state()
    assert state(state="front_facing") == 1
    assert state(state="arms_crossed") == 1      # arms are a cue, not a body-score fault
    assert state(state="looking_down") == 2      # looking_down counts as slouching
    assert state(state="turned_away") == 2
    for unusable in ({"state": "unknown"}, {"state": "looking_down", "confidence": 0.59},
                     {"state": "looking_down", "model_preprocessing": "native-gray96-v1"},
                     {"status": "model_missing", "state": "unknown", "confidence": 0}):
        assert state(**unusable) == 0            # can't tell and no pose -> unknown
    state(state="looking_down")
    clock.value = 3.0
    assert engine.posture_state() == 0           # stale camera


def test_looking_down_cues_lift_posture():
    clock = Clock()
    engine = CoachFusion(clock=clock)
    for at in range(3):
        assert feed(engine, clock, at, state="looking_down")["cue"] is None
    assert feed(engine, clock, 3, state="looking_down")["cue"] == "lift_posture"
    assert engine.events[-1]["source"] == "camera_cnn"


def test_looking_down_has_a_lower_gate_than_other_labels():
    # Atique's fixed-camera model: slouch scores 0.65-0.71 while non-slouch frames stay <= 0.03.
    clock = Clock()
    engine = CoachFusion(clock=clock)
    assert engine.ingest_vision(vision(0, state="looking_down", confidence=0.65))
    assert engine.posture_state() == 2
    assert engine.snapshot()["vision_state"] == "looking_down"
    assert engine.ingest_vision(vision(1, state="looking_down", confidence=0.55))
    assert engine.posture_state() == 0
    assert engine.ingest_vision(vision(2, state="turned_away", confidence=0.65))
    assert engine.posture_state() == 0                        # other labels keep 0.8
    clock = Clock()
    engine = CoachFusion(clock=clock)
    cues = [feed(engine, clock, at, state="looking_down", confidence=0.65)["cue"] for at in range(4)]
    assert cues[-1] == "lift_posture"


def test_score_and_posture_light_come_from_the_speech_board():
    clock = Clock()
    engine = CoachFusion(clock=clock)
    assert engine.snapshot()["score"] == {"speech": None, "body": None, "combined": None, "final": False}
    packet = audio()
    packet.update(score=85, score_speech=80, score_body=90, score_final=True, posture_alert=True)
    engine.ingest_audio(packet)
    assert engine.snapshot()["score"] == {"speech": 80, "body": 90, "combined": 85, "final": True}
    assert engine.posture_alert() is True
    packet.update(score=-1, score_speech=70, score_body=-1, score_final=False, posture_alert=False)
    engine.ingest_audio(packet)
    assert engine.snapshot()["score"] == {"speech": 70, "body": None, "combined": None, "final": False}
    assert engine.posture_alert() is False
    packet.update(posture_alert=True)
    engine.ingest_audio(packet)
    clock.value = 5.0
    assert engine.posture_alert() is False                 # board went quiet: never blink
