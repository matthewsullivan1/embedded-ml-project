import sys
import io
from pathlib import Path
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from pose_analyzer import PoseAnalyzer, evaluate_pose_geometry


def _base_kps(**overrides):
    # Upright front-facing speaker with open arms at chest level.
    pts = [
        (0.50, 0.28, 0.90),  # 0 nose
        (0.53, 0.25, 0.90),  # 1 left_eye
        (0.47, 0.25, 0.90),  # 2 right_eye
        (0.57, 0.27, 0.85),  # 3 left_ear
        (0.43, 0.27, 0.85),  # 4 right_ear
        (0.65, 0.46, 0.95),  # 5 left_shoulder
        (0.35, 0.46, 0.95),  # 6 right_shoulder
        (0.73, 0.65, 0.88),  # 7 left_elbow
        (0.27, 0.65, 0.88),  # 8 right_elbow
        (0.68, 0.72, 0.82),  # 9 left_wrist
        (0.32, 0.72, 0.82),  # 10 right_wrist
        (0.60, 0.86, 0.70),  # 11 left_hip
        (0.40, 0.86, 0.70),  # 12 right_hip
        (0.60, 0.95, 0.10),  # 13 left_knee
        (0.40, 0.95, 0.10),  # 14 right_knee
        (0.60, 0.98, 0.05),  # 15 left_ankle
        (0.40, 0.98, 0.05),  # 16 right_ankle
    ]
    for idx, val in overrides.items():
        pts[int(idx)] = val
    return pts


def test_upright_active_gestures_scores_high():
    res = evaluate_pose_geometry(_base_kps(), hand_motion=0.45, speaking_duration_s=5.0, is_speaking=True)
    assert res["person_present"]
    assert res["geometry_ready"]
    assert res["posture_score"] is None
    assert res["gesture_score"] is None
    assert not res["slouching"]
    assert not res["arms_crossed"]
    assert not res["hands_static"]
    assert res["gesture_label"] == "Active open gestures"
    assert res["issues"] == []


def test_slouching_and_uneven_shoulders_flagged_with_callouts():
    # Head drops close to shoulders (neck_ratio = (0.48 - 0.39) / 0.30 = 0.30 < 0.42)
    slouched = _base_kps(**{"0": (0.50, 0.39, 0.90), "5": (0.65, 0.50, 0.95), "6": (0.35, 0.44, 0.95)})
    res = evaluate_pose_geometry(slouched, baseline_neck_ratio=0.6)
    assert res["slouching"]
    assert res["uneven_shoulders"]
    assert res["posture_score"] is None
    assert res["callouts"] == []


def test_arms_crossed_detected_from_wrist_crossing():
    crossed = _base_kps(**{"9": (0.43, 0.64, 0.80), "10": (0.58, 0.64, 0.80)})
    res = evaluate_pose_geometry(crossed, is_speaking=True, speaking_duration_s=4.0)
    assert res["arms_crossed"]
    assert res["gesture_label"] == "Arms crossed"
    assert res["callouts"] == []


def test_static_hands_while_speaking_triggers_gesture_callout():
    res = evaluate_pose_geometry(_base_kps(), hand_motion=0.04, speaking_duration_s=4.5, is_speaking=True)
    assert res["hands_static"]
    assert res["gesture_label"] == "Hands static"
    assert res["callouts"] == []


def test_hands_out_of_frame_while_speaking_flagged():
    hidden = _base_kps(**{"9": (0.70, 0.95, 0.05), "10": (0.30, 0.95, 0.05)})
    res = evaluate_pose_geometry(hidden, is_speaking=True, speaking_duration_s=4.0)
    assert not res["hands_visible"]
    assert res["gesture_label"] == "Hands out of frame"
    assert res["callouts"] == []


def test_empty_frame_reports_no_speaker():
    empty = [(0.5, 0.5, 0.05) for _ in range(17)]
    res = evaluate_pose_geometry(empty)
    assert not res["person_present"]
    assert res["posture_score"] is None
    assert res["issues"] == []


def test_clear_live_drops_stale_pose_but_keeps_calibration():
    analyzer = PoseAnalyzer(model_path="/nonexistent/model.tflite")
    analyzer._baseline_neck_ratio = 0.55
    analyzer._baseline_shoulder_y = 0.45
    analyzer._last_result = {"status": "ready", "person_present": True, "posture_score": 95}
    analyzer._last_at = analyzer.clock()
    assert analyzer.snapshot()["person_present"] is True
    analyzer.clear_live()
    snap = analyzer.snapshot()
    assert snap["person_present"] is False
    assert snap["calibrated"] is True


def test_unreliable_shoulder_does_not_create_posture_judgments():
    res = evaluate_pose_geometry(_base_kps(**{"5": (0.05, 0.95, 0.05)}))
    assert res["person_present"]
    assert not res["geometry_ready"]
    assert not res["uneven_shoulders"] and not res["slouching"]
    assert res["posture_score"] is None


def test_single_cross_body_hand_and_clasped_hands_are_not_crossed_arms():
    for points in (_base_kps(**{"10": (0.52, 0.62, 0.9), "9": (0.8, 0.72, 0.9)}),
                   _base_kps(**{"10": (0.49, 0.62, 0.9), "9": (0.51, 0.62, 0.9)})):
        assert not evaluate_pose_geometry(points)["arms_crossed"]


def test_calibration_locks_on_one_click_with_fresh_landmarks():
    analyzer = PoseAnalyzer(model_path="/nonexistent/model.tflite", clock=lambda: 100.0)
    analyzer._last_result = {"person_present": True, "geometry_ready": True}
    analyzer._smoothed = _base_kps()
    analyzer._last_at = 80
    assert not analyzer.calibrate_upright()[0]          # stale pose never locks
    analyzer._last_at = 99.8
    assert analyzer.calibrate_upright()[0]              # fresh pose locks at once, no 2 s hold
    assert abs(analyzer._baseline_neck_ratio - 0.6) < 1e-6
    for at in (99, 99.2, 99.4, 99.6, 99.8):
        analyzer._calibration_frames.append((at, _base_kps()))
    assert analyzer.calibrate_upright()[0]
    assert abs(analyzer._baseline_neck_ratio - 0.6) < 1e-6

def test_stable_angled_speaker_can_set_reference_and_detect_head_drop():
    upright = _base_kps(**{"5": (0.65, 0.52, 0.95), "6": (0.35, 0.41, 0.95)})
    down = _base_kps(**{"0": (0.50, 0.40, 0.90), "5": (0.65, 0.52, 0.95), "6": (0.35, 0.41, 0.95)})
    class Interpreter:
        def __init__(self):
            self.points = upright
        def set_tensor(self, *_):
            pass
        def invoke(self):
            pass
        def get_tensor(self, _):
            return np.array([[[[y, x, score] for x, y, score in self.points]]], dtype=np.float32)
    analyzer = PoseAnalyzer(model_path="/nonexistent/model.tflite", clock=lambda: 100.0)
    analyzer._ensure_loaded = lambda: True
    analyzer._interpreter = Interpreter()
    analyzer._inp = {"shape": (1, 256, 256, 3), "dtype": np.uint8, "index": 0}
    analyzer._out = {"index": 0}
    frame = io.BytesIO()
    Image.new("RGB", (240, 240)).save(frame, format="JPEG")
    for at in (99.0, 99.2, 99.4, 99.6, 99.8):
        pose = analyzer.analyze_jpeg(frame.getvalue(), captured_at=at)
        assert pose["uneven_shoulders"] and pose["geometry_ready"]
    assert analyzer.calibrate_upright()[0]
    analyzer._interpreter.points = down
    for _ in range(8):
        pose = analyzer.analyze_jpeg(frame.getvalue(), captured_at=100.0)
    assert pose["calibrated"] and pose["slouching"]
    assert pose["guides"]["shoulder_line"]["status"] == "issue"


def test_uncalibrated_head_ratio_is_not_called_slouching():
    assert not evaluate_pose_geometry(_base_kps(**{"0": (0.5, 0.43, 0.9)}))["slouching"]


def test_passive_pose_banner_text_is_descriptive_only():
    crossed = _base_kps(**{"9": (0.43, 0.64, 0.80), "10": (0.58, 0.64, 0.80)})
    slouched = _base_kps(**{"0": (0.50, 0.39, 0.90), "5": (0.65, 0.50, 0.95), "6": (0.35, 0.44, 0.95)})
    for res in (
        evaluate_pose_geometry(crossed, is_speaking=True, speaking_duration_s=4.0),
        evaluate_pose_geometry(slouched, baseline_neck_ratio=0.6),
        evaluate_pose_geometry(_base_kps(), hand_motion=0.04, speaking_duration_s=4.5, is_speaking=True),
    ):
        tip = res["top_tip"].lower()
        for imperative in ("uncross", "lift", "turn ", "move ", "raise ", "speak "):
            assert imperative not in tip
        assert tip.startswith("observed:")


def test_fast_wave_or_jerk_turns_hands_red_even_when_not_speaking():
    res = evaluate_pose_geometry(_base_kps(), hand_jerk=2.0)
    assert res["hands_fast"]
    assert res["guides"]["gesture_box"]["status"] == "issue"
    assert res["guides"]["gesture_box"]["reason"] == "fast"
    assert {b[2] for b in res["bones"] if b[0] in (7, 8, 9, 10) or b[1] in (7, 8, 9, 10)} == {"issue"}


def test_hand_leaving_gesture_box_turns_red():
    res = evaluate_pose_geometry(_base_kps(**{"9": (0.97, 0.60, 0.85)}))
    assert res["hands_out_of_box"]
    assert res["guides"]["gesture_box"]["status"] == "issue"
    assert res["guides"]["gesture_box"]["reason"] == "outside"


def test_calm_hands_inside_box_stay_green():
    res = evaluate_pose_geometry(_base_kps(), hand_motion=0.3, hand_jerk=0.4)
    assert not res["hands_fast"] and not res["hands_out_of_box"]
    assert res["guides"]["gesture_box"]["status"] == "good"
    assert res["guides"]["gesture_box"]["reason"] is None


def test_recent_jerk_is_not_diluted_by_seconds_of_stillness():
    pa = PoseAnalyzer(model_path="unused")
    still = (0.30, 0.70, 0.9)
    for i in range(30):  # 3 s still
        pa._wrist_history.append((i * 0.1, still, still, 0.3))
    for t, x in ((3.0, 0.45), (3.1, 0.30), (3.2, 0.45)):  # one hand waves back and forth
        pa._wrist_history.append((t, still, (x, 0.70, 0.9), 0.3))
    assert pa._compute_hand_motion() < 1.0
    assert pa._compute_hand_motion(window=0.6) >= 1.5
