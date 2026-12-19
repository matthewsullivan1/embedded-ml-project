"""Companion pose & gesture coaching analyzer using MoveNet Thunder TFLite.

Runs on the laptop companion from live frames streamed by the vision ESP32-S3.
Every metric is computed from observable 2D body keypoint geometry (shoulder
alignment, head-to-shoulder vertical ratio, wrist crossing, and wrist motion
over time) — never inferred emotion or eye-contact claims.
"""

from collections import deque
import io
import math
from pathlib import Path
import threading
import time

import numpy as np
from PIL import Image

KEYPOINT_NAMES = (
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
)

SKELETON_EDGES = (
    (0, 1, "head"), (0, 2, "head"), (1, 3, "head"), (2, 4, "head"),
    (5, 6, "shoulders"),
    (5, 7, "left_arm"), (7, 9, "left_arm"),
    (6, 8, "right_arm"), (8, 10, "right_arm"),
    (5, 11, "torso"), (6, 12, "torso"), (11, 12, "torso"),
)

DEFAULT_MODEL_PATH = Path(__file__).resolve().parents[1] / "artifacts" / "movenet_thunder_fp16.tflite"


def _dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])

# Wrist speed (shoulder-widths/sec over the last ~0.6 s) that counts as a fast wave or jerk.
# shortcut: picked by hand, not measured on real waves; tune from live hand_jerk readings.
FAST_HAND_SPEED = 1.5


def evaluate_pose_geometry(
    keypoints,
    *,
    hand_motion=0.0,
    hand_jerk=0.0,
    speaking_duration_s=0.0,
    is_speaking=False,
    baseline_neck_ratio=None,
    baseline_shoulder_y=None,
    esp_state="unknown",
    esp_confidence=0.0,
):
    """Pure geometry evaluator for 17 MoveNet keypoints [(x, y, score), ...]."""
    if (len(keypoints) != 17 or any(len(p) != 3 or not all(math.isfinite(v) for v in p)
                                  for p in keypoints)):
        keypoints = [(0.5, 0.5, 0.0)] * 17
    nose = keypoints[0]
    l_sh, r_sh = keypoints[5], keypoints[6]
    l_elb, r_elb = keypoints[7], keypoints[8]
    l_wri, r_wri = keypoints[9], keypoints[10]

    person_present = (l_sh[2] >= 0.30 and r_sh[2] >= 0.30) or (
        nose[2] >= 0.35 and max(l_sh[2], r_sh[2]) >= 0.30
    )
    geometry_ready = l_sh[2] >= 0.45 and r_sh[2] >= 0.45 and _dist(l_sh, r_sh) >= 0.08
    if not person_present or not geometry_ready:
        return {
            "person_present": person_present,
            "geometry_ready": False,
            "posture_score": None,
            "gesture_score": None,
            "posture_label": "Shoulders unclear" if person_present else "No speaker in view",
            "gesture_label": "Landmarks uncertain" if person_present else "Waiting for speaker",
            "orientation_label": "Unavailable",
            "slouching": False,
            "uneven_shoulders": False,
            "arms_crossed": False,
            "turned_away": False,
            "hands_visible": False,
            "hands_in_zone": False,
            "hands_static": False,
            "hands_fast": False,
            "hands_out_of_box": False,
            "shoulder_tilt_deg": None,
            "neck_ratio": None,
            "hand_energy": 0,
            "hand_speed": None,
            "issues": [],
            "callouts": [],
            "bones": [],
            "guides": None,
            "top_tip": "Waiting for clear head and shoulder observations.",
        }

    sw = max(_dist(l_sh, r_sh), 0.08)
    sh_mid_x = (l_sh[0] + r_sh[0]) * 0.5
    sh_mid_y = (l_sh[1] + r_sh[1]) * 0.5
    dx_sh = abs(l_sh[0] - r_sh[0])
    dy_sh = l_sh[1] - r_sh[1]
    shoulder_tilt_deg = abs(math.degrees(math.atan2(dy_sh, max(dx_sh, 1e-4))))
    uneven_shoulders = shoulder_tilt_deg >= 9.0

    neck_ratio = (sh_mid_y - nose[1]) / sw if nose[2] >= 0.45 else None
    slouching = False
    if neck_ratio is not None:
        if baseline_neck_ratio is not None:
            slouch_by_neck = neck_ratio < baseline_neck_ratio * 0.80
            slouch_by_drop = (
                baseline_shoulder_y is not None and (sh_mid_y - baseline_shoulder_y) > 0.065
            )
            slouching = slouch_by_neck or slouch_by_drop

    head_offset = abs(nose[0] - sh_mid_x) / sw if nose[2] >= 0.45 else 0.0
    turned_by_pose = head_offset >= 0.36
    turned_by_esp = esp_state == "turned_away" and esp_confidence >= 0.80
    turned_away = turned_by_pose or turned_by_esp

    lw_ok = l_wri[2] >= 0.45
    rw_ok = r_wri[2] >= 0.45
    hands_visible = lw_ok or rw_ok

    zone_x1 = max(0.04, sh_mid_x - 1.35 * sw)
    zone_x2 = min(0.96, sh_mid_x + 1.35 * sw)
    zone_y1 = max(0.04, sh_mid_y - 0.12 * sw)
    zone_y2 = min(0.96, sh_mid_y + 1.30 * sw)

    def _in_zone(pt):
        return zone_x1 <= pt[0] <= zone_x2 and zone_y1 <= pt[1] <= zone_y2

    hands_in_zone = (lw_ok and _in_zone(l_wri)) or (rw_ok and _in_zone(r_wri))
    hands_out_of_box = (lw_ok and not _in_zone(l_wri)) or (rw_ok and not _in_zone(r_wri))

    # Detect crossed arms from wrist crossing toward opposite side at chest/torso height.
    # In viewer coordinates facing camera, left_shoulder.x > right_shoulder.x.
    left_is_right_side = l_sh[0] >= r_sh[0]
    crossed_pose = False
    chest_lo = sh_mid_y - 0.05 * sw
    chest_hi = sh_mid_y + 1.25 * sw
    if (lw_ok and rw_ok and l_elb[2] >= 0.35 and r_elb[2] >= 0.35
            and chest_lo <= l_wri[1] <= chest_hi and chest_lo <= r_wri[1] <= chest_hi):
        direction = 1 if left_is_right_side else -1
        crossed_pose = ((l_wri[0] - sh_mid_x) * direction < -0.04 * sw
                        and (r_wri[0] - sh_mid_x) * direction > 0.04 * sw)

    arms_crossed = crossed_pose or (esp_state == "arms_crossed" and esp_confidence >= 0.80)

    # Scale normalized wrist velocity (shoulder-widths/sec) into 0-100 gesture energy.
    hand_energy = int(round(max(0.0, min(100.0, hand_motion * 85.0))))
    hands_static = (
        is_speaking
        and speaking_duration_s >= 3.0
        and hands_visible
        and not arms_crossed
        and hand_energy < 14
    )
    hands_too_fast = hands_visible and (hand_jerk >= FAST_HAND_SPEED or hand_energy > 88)
    hands_hidden_speaking = is_speaking and speaking_duration_s >= 2.5 and not hands_visible

    if arms_crossed:
        gesture_label = "Arms crossed"
    elif not hands_visible:
        gesture_label = "Hands out of frame"
    elif hands_too_fast:
        gesture_label = "Very fast gestures"
    elif hands_out_of_box:
        gesture_label = "Hands outside box"
    elif hands_static:
        gesture_label = "Hands static"
    elif hands_in_zone and hand_energy >= 14:
        gesture_label = "Active open gestures"
    elif hands_in_zone:
        gesture_label = "Open resting hands"
    else:
        gesture_label = "Hands low"

    if slouching:
        posture_label = "Slouching"
    elif uneven_shoulders:
        posture_label = f"Shoulders tilted ({shoulder_tilt_deg:.0f} deg)"
    elif arms_crossed:
        posture_label = "Arms crossed"
    elif baseline_neck_ratio is None:
        posture_label = "Upright reference not set"
    else:
        posture_label = "Upright & open"

    orientation_label = "Turned away" if turned_away else "Head centered" if nose[2] >= 0.45 else "Head unclear"

    issues = []
    callouts = []
    if turned_away:
        issues.append({"code": "turned_away", "severity": "issue", "text": "Head oriented away from camera."})
        callouts.append({"x": round(nose[0], 3), "y": round(max(0.08, nose[1] - 0.08), 3), "text": "Turned away", "severity": "issue"})
    if slouching:
        issues.append({"code": "slouching", "severity": "issue", "text": "Below calibrated upright reference."})
        callouts.append({"x": round(sh_mid_x, 3), "y": round(max(0.10, sh_mid_y - 0.06), 3), "text": "Below reference", "severity": "issue"})
    elif uneven_shoulders:
        issues.append({"code": "uneven_shoulders", "severity": "warn", "text": f"Shoulders tilted {shoulder_tilt_deg:.0f} deg."})
        callouts.append({"x": round(sh_mid_x, 3), "y": round(max(0.10, sh_mid_y - 0.06), 3), "text": "Shoulders tilted", "severity": "warn"})
    if arms_crossed:
        anchor_x = (l_wri[0] + r_wri[0]) * 0.5 if (lw_ok and rw_ok) else sh_mid_x
        anchor_y = (l_wri[1] + r_wri[1]) * 0.5 if (lw_ok and rw_ok) else min(0.85, sh_mid_y + 0.55 * sw)
        issues.append({"code": "arms_crossed", "severity": "issue", "text": "Arms crossed at chest height."})
        callouts.append({"x": round(anchor_x, 3), "y": round(anchor_y, 3), "text": "Arms crossed", "severity": "issue"})
    elif hands_hidden_speaking:
        issues.append({"code": "hands_hidden", "severity": "warn", "text": "Wrists not clearly visible while speaking."})
        callouts.append({"x": round(sh_mid_x, 3), "y": round(min(0.88, sh_mid_y + 0.65 * sw), 3), "text": "Hands out of frame", "severity": "warn"})
    elif hands_too_fast:
        issues.append({"code": "hands_fast", "severity": "issue", "text": "Fast or jerky hand movement."})
    elif hands_out_of_box:
        issues.append({"code": "hands_out_of_box", "severity": "issue", "text": "Hand outside the gesture box."})
    elif hands_static:
        anchor_x = r_wri[0] if rw_ok else l_wri[0]
        anchor_y = r_wri[1] if rw_ok else l_wri[1]
        issues.append({"code": "hands_static", "severity": "warn", "text": "Low hand movement observed while speaking."})
        callouts.append({"x": round(anchor_x, 3), "y": round(max(0.12, anchor_y - 0.05), 3), "text": "Low hand motion", "severity": "warn"})

    # Per-bone color status for live skeleton rendering.
    head_status = "issue" if turned_away else ("warn" if slouching else "good")
    shoulder_status = "issue" if slouching else ("warn" if uneven_shoulders else "good")
    arm_status = (
        "issue" if (arms_crossed or hands_too_fast or hands_out_of_box)
        else "warn" if (hands_static or hands_hidden_speaking)
        else "good"
    )
    torso_status = "issue" if slouching else "good"
    group_status = {
        "head": head_status,
        "shoulders": shoulder_status,
        "left_arm": arm_status,
        "right_arm": arm_status,
        "torso": torso_status,
    }
    bones = []
    for a, b, group in SKELETON_EDGES:
        if keypoints[a][2] >= 0.22 and keypoints[b][2] >= 0.22:
            bones.append([a, b, group_status[group]])

    ideal_y = baseline_shoulder_y if baseline_shoulder_y is not None else sh_mid_y
    guides = {
        "shoulder_line": {
            "x1": round(min(l_sh[0], r_sh[0]) - 0.12 * sw, 3),
            "x2": round(max(l_sh[0], r_sh[0]) + 0.12 * sw, 3),
            "y": round(sh_mid_y, 3),
            "ideal_y": round(ideal_y, 3),
            "status": shoulder_status,
        },
        "gesture_box": {
            "x": round(zone_x1, 3),
            "y": round(zone_y1, 3),
            "w": round(zone_x2 - zone_x1, 3),
            "h": round(zone_y2 - zone_y1, 3),
            "active": bool(hands_in_zone and not arms_crossed and hand_energy >= 14),
            "status": arm_status,
            "reason": "fast" if hands_too_fast else "outside" if hands_out_of_box else None,
        },
    }

    # Keep passive pose text strictly descriptive; CoachFusion owns all instructions.
    top_tip = f"Observed: {posture_label} · {gesture_label} · {orientation_label}"

    return {
        "person_present": True,
        "geometry_ready": True,
        # No validated scoring rubric exists; expose measurements, not grades.
        "posture_score": None,
        "gesture_score": None,
        "posture_label": posture_label,
        "gesture_label": gesture_label,
        "orientation_label": orientation_label,
        "slouching": slouching,
        "uneven_shoulders": uneven_shoulders,
        "arms_crossed": arms_crossed,
        "turned_away": turned_away,
        "hands_visible": hands_visible,
        "hands_in_zone": hands_in_zone,
        "hands_static": hands_static,
        "hands_fast": hands_too_fast,
        "hands_out_of_box": hands_out_of_box,
        "shoulder_tilt_deg": round(shoulder_tilt_deg, 1),
        "neck_ratio": round(neck_ratio, 3) if neck_ratio is not None else None,
        "hand_energy": hand_energy,
        "hand_speed": round(hand_motion, 2),
        "hand_jerk": round(hand_jerk, 2),
        "issues": issues,
        "callouts": [],
        "bones": bones,
        "guides": guides,
        "top_tip": top_tip,
    }


class PoseAnalyzer:
    """Stateful MoveNet Thunder TFLite runner with smoothing and upright calibration."""

    def __init__(self, model_path=DEFAULT_MODEL_PATH, clock=time.monotonic):
        self.model_path = Path(model_path)
        self.clock = clock
        self._lock = threading.Lock()
        self._interpreter = None
        self._inp = None
        self._out = None
        self._load_error = None
        self._smoothed = None
        self._wrist_history = deque(maxlen=40)
        self._speaking_since = None
        self._baseline_neck_ratio = None
        self._baseline_shoulder_y = None
        self._last_result = None
        self._last_at = float("-inf")
        self._inference_ms = None
        self._calibration_frames = deque(maxlen=15)
        self._generation = 0

    def _ensure_loaded(self):
        if self._interpreter is not None or self._load_error is not None:
            return self._interpreter is not None
        if not self.model_path.exists():
            self._load_error = f"Pose model not found: {self.model_path.name}"
            return False
        try:
            import tensorflow as tf
            interp = tf.lite.Interpreter(model_path=str(self.model_path), num_threads=4)
            interp.allocate_tensors()
            self._interpreter = interp
            self._inp = interp.get_input_details()[0]
            self._out = interp.get_output_details()[0]
            return True
        except Exception as exc:
            self._load_error = f"Pose model load error: {exc}"
            return False

    def calibrate_upright(self):
        with self._lock:
            if self.clock() - self._last_at > 1.0 or not self._last_result or not self._last_result.get("geometry_ready"):
                return False, "Step into frame with your head and shoulders visible."
            kps = self._smoothed
            if kps is None:
                return False, "No pose landmarks yet."
            if kps[0][2] < 0.25 or kps[5][2] < 0.30 or kps[6][2] < 0.30:
                return False, "Make sure your head and both shoulders are clearly visible."
            # One click locks the current pose (Mari: no 2 s hold / stillness check); recent frames
            # only steady it when available.
            recent = [p for at, p in self._calibration_frames if self.clock() - at <= 2.0] or [kps]
            ratios = [((p[5][1] + p[6][1]) / 2 - p[0][1]) / _dist(p[5], p[6]) for p in recent]
            ys = [(p[5][1] + p[6][1]) / 2 for p in recent]
            self._baseline_neck_ratio = float(np.median(ratios))
            self._baseline_shoulder_y = float(np.median(ys))
            return True, "Upright posture baseline locked."

    def reset_calibration(self):
        with self._lock:
            self._baseline_neck_ratio = None
            self._baseline_shoulder_y = None
            self._calibration_frames.clear()

    def clear_live(self):
        with self._lock:
            self._smoothed = None
            self._wrist_history.clear()
            self._speaking_since = None
            self._last_result = None
            self._last_at = float("-inf")
            self._calibration_frames.clear()
            self._generation += 1

    def analyze_jpeg(self, jpeg_bytes, *, is_speaking=False, esp_state="unknown", esp_confidence=0.0, captured_at=None):
        with self._lock:
            generation = self._generation
        if not self._ensure_loaded():
            return self.snapshot()
        try:
            with Image.open(io.BytesIO(jpeg_bytes)) as img:
                h, w = int(self._inp["shape"][1]), int(self._inp["shape"][2])
                rgb = img.convert("RGB").resize((w, h), Image.BILINEAR)
                arr = np.asarray(rgb, dtype=self._inp["dtype"])[None]
        except Exception:
            return self.snapshot()

        t0 = time.perf_counter()
        self._interpreter.set_tensor(self._inp["index"], arr)
        self._interpreter.invoke()
        raw = self._interpreter.get_tensor(self._out["index"])[0, 0]  # (17, 3) y, x, score
        dt_ms = round((time.perf_counter() - t0) * 1000.0, 1)

        now = self.clock() if captured_at is None else captured_at
        pts = [(float(raw[i, 1]), float(raw[i, 0]), float(raw[i, 2])) for i in range(17)]

        with self._lock:
            if generation != self._generation or self.clock() - now > 2.5:
                return {"status": "waiting", "person_present": False}
            alpha = 0.58
            if self._smoothed is None:
                self._smoothed = pts
            else:
                smoothed = []
                for prev, cur in zip(self._smoothed, pts):
                    if cur[2] >= 0.20 and prev[2] >= 0.20:
                        smoothed.append((
                            alpha * cur[0] + (1 - alpha) * prev[0],
                            alpha * cur[1] + (1 - alpha) * prev[1],
                            alpha * cur[2] + (1 - alpha) * prev[2],
                        ))
                    else:
                        smoothed.append(cur)
                self._smoothed = smoothed

            kps = self._smoothed
            sw = max(_dist(kps[5], kps[6]), 0.08) if (kps[5][2] >= 0.30 and kps[6][2] >= 0.30) else 0.25
            self._wrist_history.append((now, kps[9], kps[10], sw))
            while self._wrist_history and now - self._wrist_history[0][0] > 4.0:
                self._wrist_history.popleft()

            hand_motion = self._compute_hand_motion()
            hand_jerk = self._compute_hand_motion(window=0.6)
            if is_speaking:
                if self._speaking_since is None:
                    self._speaking_since = now
                speaking_duration = now - self._speaking_since
            else:
                self._speaking_since = None
                speaking_duration = 0.0

            result = evaluate_pose_geometry(
                kps,
                hand_motion=hand_motion,
                hand_jerk=hand_jerk,
                speaking_duration_s=speaking_duration,
                is_speaking=is_speaking,
                baseline_neck_ratio=self._baseline_neck_ratio,
                baseline_shoulder_y=self._baseline_shoulder_y,
                esp_state=esp_state,
                esp_confidence=esp_confidence,
            )
            result["status"] = "ready"
            if result.get("geometry_ready") and kps[0][2] >= 0.45:
                self._calibration_frames.append((now, kps))
            else:
                self._calibration_frames.clear()
            result["model"] = "MoveNet Thunder (companion)"
            result["pose_ms"] = dt_ms
            result["calibrated"] = self._baseline_neck_ratio is not None
            result["keypoints"] = [[round(x, 3), round(y, 3), round(s, 3)] for x, y, s in kps]
            self._last_result = result
            self._last_at = now
            self._inference_ms = dt_ms
            return dict(result)

    def _compute_hand_motion(self, window=None):
        # window=None averages the whole ~4 s history; a short window catches a quick wave/jerk.
        hist = list(self._wrist_history)
        if window is not None and hist:
            hist = [h for h in hist if h[0] >= hist[-1][0] - window]
        if len(hist) < 2:
            return 0.0
        total_disp = 0.0
        total_dt = 0.0
        prev_t, prev_lw, prev_rw, _ = hist[0]
        for cur_t, cur_lw, cur_rw, sw in hist[1:]:
            dt = cur_t - prev_t
            if 0.02 <= dt <= 1.5:
                step = 0.0
                count = 0
                if prev_lw[2] >= 0.25 and cur_lw[2] >= 0.25:
                    step += _dist(prev_lw, cur_lw) / sw
                    count += 1
                if prev_rw[2] >= 0.25 and cur_rw[2] >= 0.25:
                    step += _dist(prev_rw, cur_rw) / sw
                    count += 1
                if count > 0:
                    # A one-hand wave must not be halved by the still hand in the jerk window.
                    total_disp += step / count if window is None else max(
                        _dist(prev_lw, cur_lw) / sw if prev_lw[2] >= 0.25 and cur_lw[2] >= 0.25 else 0.0,
                        _dist(prev_rw, cur_rw) / sw if prev_rw[2] >= 0.25 and cur_rw[2] >= 0.25 else 0.0,
                    )
                    total_dt += dt
            prev_t, prev_lw, prev_rw = cur_t, cur_lw, cur_rw
        if total_dt < (0.15 if window is not None else 0.25):
            return 0.0
        return total_disp / total_dt

    def snapshot(self):
        with self._lock:
            now = self.clock()
            if self._last_result and now - self._last_at <= 3.0:
                return dict(self._last_result)
            return {
                "status": "unavailable" if self._load_error else "waiting",
                "error": self._load_error,
                "model": "MoveNet Thunder (companion)",
                "pose_ms": self._inference_ms,
                "calibrated": self._baseline_neck_ratio is not None,
                "person_present": False,
                "geometry_ready": False,
                "posture_score": None,
                "gesture_score": None,
                "posture_label": "Waiting for video",
                "gesture_label": "Waiting for video",
                "orientation_label": "Waiting",
                "slouching": False,
                "uneven_shoulders": False,
                "arms_crossed": False,
                "turned_away": False,
                "hands_visible": False,
                "hands_in_zone": False,
                "hands_static": False,
                "shoulder_tilt_deg": None,
                "neck_ratio": None,
                "hand_energy": 0,
                "hand_speed": None,
                "issues": [],
                "callouts": [],
                "bones": [],
                "guides": None,
                "keypoints": [],
                "top_tip": "Waiting for live camera frames from Vision ESP32-S3.",
            }
