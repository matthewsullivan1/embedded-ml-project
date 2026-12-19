"""Conservative decision-level fusion. No inference or emotion estimation here."""

import math
import time
from collections import deque


STATES = {"front_facing", "arms_crossed", "turned_away", "unknown", "looking_down"}
STATUSES = {"ready", "model_missing", "camera_error", "model_error"}


def finite_number(value):
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def valid_vision(packet):
    if (not isinstance(packet, dict) or packet.get("type") != "vision"
            or type(packet.get("schema")) is not int or packet["schema"] != 1):
        return False
    if (not isinstance(packet.get("status"), str) or packet["status"] not in STATUSES
            or not isinstance(packet.get("state"), str) or packet["state"] not in STATES):
        return False
    if not isinstance(packet.get("boot_id"), str) or not 1 <= len(packet["boot_id"]) <= 32:
        return False
    for key in ("seq", "capture_ms", "capture_age_ms", "inference_ms"):
        if type(packet.get(key)) is not int or not 0 <= packet[key] <= 0xFFFFFFFF:
            return False
    confidence = packet.get("confidence")
    return finite_number(confidence) and 0 <= confidence <= 1


class CoachFusion:
    """Call under the hub's lock. Tests inject monotonic time explicitly."""

    STALE_S = 2.5
    ALIGN_S = 1.5
    DWELL_S = 3.0
    CUE_S = 4.0
    COOLDOWN_S = 12.0
    MIN_CONFIDENCE = 0.8
    # shortcut: per-presenter fixed-camera model scores slouch 0.65-0.71 (non-slouch <= 0.03);
    # raise back to 0.8 once a multi-person model is confident.
    MIN_CONFIDENCE_BY_STATE = {"looking_down": 0.6}

    def __init__(self, posture_cues=False, clock=time.monotonic):
        self.clock = clock
        self.posture_cues = posture_cues
        self.audio = None
        self.vision = None
        self.audio_at = self.vision_at = float("-inf")
        self.vision_received = float("-inf")
        self.candidate = None
        self.candidate_at = 0.0
        self.samples = 0
        self.active_cue = None
        self.cue_until = 0.0
        self.last_cue = float("-inf")
        self.events = deque(maxlen=20)
        self.session_active = False
        self.pose = None
        self.pose_at = float("-inf")
        self.pose_seq = -1

    def set_session(self, active):
        if self.session_active != active:
            self._clear_cue()
        self.session_active = active

    def ingest_pose(self, packet, captured_at, seq):
        if seq <= self.pose_seq:
            return
        if captured_at - self.pose_at > self.STALE_S:
            self._clear_cue()
        self.pose_seq = seq
        self.pose, self.pose_at = dict(packet), captured_at
        self._observe_candidate(self.clock())

    def clear_pose(self):
        self.pose = None
        self._clear_cue()

    def _clear_cue(self):
        self.candidate = self.active_cue = None
        self.samples = 0

    def disconnect(self, source):
        if source == "audio":
            self.audio = None
        else:
            self.vision = None
            self.pose = None
        self._clear_cue()

    def ingest_audio(self, packet):
        if not isinstance(packet, dict) or not isinstance(packet.get("type"), str):
            return
        if packet.get("type") != "step":
            if packet.get("type") in {"cal", "cal_done", "cal_failed", "cw_enroll"}:
                self.disconnect("audio")
            return
        probs = packet.get("probs")
        if (not isinstance(packet.get("label"), str)
                or packet["label"] not in {"silence", "speech", "uh", "um"}
                or not isinstance(probs, list) or len(probs) != 4
                or not all(finite_number(p) and 0 <= p <= 1 for p in probs)):
            return
        if self.audio and self.audio.get("profile") != packet.get("profile"):
            self.pose = None
            self._clear_cue()
            self.last_cue = float("-inf")
        self.audio = dict(packet)
        self.audio_at = self.clock()
        if packet.get("label") == "silence" or packet.get("obs", True):
            self._clear_cue()

    def ingest_vision(self, packet):
        if not valid_vision(packet):
            return False
        now = self.clock()
        if self.vision and packet["boot_id"] == self.vision["boot_id"]:
            if packet["seq"] <= self.vision["seq"]:
                return False
        elif self.vision:
            self._clear_cue()
        if now - self.vision_received > self.STALE_S:
            self._clear_cue()
        self.vision = dict(packet)
        self.vision_received = now
        self.vision_at = now - packet["capture_age_ms"] / 1000.0
        self._observe_candidate(now)
        return True

    def _observe_candidate(self, now):
        candidate = self._candidate(now)
        if candidate != self.candidate:
            self.active_cue = None
            self.candidate = candidate
            self.candidate_at = now
            self.samples = 1 if candidate else 0
        elif candidate:
            self.samples += 1

    def posture_state(self):
        """Unknown=0, good=1, bad=2; never infer a position from a stale pose."""
        good = self._good_position(self.clock())
        return 0 if good is None else (1 if good else 2)

    def _good_position(self, now):
        """Bad if the camera CNN or the calibrated MoveNet pose says so (Mari's call: the
        dashboard's slouch must light the lamp). None when neither source can tell."""
        cnn = None
        if (self.vision and now - self.vision_at <= self.STALE_S
                and self.vision_compatible() and self.vision.get("status") == "ready"
                and self._confident(self.vision) and self.vision.get("state") != "unknown"):
            cnn = self.vision["state"] not in ("looking_down", "turned_away")  # looking_down = slouching
        pose = self.pose if self.pose and now - self.pose_at <= self.STALE_S else {}
        movenet = (not pose.get("slouching")) if (pose.get("status") == "ready" and pose.get("calibrated")
                                               and pose.get("person_present")) else None
        if cnn is False or movenet is False:
            return False
        return None if cnn is None and movenet is None else True

    def _score(self):
        board = self.audio if self.audio and self.clock() - self.audio_at <= self.STALE_S else {}
        def value(key):
            n = board.get(key)
            return n if type(n) is int and 0 <= n <= 100 else None
        return {"speech": value("score_speech"), "body": value("score_body"),
                "combined": value("score"), "final": board.get("score_final") is True}

    def posture_alert(self):
        board = self.audio if self.audio and self.clock() - self.audio_at <= self.STALE_S else {}
        return board.get("posture_alert") is True

    def vision_compatible(self):
        return bool(self.vision and self.vision.get("preprocessing")
                    and self.vision.get("preprocessing") == self.vision.get("model_preprocessing"))

    def _confident(self, packet):
        floor = self.MIN_CONFIDENCE_BY_STATE.get(packet.get("state"), self.MIN_CONFIDENCE)
        return packet.get("confidence", 0) >= floor

    def _candidate(self, now):
        if (not self.session_active or not self.audio
                or now - self.audio_at > self.STALE_S
                or self.audio.get("obs", True)
                or self.audio["label"] == "silence"):
            return None
        cnn = (self.vision and now - self.vision_at <= self.STALE_S
               and abs(self.audio_at - self.vision_at) <= self.ALIGN_S
               and self.vision["status"] == "ready"
               and self._confident(self.vision)
               and self.vision_compatible())
        if not cnn:
            return None
        state = self.vision["state"]
        if state == "turned_away":
            return "face_audience"
        if self.posture_cues and state == "arms_crossed":
            return "open_posture"
        if state == "looking_down":
            return "lift_posture"
        return None

    def snapshot(self):
        now = self.clock()
        audio_ready = self.audio is not None and now - self.audio_at <= self.STALE_S
        vision_fresh = self.vision is not None and now - self.vision_at <= self.STALE_S
        status = self.vision["status"] if vision_fresh else "disconnected"
        state = self.vision["state"] if vision_fresh and status == "ready" else "unknown"
        confidence = self.vision["confidence"] if vision_fresh and status == "ready" else None
        if confidence is not None and not self._confident(self.vision):
            state = "unknown"
        candidate = self._candidate(now)
        if not candidate or candidate != self.candidate:
            self._clear_cue()
        if self.active_cue and now >= self.cue_until:
            self.active_cue = None
        if (candidate and candidate == self.candidate and self.samples >= 3
                and now - self.candidate_at >= self.DWELL_S
                and now - self.last_cue >= self.COOLDOWN_S):
            self.active_cue = candidate
            self.cue_until = now + self.CUE_S
            self.last_cue = now
            self.events.append({"at": round(now, 3), "cue": candidate, "state": state,
                                "source": "camera_cnn"})
        messages = {
            "face_audience": "Try delivering your next sentence toward the audience.",
            "open_posture": "For this exercise, try relaxing your arms for the next sentence.",
            "lift_posture": "Try lifting your head and chest for the next sentence.",
        }
        return {
            "type": "fusion", "schema": 1,
            "audio_ready": audio_ready,
            "session_active": self.session_active,
            "vision_compatible": self.vision_compatible(),
            "vision_status": status, "vision_state": state,
            "vision_confidence": confidence,
            "vision_age_ms": round((now - self.vision_at) * 1000) if self.vision else None,
            "inference_ms": self.vision["inference_ms"] if vision_fresh else None,
            "observation_mode": self.audio.get("obs", True) if audio_ready else True,
            "posture_cues": self.posture_cues,
            "cue": self.active_cue,
            "message": messages.get(self.active_cue, "No combined cue"),
            "alignment": "host-arrival-minus-capture-age",
            "events": list(self.events),
            "score": self._score(),
        }
