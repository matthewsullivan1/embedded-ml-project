"""Conservative decision-level fusion. No inference or emotion estimation here."""

import math
import time
from collections import deque


STATES = {"front_facing", "arms_crossed", "turned_away", "unknown"}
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
    ALERT_ONSET_S = 1.0   # bad posture must hold this long before the light blinks
    SPEECH_HOLD_S = 1.5   # keep blinking through short pauses between words
    SCORE_MIN_S = 3.0     # don't show a score until this much speaking time is measured
    SCORE_MAX_DT = 0.5    # a stalled tick can't add more than this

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
        self.speech_at = float("-inf")
        self.bad_since = None
        self.ended = False
        self._reset_score()

    def set_session(self, active):
        if self.session_active != active:
            self._clear_cue()
            self.score_at = None  # no credit for time spent paused
        if active and self.ended:
            self._reset_score()
            self.ended = False
        self.session_active = active

    def end_session(self):
        """Stop coaching and freeze the score as the session's final score."""
        self.set_session(False)
        self.ended = True

    def _reset_score(self):
        self.score_at = None
        self.speech_s = self.fluency_sum = self.body_s = self.body_good_s = 0.0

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
        if packet["label"] != "silence":
            self.speech_at = self.audio_at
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

    def _speaking(self, now):
        return (self.session_active and self.audio is not None
                and now - self.audio_at <= self.STALE_S and now - self.speech_at <= self.SPEECH_HOLD_S)

    def _good_position(self, now):
        """True/False for a usable fresh pose; None when the camera can't tell."""
        pose = self.pose if self.pose and now - self.pose_at <= self.STALE_S else None
        if not pose or pose.get("status") != "ready":
            return None
        if not pose.get("person_present"):
            return False
        if not pose.get("geometry_ready"):
            return None
        return not ((pose.get("calibrated") and pose.get("slouching"))
                    or pose.get("uneven_shoulders") or pose.get("turned_away"))

    def _score_tick(self, now):
        if self.score_at is not None and self._speaking(now):
            dt = min(max(now - self.score_at, 0.0), self.SCORE_MAX_DT)
            if finite_number(self.audio.get("fluency")):
                self.speech_s += dt
                self.fluency_sum += self.audio["fluency"] * dt
            good = self._good_position(now)
            if good is not None:
                self.body_s += dt
                self.body_good_s += dt if good else 0.0
        self.score_at = now if self.session_active else None

    def _score(self):
        speech = self.fluency_sum / self.speech_s if self.speech_s >= self.SCORE_MIN_S else None
        body = 100.0 * self.body_good_s / self.body_s if self.body_s >= self.SCORE_MIN_S else None
        both = speech is not None and body is not None
        return {"speech": None if speech is None else round(speech),
                "body": None if body is None else round(body),
                "combined": round(0.5 * speech + 0.5 * body) if both else None,
                "final": self.ended}

    def posture_alert(self):
        """True while the speaker is talking in a live session and posture is off."""
        now = self.clock()
        bad = (self._speaking(now) and not self.audio.get("obs", True)
               and self._good_position(now) is False)
        if not bad:
            self.bad_since = None
            return False
        if self.bad_since is None:
            self.bad_since = now
        return now - self.bad_since >= self.ALERT_ONSET_S

    def vision_compatible(self):
        return bool(self.vision and self.vision.get("preprocessing")
                    and self.vision.get("preprocessing") == self.vision.get("model_preprocessing"))

    def _candidate(self, now):
        if (not self.session_active or not self.audio
                or now - self.audio_at > self.STALE_S
                or self.audio.get("obs", True)
                or self.audio["label"] == "silence"):
            return None
        cnn = (self.vision and now - self.vision_at <= self.STALE_S
               and abs(self.audio_at - self.vision_at) <= self.ALIGN_S
               and self.vision["status"] == "ready"
               and self.vision["confidence"] >= self.MIN_CONFIDENCE
               and self.vision_compatible())
        pose = (self.pose if self.pose and now - self.pose_at <= self.STALE_S
                and abs(self.audio_at - self.pose_at) <= self.ALIGN_S
                and self.pose.get("status") == "ready" and self.pose.get("person_present") else {})
        if (cnn and self.vision["state"] == "turned_away") or pose.get("turned_away"):
            return "face_audience"
        if self.posture_cues and ((cnn and self.vision["state"] == "arms_crossed") or pose.get("arms_crossed")):
            return "open_posture"
        if pose.get("calibrated") and pose.get("slouching"):
            return "lift_posture"
        if pose.get("uneven_shoulders"):
            return "level_shoulders"
        if pose.get("hands_static"):
            return "natural_gesture"
        return None

    def snapshot(self):
        now = self.clock()
        self._score_tick(now)
        audio_ready = self.audio is not None and now - self.audio_at <= self.STALE_S
        vision_fresh = self.vision is not None and now - self.vision_at <= self.STALE_S
        status = self.vision["status"] if vision_fresh else "disconnected"
        state = self.vision["state"] if vision_fresh and status == "ready" else "unknown"
        confidence = self.vision["confidence"] if vision_fresh and status == "ready" else None
        if confidence is not None and confidence < self.MIN_CONFIDENCE:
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
                                "source": "camera+pose" if self.vision_compatible() else "companion_pose"})
        messages = {
            "face_audience": "Try delivering your next sentence toward the audience.",
            "open_posture": "For this exercise, try relaxing your arms for the next sentence.",
            "lift_posture": "Try returning to your calibrated upright position.",
            "level_shoulders": "Try leveling your shoulders for the next sentence.",
            "natural_gesture": "Try a natural hand gesture to emphasize your next point.",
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
