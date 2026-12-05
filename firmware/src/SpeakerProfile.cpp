#include "SpeakerProfile.h"
#include <cmath>

bool SpeakerProfile::calibrated() const {
    return acceptedSessions >= CalibrationSessions;
}

bool SpeakerProfile::update(const SessionSummary& session) {
    if (!session.valid || session.durationMs < MinimumSessionMs ||
        !std::isfinite(session.fillersPerMinute) || session.fillersPerMinute < 0) {
        return false;
    }

    if (!calibrated()) {
        // Pool counts and duration so longer calibration sessions contribute more.
        calibrationDurationMs += session.durationMs;
        calibrationFillerCount += session.fillerCount;
        baselineFillersPerMinute = static_cast<float>(
            calibrationFillerCount * 60000.0 / calibrationDurationMs);
        recentFillersPerMinute = baselineFillersPerMinute;
    } else {
        // After calibration the baseline stays fixed. Each qualifying practice
        // session has 10% influence on the recent average, regardless of length.
        recentFillersPerMinute += 0.1f *
            (session.fillersPerMinute - recentFillersPerMinute);
    }
    ++acceptedSessions;
    return true;
}
