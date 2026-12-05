#include "FeedbackPolicy.h"
#include <cmath>

Feedback FeedbackPolicy::evaluate(const SpeakerProfile& profile,
                                  const SessionSummary& session) const {
    Feedback result;
    if (!session.valid || session.durationMs < SpeakerProfile::MinimumSessionMs ||
        !std::isfinite(session.fillersPerMinute) || session.fillersPerMinute < 0) {
        return result;
    }
    result.sessionFillersPerMinute = session.fillersPerMinute;
    if (!profile.calibrated()) {
        result.status = FeedbackStatus::Calibrating;
    } else {
        result.status = FeedbackStatus::Compared;
        result.differenceFromBaseline =
            session.fillersPerMinute - profile.baselineFillersPerMinute;
    }
    return result;
}
