// Desktop example: simulated model events; no ESP32 or microphone required.
#include "FeedbackPolicy.h"
#include <cstdio>

int main() {
    SpeakerProfile profile;
    profile.speakerId = 1;
    FeedbackPolicy policy;

    // Three baseline sessions at 9/min, then practice at 6/min.
    const unsigned counts[] = {9, 9, 9, 9};
    for (unsigned count : counts) {
        SessionMetrics session;
        session.begin(true); // The simulated detector is available.
        for (unsigned i = 0; i < count; ++i) {
            session.add({1000 + i * 2000, 1300 + i * 2000, 0.95f});
        }
        const SessionSummary summary = session.finish(60000);
        const Feedback feedback = policy.evaluate(profile, summary);
        profile.update(summary); // Compare BEFORE updating history.

        if (feedback.status == FeedbackStatus::Compared) {
            std::printf("Today: %.1f/min; baseline: %.1f/min; difference: %+.1f/min\n",
                        feedback.sessionFillersPerMinute,
                        profile.baselineFillersPerMinute,
                        feedback.differenceFromBaseline);
        } else {
            std::printf("Calibration session %u recorded\n",
                        static_cast<unsigned>(profile.acceptedSessions));
        }
    }
}
