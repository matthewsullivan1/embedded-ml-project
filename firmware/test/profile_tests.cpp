#include "FeedbackPolicy.h"
#include <cassert>
#include <cmath>
#include <limits>

bool near(float a, float b) { return std::fabs(a - b) < 0.001f; }

int main() {
    SessionMetrics session;
    assert(!session.add({0, 100, 0.95f}));
    session.begin(true);
    assert(session.add({100, 300, 0.95f}));
    assert(!session.add({100, 300, 0.95f})); // Duplicate window.
    assert(!session.add({250, 400, 0.95f})); // Overlapping event.
    assert(!session.add({400, 500, 0.2f}));
    assert(!session.add({400, 500, std::numeric_limits<float>::quiet_NaN()}));
    assert(!session.add({500, 400, 0.95f}));
    const auto summary = session.finish(30000);
    assert(summary.valid && summary.fillerCount == 1);
    assert(near(summary.fillersPerMinute, 2));
    assert(!session.finish(30000).valid); // Closed session.

    session.begin(false);
    assert(!session.finish(60000).valid); // Unavailable is not zero.
    session.begin(true);
    session.markAudioGap();
    assert(!session.finish(60000).valid);
    session.begin(true);
    assert(!session.finish(0).valid);
    session.begin(true);
    assert(session.add({100, 200, 0.95f}));
    assert(!session.finish(150).valid); // Event outside session.

    SpeakerProfile profile;
    FeedbackPolicy policy;
    assert(!profile.update(SessionSummary{}));
    SessionSummary shortSession;
    shortSession.valid = true;
    shortSession.durationMs = 1000;
    assert(!profile.update(shortSession));
    assert(policy.evaluate(profile, summary).status == FeedbackStatus::Calibrating);
    assert(profile.update(summary)); // 1 filler / 30 seconds.
    session.begin(true);
    const auto zero = session.finish(60000);
    assert(zero.valid && near(zero.fillersPerMinute, 0));
    assert(profile.update(zero));
    assert(profile.update(summary));
    assert(profile.calibrated());
    assert(near(profile.baselineFillersPerMinute, 1)); // 2 / 120 seconds.
    const auto feedback = policy.evaluate(profile, zero);
    assert(feedback.status == FeedbackStatus::Compared);
    assert(near(feedback.differenceFromBaseline, -1));
    assert(profile.update(zero));
    assert(near(profile.baselineFillersPerMinute, 1)); // Frozen baseline.
    assert(near(profile.recentFillersPerMinute, 0.9f));
    assert(profile.acceptedSessions == 4);
}
