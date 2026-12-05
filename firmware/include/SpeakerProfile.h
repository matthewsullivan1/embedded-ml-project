#pragma once
#include "SessionMetrics.h"

struct SpeakerProfile {
    static constexpr uint32_t MinimumSessionMs = 30000;
    static constexpr uint32_t CalibrationSessions = 3;

    // Selected manually per user
    uint32_t speakerId = 0;
    uint32_t acceptedSessions = 0;
    uint64_t calibrationDurationMs = 0;
    uint64_t calibrationFillerCount = 0;
    float baselineFillersPerMinute = 0.0f;
    float recentFillersPerMinute = 0.0f;

    bool calibrated() const;
    bool update(const SessionSummary& session);
};
