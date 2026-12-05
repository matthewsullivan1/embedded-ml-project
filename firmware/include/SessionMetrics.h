#pragma once
#include "SpeechObservation.h"

struct SessionSummary {
    uint32_t durationMs = 0;
    uint32_t fillerCount = 0;
    float fillersPerMinute = 0.0f;
    bool valid = false; // False means unavailable, NOT zero fillers.
};

// First milestone: filler rate over total task time, including pauses.
// A missing detector or any audio gap invalidates this simple first version.
class SessionMetrics {
public:
    void begin(bool fillerDetectorAvailable);
    bool add(const SpeechObservation& event);
    void markAudioGap();
    SessionSummary finish(uint32_t durationMs);

private:
    bool active_ = false;
    bool valid_ = false;
    uint32_t fillerCount_ = 0;
    uint32_t lastEndMs_ = 0;
};
