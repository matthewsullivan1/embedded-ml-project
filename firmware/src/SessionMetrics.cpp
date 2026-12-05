#include "SessionMetrics.h"
#include <cmath>

void SessionMetrics::begin(bool fillerDetectorAvailable) {
    active_ = true;
    valid_ = fillerDetectorAvailable;
    fillerCount_ = 0;
    lastEndMs_ = 0;
}

bool SessionMetrics::add(const SpeechObservation& event) {
    // Events must arrive in time order and must not overlap.
    // 0.8 is a provisional threshold to tune using validation data.
    if (!active_ || !valid_ || !std::isfinite(event.confidence) ||
        event.confidence < 0.8f || event.confidence > 1.0f ||
        event.endMs <= event.startMs || event.startMs < lastEndMs_) {
        return false;
    }
    ++fillerCount_;
    lastEndMs_ = event.endMs;
    return true;
}

void SessionMetrics::markAudioGap() {
    valid_ = false;
}

SessionSummary SessionMetrics::finish(uint32_t durationMs) {
    SessionSummary result;
    result.durationMs = durationMs;
    result.fillerCount = fillerCount_;
    result.valid = active_ && valid_ && durationMs > 0 && lastEndMs_ <= durationMs;
    if (result.valid) {
        result.fillersPerMinute = fillerCount_ * 60000.0f / durationMs;
    }
    active_ = false;
    return result;
}
