#pragma once
#include <cstdint>

// One FINAL filler event, not a prediction for every audio frame.
// The model adapter must combine overlapping predictions before emitting this.
// Times are milliseconds from the start of the current session.
struct SpeechObservation {
    uint32_t startMs;
    uint32_t endMs;
    float confidence; // Model score in [0, 1]; not necessarily a probability.
};
