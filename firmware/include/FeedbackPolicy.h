#pragma once
#include "SpeakerProfile.h"

enum class FeedbackStatus { 
    Unavailable, 
    Calibrating, 
    Compared 
};

struct Feedback {
    FeedbackStatus status = FeedbackStatus::Unavailable;
    float sessionFillersPerMinute = 0.0f;

    // Negative means fewer fillers than the initial baseline. This is a
    // descriptive difference, not a claim of statistically significant change.
    float differenceFromBaseline = 0.0f;
};

class FeedbackPolicy {

public:
    Feedback evaluate(const SpeakerProfile& profile, const SessionSummary& session) const;
};
