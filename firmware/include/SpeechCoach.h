#pragma once

#include <cstddef>
#include <cstdint>

#include "AudioConfig.h"
#include "ModelRunner.h"

struct CoachSnapshot {
    uint8_t labelIdx;
    float confidence;
    float energyC0;
    float spectralFlux;
    float rawPreFillerProb;     // 0.0 .. 1.0 raw neural-network pre-filler probability
    float hesitationRisk;       // 0.0 .. 1.0 smoothed pre-filler warning score
    bool earlyWarning;          // true when pre-filler head fires before a full filler
    bool newFillerEvent;        // true on rising edge of a confident uh/um event
    bool longPauseActive;       // true when current mid-talk silence streak >= 2.0s
    float silenceStreakSec;

    // 60-second rolling speaking metrics
    float windowSeconds;
    uint16_t uhEvents60s;
    uint16_t umEvents60s;
    uint16_t awkwardPauses60s;
    uint16_t earlyWarnings60s;
    float fillersPerMin;
    float expressivenessScore;  // 0 .. 100 (low = monotone, high = expressive)
    float fluencyScore;         // 0 .. 100 overall delivery rating
    const char* deliveryTag;    // "READY", "MONOTONE", "HESITANT", "STEADY", "EXPRESSIVE"
};

// 1-minute temporal speaking coach that tracks delivery patterns, predicts early
// hesitation before a filler word occurs, and computes a live 0-100 fluency rating.
class SpeechCoach {
public:
    static constexpr size_t kWindowSteps = 250;     // 250 * 0.24s = 60 seconds
    static constexpr float kCombinedFillerThresh = 0.60f;
    static constexpr float kUhSoloThresh = 0.48f;   // sustained "uh" threshold (2 steps)
    static constexpr float kUmSoloThresh = 0.68f;   // sustained "um" threshold (2 steps)
    static constexpr float kUhInstantThresh = 0.78f; // single-step crisp "uh" threshold
    static constexpr float kUmInstantThresh = 0.86f; // single-step crisp "um" (rejects quick "and")
    static constexpr float kSilenceThresh = 0.60f;
    static constexpr float kPauseAlertSec = 2.0f;
    static constexpr float kEarlyWarnThresh = 0.55f;

    void reset();

    CoachSnapshot update(
        const float features[AudioConfig::FEATURE_FRAME_COUNT][AudioConfig::MFCC_COUNT],
        const float probs[ModelRunner::kNumClasses],
        float preFillerProb,
        bool hasPreFillerHead,
        float stepSec
    );

    void printReport(const CoachSnapshot& snap) const;

private:
    struct StepRecord {
        float energy;
        float flux;
        uint8_t label;
        // History only needs the steady-speech predicate, not all four probabilities.
        bool steadySpeech;
        bool uhEvent;
        bool umEvent;
        bool pauseEvent;
        bool earlyWarnEvent;
    };

    static_assert(sizeof(StepRecord) <= 16, "Keep the 250-step history compact");

    StepRecord history_[kWindowSteps] = {};
    size_t writeIdx_ = 0;
    size_t count_ = 0;

    bool hasSpoken_ = false;
    float silenceStreakSec_ = 0.0f;
    bool pauseCountedThisStreak_ = false;
    uint8_t fillerCooldownSteps_ = 0;
    uint8_t fillerStreak_ = 0;
    uint8_t earlyWarnCooldownSteps_ = 0;
    float prevFillerSoftProb_ = 0.0f;
    float smoothedRisk_ = 0.0f;
    float smoothedExpress_ = 55.0f;

    static void extractAcoustics(
        const float features[AudioConfig::FEATURE_FRAME_COUNT][AudioConfig::MFCC_COUNT],
        float& outEnergy,
        float& outFlux
    );
};
