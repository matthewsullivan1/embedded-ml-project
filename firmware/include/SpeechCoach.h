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
    float rawPreFillerProb;     // 0.0 .. 1.0 raw or personalized pre-filler probability
    float hesitationRisk;       // 0.0 .. 1.0 3-5s smoothed pre-filler risk trend
    bool earlyWarning;          // true when persistent risk triggers a coaching cue
    bool newFillerEvent;        // true on rising edge of a confident uh/um event
    bool ongoingFiller;         // true while a confirmed filler event is active
    bool uncertainFillerFrame;  // true on an unconfirmed 1-step soft filler blip
    bool isVoiced;              // true when frame is non-silence
    uint8_t fillerStreak;       // consecutive soft filler frames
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
    static constexpr float kCombinedFillerThresh = 0.74f;
    static constexpr float kUhSoloThresh = 0.65f;   // sustained "uh" threshold (2 steps)
    static constexpr float kUmSoloThresh = 0.72f;   // sustained "um" threshold (2 steps)
    static constexpr float kFillerSpeechMargin = 0.25f;  // combinedFiller - probs[speech]
    static constexpr float kUhInstantThresh = 0.93f; // single-step isolated "uh" threshold
    static constexpr float kUmInstantThresh = 0.95f; // single-step isolated "um" threshold
    static constexpr float kInstantMaxSpeechProb = 0.06f;
    static constexpr uint8_t kFillerCooldownSteps = 5;  // ~1.20s dedup cooldown
    static constexpr float kSilenceThresh = 0.60f;
    static constexpr float kPauseAlertSec = 2.0f;
    static constexpr float kEarlyWarnThresh = 0.55f;
    static constexpr uint8_t kEarlyWarnPersistSteps = 3;   // require persistent elevated trend (~0.72s)
    static constexpr uint8_t kEarlyWarnCooldownSteps = 50; // ~12s cue cooldown (10-15s target)

    void reset();

    // A custom-word match may override CNN uh/um only when the CNN itself leans speech:
    // "ani" and "um" share a vowel + nasal, so the DTW template otherwise steals real ums.
    static bool customOverridesCnn(const float probs[ModelRunner::kNumClasses]) {
        return probs[2] + probs[3] < probs[1];
    }

    CoachSnapshot update(
        const float features[AudioConfig::FEATURE_FRAME_COUNT][AudioConfig::MFCC_COUNT],
        const float probs[ModelRunner::kNumClasses],
        float preFillerProb,
        bool hasPreFillerHead,
        float stepSec,
        bool observationMode = false,
        bool suppressFillerEvent = false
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
    uint8_t highRiskStreak_ = 0;
    float prevFillerSoftProb_ = 0.0f;
    float smoothedRisk_ = 0.0f;
    float smoothedExpress_ = 55.0f;

    static void extractAcoustics(
        const float features[AudioConfig::FEATURE_FRAME_COUNT][AudioConfig::MFCC_COUNT],
        float& outEnergy,
        float& outFlux
    );
};
