#pragma once

#include <cstddef>
#include <cstdint>

#include "ModelRunner.h"
#include "PersonalPredictor.h"

struct OutcomeStats {
    uint32_t enqueued;
    uint32_t acceptedPositives;
    uint32_t acceptedNegatives;
    uint32_t skippedInvalid;
    uint32_t skippedSilence;
    uint32_t skippedIntervention;
    uint32_t skippedGap;
    uint32_t skippedOverflow;
    float prequentialBrierSum;
    float prequentialBceSum;
    float baseBrierSum;
    float lastOutcomeForecast;
    bool lastOutcomePositive;
    bool hasLastOutcome;

    uint32_t totalAccepted() const { return acceptedPositives + acceptedNegatives; }
    uint32_t totalSkipped() const {
        return skippedInvalid + skippedSilence + skippedIntervention + skippedGap + skippedOverflow;
    }
    float meanPrequentialBrier() const {
        const uint32_t n = totalAccepted();
        return (n > 0) ? (prequentialBrierSum / static_cast<float>(n)) : 0.0f;
    }
    float meanBaseBrier() const {
        const uint32_t n = totalAccepted();
        return (n > 0) ? (baseBrierSum / static_cast<float>(n)) : 0.0f;
    }
    float meanPrequentialBce() const {
        const uint32_t n = totalAccepted();
        return (n > 0) ? (prequentialBceSum / static_cast<float>(n)) : 0.0f;
    }
};

// Delayed forecast-to-outcome matcher for self-supervised on-device predictor learning.
// Stores eligible forecasts BEFORE outcomes are known, prevents future leakage,
// deduplicates overlapping positive windows per filler onset, and skips windows
// affected by audio gaps, coaching interventions, silence-only horizons, or profile switches.
class OutcomeMatcher {
public:
    static constexpr size_t kMaxPending = 16;
    static constexpr uint32_t kDefaultHorizonMs = 1000;
    static constexpr uint32_t kDefaultConfirmationGraceMs = 480;
    static constexpr uint32_t kDefaultMinEnqueueIntervalMs = 240;

    explicit OutcomeMatcher(
        uint32_t horizonMs = kDefaultHorizonMs,
        uint32_t confirmationGraceMs = kDefaultConfirmationGraceMs,
        uint32_t minEnqueueIntervalMs = kDefaultMinEnqueueIntervalMs
    );

    void reset();
    void clearPending();

    // Store an eligible pre-filler forecast before its outcome is known.
    bool enqueueForecast(
        uint32_t audioEndMs,
        const float embedding[ModelRunner::kEmbeddingDim],
        float baseRisk,
        float forecastAtTime,
        bool ongoingFiller,
        bool isVoiced,
        const char* profileId,
        uint32_t modelFingerprint
    );

    // Record normal speech activity inside active horizons so silence-only horizons are skipped.
    void recordVoiceActivity(uint32_t audioEndMs, bool isVoiced);

    // Mark active horizons containing an ambiguous/uncertain detection as unknown (not negative).
    void recordUncertainFrame(uint32_t audioEndMs);

    // Invalidate all currently active pending forecasts when audio is dropped or a cue fires.
    void recordAudioGap();
    void recordIntervention();

    // Match a confirmed, deduplicated filler onset strictly inside (audioEndMs, horizonEndMs].
    // Caps matches to at most one forecast per eventId and invalidates other overlapping windows
    // so they are never falsely trained as negative examples.
    bool recordFillerOnset(uint32_t onsetMs, uint32_t eventId);

    // Resolve forecasts whose (horizonEndMs + confirmationGraceMs) has expired and update predictor.
    // Returns number of accepted updates performed.
    size_t resolveExpired(
        uint32_t currentAudioMs,
        PersonalPredictor& predictor,
        const char* activeProfileId,
        uint32_t activeModelFingerprint
    );

    size_t pendingCount() const;
    const OutcomeStats& stats() const { return stats_; }
    uint32_t horizonMs() const { return horizonMs_; }
    uint32_t confirmationGraceMs() const { return confirmationGraceMs_; }

private:
    enum class SkipReason : uint8_t {
        None = 0,
        Invalid,
        Gap,
        Intervention,
        Uncertain,
        OverlappedByEvent
    };

    struct PendingPrediction {
        uint32_t audioEndMs;
        uint32_t horizonEndMs;
        float embedding[ModelRunner::kEmbeddingDim];
        float baseRisk;
        float forecastAtTime;
        uint32_t modelFingerprint;
        char profileId[16];
        bool active;
        bool eligible;
        bool observedSpeech;
        bool matchedPositive;
        uint32_t matchedEventId;
        SkipReason skipReason;
    };

    PendingPrediction ring_[kMaxPending] = {};
    size_t writeIdx_ = 0;
    uint32_t horizonMs_ = kDefaultHorizonMs;
    uint32_t confirmationGraceMs_ = kDefaultConfirmationGraceMs;
    uint32_t minEnqueueIntervalMs_ = kDefaultMinEnqueueIntervalMs;
    bool hasLastEnqueue_ = false;
    uint32_t lastEnqueueMs_ = 0;
    bool hasLastEventId_ = false;
    uint32_t lastMatchedEventId_ = 0;
    OutcomeStats stats_ = {};

    static bool isEmbeddingValid(const float embedding[ModelRunner::kEmbeddingDim]);
};
