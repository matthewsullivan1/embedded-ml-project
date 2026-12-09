#include "OutcomeMatcher.h"

#include <Arduino.h>
#include <cmath>
#include <cstring>

OutcomeMatcher::OutcomeMatcher(
    uint32_t horizonMs,
    uint32_t confirmationGraceMs,
    uint32_t minEnqueueIntervalMs
)
    : horizonMs_(horizonMs),
      confirmationGraceMs_(confirmationGraceMs),
      minEnqueueIntervalMs_(minEnqueueIntervalMs) {
    reset();
}

void OutcomeMatcher::reset() {
    clearPending();
    stats_ = {};
}

void OutcomeMatcher::clearPending() {
    memset(ring_, 0, sizeof(ring_));
    writeIdx_ = 0;
    hasLastEnqueue_ = false;
    lastEnqueueMs_ = 0;
    hasLastEventId_ = false;
    lastMatchedEventId_ = 0;
}

bool OutcomeMatcher::isEmbeddingValid(const float embedding[ModelRunner::kEmbeddingDim]) {
    if (embedding == nullptr) {
        return false;
    }
    float normSq = 0.0f;
    for (size_t i = 0; i < ModelRunner::kEmbeddingDim; i++) {
        if (!std::isfinite(embedding[i])) {
            return false;
        }
        normSq += embedding[i] * embedding[i];
    }
    return std::isfinite(normSq) && normSq > 1e-12f;
}

bool OutcomeMatcher::enqueueForecast(
    uint32_t audioEndMs,
    const float embedding[ModelRunner::kEmbeddingDim],
    float baseRisk,
    float forecastAtTime,
    bool ongoingFiller,
    bool isVoiced,
    const char* profileId,
    uint32_t modelFingerprint
) {
    if (ongoingFiller || !isVoiced || !profileId || !profileId[0]) {
        return false;
    }
    if (!isEmbeddingValid(embedding) ||
        !std::isfinite(baseRisk) || baseRisk < -1e-4f || baseRisk > 1.0001f ||
        !std::isfinite(forecastAtTime) || forecastAtTime < -1e-4f || forecastAtTime > 1.0001f) {
        stats_.skippedInvalid++;
        return false;
    }
    if (hasLastEnqueue_ && (audioEndMs - lastEnqueueMs_) < minEnqueueIntervalMs_) {
        return false;
    }

    PendingPrediction& slot = ring_[writeIdx_];
    if (slot.active) {
        // Queue overflow: discard oldest unresolved forecast rather than fabricating an outcome
        stats_.skippedOverflow++;
    }

    slot = {};
    slot.audioEndMs = audioEndMs;
    slot.horizonEndMs = audioEndMs + horizonMs_;
    memcpy(slot.embedding, embedding, sizeof(slot.embedding));
    slot.baseRisk = baseRisk;
    slot.forecastAtTime = forecastAtTime;
    slot.modelFingerprint = modelFingerprint;
    strncpy(slot.profileId, profileId, sizeof(slot.profileId) - 1);
    slot.profileId[sizeof(slot.profileId) - 1] = '\0';
    slot.active = true;
    slot.eligible = true;
    slot.observedSpeech = false;
    slot.matchedPositive = false;
    slot.matchedEventId = 0;
    slot.skipReason = SkipReason::None;

    writeIdx_ = (writeIdx_ + 1) % kMaxPending;
    hasLastEnqueue_ = true;
    lastEnqueueMs_ = audioEndMs;
    stats_.enqueued++;
    return true;
}

void OutcomeMatcher::recordVoiceActivity(uint32_t audioEndMs, bool isVoiced) {
    if (!isVoiced) {
        return;
    }
    for (size_t i = 0; i < kMaxPending; i++) {
        PendingPrediction& p = ring_[i];
        if (!p.active || p.skipReason != SkipReason::None) {
            continue;
        }
        // Strictly after the forecast window and within its horizon
        if (audioEndMs > p.audioEndMs && audioEndMs <= p.horizonEndMs) {
            p.observedSpeech = true;
        }
    }
}

void OutcomeMatcher::recordUncertainFrame(uint32_t audioEndMs) {
    for (size_t i = 0; i < kMaxPending; i++) {
        PendingPrediction& p = ring_[i];
        if (!p.active || p.matchedPositive || p.skipReason != SkipReason::None) {
            continue;
        }
        if (audioEndMs > p.audioEndMs && audioEndMs <= p.horizonEndMs) {
            p.skipReason = SkipReason::Uncertain;
        }
    }
}

void OutcomeMatcher::recordAudioGap() {
    for (size_t i = 0; i < kMaxPending; i++) {
        PendingPrediction& p = ring_[i];
        if (p.active && p.skipReason == SkipReason::None) {
            p.skipReason = SkipReason::Gap;
        }
    }
}

void OutcomeMatcher::recordIntervention() {
    for (size_t i = 0; i < kMaxPending; i++) {
        PendingPrediction& p = ring_[i];
        if (p.active && !p.matchedPositive && p.skipReason == SkipReason::None) {
            p.skipReason = SkipReason::Intervention;
        }
    }
}

bool OutcomeMatcher::recordFillerOnset(uint32_t onsetMs, uint32_t eventId) {
    if (eventId == 0) {
        return false;
    }
    if (hasLastEventId_ && eventId == lastMatchedEventId_) {
        return false;
    }

    // Find eligible forecasts whose horizon strictly covers onsetMs: audioEndMs < onsetMs <= horizonEndMs.
    // Pick the single earliest eligible forecast to maximize warning lead time and avoid correlated
    // duplicate updates from overlapping windows for the same filler event.
    int bestIdx = -1;
    uint32_t earliestAudioEnd = 0;
    for (size_t i = 0; i < kMaxPending; i++) {
        const PendingPrediction& p = ring_[i];
        if (!p.active || !p.eligible || p.skipReason != SkipReason::None) {
            continue;
        }
        if (p.matchedPositive && p.matchedEventId == eventId) {
            return false;
        }
        if (onsetMs > p.audioEndMs && onsetMs <= p.horizonEndMs) {
            if (!p.matchedPositive) {
                if (bestIdx < 0 || p.audioEndMs < earliestAudioEnd) {
                    bestIdx = static_cast<int>(i);
                    earliestAudioEnd = p.audioEndMs;
                }
            }
        }
    }

    if (bestIdx < 0) {
        return false;
    }

    ring_[bestIdx].matchedPositive = true;
    ring_[bestIdx].matchedEventId = eventId;
    ring_[bestIdx].observedSpeech = true;
    hasLastEventId_ = true;
    lastMatchedEventId_ = eventId;

    // Invalidate other overlapping forecasts covering this onset so they are not trained as negatives
    for (size_t i = 0; i < kMaxPending; i++) {
        if (static_cast<int>(i) == bestIdx) {
            continue;
        }
        PendingPrediction& p = ring_[i];
        if (!p.active || p.matchedPositive || p.skipReason != SkipReason::None) {
            continue;
        }
        if (onsetMs > p.audioEndMs && onsetMs <= p.horizonEndMs) {
            p.skipReason = SkipReason::OverlappedByEvent;
        }
    }
    return true;
}

size_t OutcomeMatcher::resolveExpired(
    uint32_t currentAudioMs,
    PersonalPredictor& predictor,
    const char* activeProfileId,
    uint32_t activeModelFingerprint
) {
    size_t updated = 0;
    for (size_t i = 0; i < kMaxPending; i++) {
        PendingPrediction& p = ring_[i];
        if (!p.active) {
            continue;
        }
        const uint32_t resolveAtMs = p.horizonEndMs + confirmationGraceMs_;
        // Signed wrap-safe comparison: wait until currentAudioMs >= resolveAtMs
        if (static_cast<int32_t>(currentAudioMs - resolveAtMs) < 0) {
            continue;
        }

        // Mark slot consumed before processing
        p.active = false;

        if (!p.eligible ||
            !activeProfileId ||
            strcmp(p.profileId, activeProfileId) != 0 ||
            p.modelFingerprint != activeModelFingerprint) {
            stats_.skippedInvalid++;
            continue;
        }

        if (p.skipReason == SkipReason::Gap) {
            stats_.skippedGap++;
            continue;
        }
        if (p.skipReason == SkipReason::Intervention) {
            stats_.skippedIntervention++;
            continue;
        }
        if (p.skipReason == SkipReason::Uncertain ||
            p.skipReason == SkipReason::OverlappedByEvent ||
            p.skipReason == SkipReason::Invalid) {
            stats_.skippedInvalid++;
            continue;
        }

        if (!p.matchedPositive && !p.observedSpeech) {
            stats_.skippedSilence++;
            continue;
        }

        const bool yBool = p.matchedPositive;
        const float y = yBool ? 1.0f : 0.0f;

        // Prequential evaluation using the forecast stored BEFORE the outcome was known
        const float f = fminf(fmaxf(p.forecastAtTime, 1e-6f), 1.0f - 1e-6f);
        const float b = fminf(fmaxf(p.baseRisk, 1e-6f), 1.0f - 1e-6f);
        const float brier = (f - y) * (f - y);
        const float baseBrier = (b - y) * (b - y);
        const float bce = -(y * logf(f) + (1.0f - y) * logf(1.0f - f));

        if (predictor.learn(p.embedding, p.baseRisk, yBool)) {
            if (yBool) {
                stats_.acceptedPositives++;
            } else {
                stats_.acceptedNegatives++;
            }
            stats_.prequentialBrierSum += brier;
            stats_.baseBrierSum += baseBrier;
            stats_.prequentialBceSum += bce;
            stats_.lastOutcomeForecast = p.forecastAtTime;
            stats_.lastOutcomePositive = yBool;
            stats_.hasLastOutcome = true;
            updated++;

            if (Serial && Serial.availableForWrite() >= 180) {
                Serial.printf(
                    "@JSON {\"type\":\"pred_update\",\"profile\":\"%s\",\"t_ms\":%lu,"
                    "\"forecast\":%.4f,\"base_risk\":%.4f,\"outcome\":%u,"
                    "\"updates\":%lu,\"brier\":%.4f,\"base_brier\":%.4f}\n",
                    p.profileId,
                    static_cast<unsigned long>(p.audioEndMs),
                    p.forecastAtTime,
                    p.baseRisk,
                    yBool ? 1u : 0u,
                    static_cast<unsigned long>(predictor.updateCount()),
                    stats_.meanPrequentialBrier(),
                    stats_.meanBaseBrier()
                );
            }
        } else {
            stats_.skippedInvalid++;
        }
    }
    return updated;
}

size_t OutcomeMatcher::pendingCount() const {
    size_t count = 0;
    for (size_t i = 0; i < kMaxPending; i++) {
        if (ring_[i].active) {
            count++;
        }
    }
    return count;
}
