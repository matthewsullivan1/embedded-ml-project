#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

#include "ModelRunner.h"
#include "PersonalAdapter.h"

struct CorrectionEvent {
    uint32_t eventId;
    uint32_t audioEndMs;
    float embedding[ModelRunner::kEmbeddingDim];
    float baseProbs[ModelRunner::kNumClasses];
    uint8_t predictedClass;
    bool isFillerCandidate;
    bool corrected;
    bool active;
    char profileId[16];
    uint32_t modelFingerprint;
};

// Bounded ring buffer of recent candidate windows (both filler detections and sampled
// speech windows) so the user can submit confirmed post-session corrections by event_id.
class CorrectionHistory {
public:
    static constexpr size_t kMaxEvents = 24;

    void clear() {
        memset(events_, 0, sizeof(events_));
        writeIdx_ = 0;
    }

    void resetAll() {
        clear();
        nextEventId_ = 1;
    }

    uint32_t recordEvent(
        uint32_t audioEndMs,
        const float embedding[ModelRunner::kEmbeddingDim],
        const float baseProbs[ModelRunner::kNumClasses],
        uint8_t predictedClass,
        bool isFillerCandidate,
        const char* profileId,
        uint32_t modelFingerprint
    ) {
        if (!embedding || !baseProbs || !profileId || !profileId[0] ||
            predictedClass >= ModelRunner::kNumClasses) {
            return 0;
        }

        CorrectionEvent& slot = events_[writeIdx_];
        slot = {};
        slot.eventId = nextEventId_++;
        if (nextEventId_ == 0) {
            nextEventId_ = 1;
        }
        slot.audioEndMs = audioEndMs;
        memcpy(slot.embedding, embedding, sizeof(slot.embedding));
        memcpy(slot.baseProbs, baseProbs, sizeof(slot.baseProbs));
        slot.predictedClass = predictedClass;
        slot.isFillerCandidate = isFillerCandidate;
        slot.corrected = false;
        slot.active = true;
        strncpy(slot.profileId, profileId, sizeof(slot.profileId) - 1);
        slot.profileId[sizeof(slot.profileId) - 1] = '\0';
        slot.modelFingerprint = modelFingerprint;

        writeIdx_ = (writeIdx_ + 1) % kMaxEvents;
        return slot.eventId;
    }

    // Validate eventId, profile, model fingerprint, and duplicate status before invoking
    // on-device PersonalAdapter::learnFromCorrection().
    bool applyCorrection(
        uint32_t eventId,
        uint8_t correctClass,
        const char* activeProfileId,
        uint32_t activeModelFingerprint,
        PersonalAdapter& adapter
    ) {
        if (eventId == 0 ||
            correctClass >= ModelRunner::kNumClasses ||
            !activeProfileId || !activeProfileId[0]) {
            return false;
        }

        for (size_t i = 0; i < kMaxEvents; i++) {
            CorrectionEvent& e = events_[i];
            if (!e.active || e.eventId != eventId) {
                continue;
            }
            if (e.corrected) {
                return false;
            }
            if (strcmp(e.profileId, activeProfileId) != 0 ||
                e.modelFingerprint != activeModelFingerprint) {
                return false;
            }
            if (!adapter.learnFromCorrection(e.embedding, e.baseProbs, correctClass)) {
                return false;
            }
            e.corrected = true;
            return true;
        }
        return false;
    }

    const CorrectionEvent* findById(uint32_t eventId) const {
        if (eventId == 0) {
            return nullptr;
        }
        for (size_t i = 0; i < kMaxEvents; i++) {
            if (events_[i].active && events_[i].eventId == eventId) {
                return &events_[i];
            }
        }
        return nullptr;
    }

    // Copy up to maxOut newest active events (most recent first) for dashboard/serial inspection.
    size_t recentEvents(const CorrectionEvent** outList, size_t maxOut) const {
        if (!outList || maxOut == 0) {
            return 0;
        }
        size_t found = 0;
        for (size_t offset = 1; offset <= kMaxEvents && found < maxOut; offset++) {
            const size_t idx = (writeIdx_ + kMaxEvents - offset) % kMaxEvents;
            if (events_[idx].active) {
                outList[found++] = &events_[idx];
            }
        }
        return found;
    }

private:
    CorrectionEvent events_[kMaxEvents] = {};
    size_t writeIdx_ = 0;
    uint32_t nextEventId_ = 1;
};
