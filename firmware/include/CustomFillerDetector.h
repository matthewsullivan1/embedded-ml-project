#pragma once

#include <cstddef>
#include <cstdint>

#include "AudioConfig.h"

struct CustomFillerSlotInfo {
    bool active;
    bool enabled;
    char word[16];
    float threshold;
    uint32_t hitCount;
    uint32_t falseAlarmCount;
};

struct CustomEnrollStatus {
    bool enrolling;
    bool positivePhase;
    bool lastFailed;
    const char* lastFailReason;
    size_t targetSlot;
    char word[16];
    size_t captured;
    size_t needed;
    char prompt[96];
};

struct CustomDetectResult {
    bool detected;
    size_t slot;
    char word[16];
    float confidence;  // 0.0 .. 1.0 calibrated match score
    float distance;    // normalized Subsequence DTW distance (lower = closer)
};

// On-device few-shot custom filler word detector using int8 CMVN MFCC templates
// and banded Subsequence DTW. Supports up to 3 user-enrolled words per profile
// (e.g. "ani", "like", "basically") in ~2.5 KB RAM/NVS and < 1 ms/word on ESP32-S3.
class CustomFillerDetector {
public:
    static constexpr size_t kMaxWords = 3;
    static constexpr size_t kTemplatesPerWord = 4;
    static constexpr size_t kEnrollPosTarget = 5;  // record 5, keep best 4
    static constexpr size_t kEnrollNegTarget = 6;  // normal speech windows for auto-threshold
    static constexpr size_t kTemplateFrames = 16;
    static constexpr size_t kNumCepstra = AudioConfig::MFCC_COUNT - 1;  // C1..C12 (volume-invariant)

    static constexpr size_t kWarmupSteps = 4;
    static constexpr size_t kPosMinSpacingSteps = 4;  // ~0.96s between spoken repetitions
    static constexpr size_t kNegMinSpacingSteps = 2;  // ~0.48s between negative speech windows
    static constexpr size_t kMaxStepsPerPhase = 90;   // ~21s timeout per phase
    static constexpr uint8_t kCooldownSteps = 4;      // ~0.96s dedup cooldown per word

    static constexpr float kMinEnergyRange = 3.5f;
    static constexpr size_t kMinActiveFrames = 6;
    static constexpr size_t kMaxActiveFrames = 44;
    static constexpr size_t kMaxConsonantDipFrames = 5;  // bridge stop closures (e.g. /t/ in "matlab")
    static constexpr float kMinThreshold = 0.15f;
    static constexpr float kMaxThreshold = 0.65f;
    static constexpr float kDefaultThreshold = 0.28f;

    bool begin(const char* profileId = "user1");
    bool switchProfile(const char* profileId);
    const char* profileId() const { return profileId_; }

    // Guided 2-phase enrollment: 5 spoken repetitions of `word`, then 6 normal-speech windows.
    // Returns false if word is invalid or no slot is available (when slotIdx >= kMaxWords).
    bool startEnrollment(const char* word, int requestedSlot = -1);
    void cancelEnrollment();
    bool isEnrolling() const { return enrolling_; }
    CustomEnrollStatus enrollStatus() const;

    // Feed live MFCC window while enrolling. Returns true only when full enrollment succeeds.
    bool feedEnrollmentStep(
        const float features[AudioConfig::FEATURE_FRAME_COUNT][AudioConfig::MFCC_COUNT],
        bool isVoiced
    );

    // Run Subsequence DTW across all active, enabled custom words on a live voiced window.
    CustomDetectResult detect(
        const float features[AudioConfig::FEATURE_FRAME_COUNT][AudioConfig::MFCC_COUNT],
        bool isVoiced
    );

    // Self-learning threshold refinement from post-session user feedback.
    bool refineThreshold(size_t slot, bool wasFalsePositive);
    bool setSlotEnabled(size_t slot, bool enabled);
    bool deleteSlot(size_t slot);
    void resetProfile();
    bool saveIfDirty();

    size_t activeCount() const;
    CustomFillerSlotInfo slotInfo(size_t slot) const;
    bool isDirty() const { return dirty_; }

    // Exposed helpers for deterministic unit testing
    static bool extractNormalizedTemplate(
        const float features[AudioConfig::FEATURE_FRAME_COUNT][AudioConfig::MFCC_COUNT],
        int8_t outTemplate[kTemplateFrames][kNumCepstra]
    );
    static void normalizeWindow(
        const float features[AudioConfig::FEATURE_FRAME_COUNT][AudioConfig::MFCC_COUNT],
        int8_t outWindow[AudioConfig::FEATURE_FRAME_COUNT][kNumCepstra]
    );
    static float subsequenceDtwDistance(
        const int8_t tmpl[kTemplateFrames][kNumCepstra],
        const int8_t window[AudioConfig::FEATURE_FRAME_COUNT][kNumCepstra],
        size_t minEndFrame = 20
    );
    static float templatePairDistance(
        const int8_t a[kTemplateFrames][kNumCepstra],
        const int8_t b[kTemplateFrames][kNumCepstra]
    );

private:
    static constexpr uint32_t kBlobMagic = 0x43465744u;  // "CFWD"
    static constexpr uint16_t kBlobSchemaVersion = 1u;

    struct WordSlot {
        bool active;
        bool enabled;
        char word[16];
        float threshold;
        uint32_t hitCount;
        uint32_t falseAlarmCount;
        uint8_t templateCount;
        int8_t templates[kTemplatesPerWord][kTemplateFrames][kNumCepstra];
    };

    struct PersistedWordBlob {
        uint32_t magic;
        uint16_t schemaVersion;
        uint16_t numCepstra;
        uint8_t templateFrames;
        uint8_t templateCount;
        uint8_t enabled;
        uint8_t reserved;
        char word[16];
        float threshold;
        uint32_t hitCount;
        uint32_t falseAlarmCount;
        int8_t templates[kTemplatesPerWord][kTemplateFrames][kNumCepstra];
    };

    char profileId_[16] = "user1";
    WordSlot slots_[kMaxWords] = {};
    uint8_t cooldowns_[kMaxWords] = {};
    bool slotDirty_[kMaxWords] = {};
    bool dirty_ = false;

    // Enrollment state (allocated only in small stack/member scratch, no heap churn)
    bool enrolling_ = false;
    bool positivePhase_ = true;
    bool lastFailed_ = false;
    const char* lastFailReason_ = "";
    size_t enrollSlot_ = 0;
    char enrollWord_[16] = "";
    size_t enrollElapsedSteps_ = 0;
    size_t stepsSinceLastCapture_ = 0;
    size_t posCaptured_ = 0;
    size_t negCaptured_ = 0;
    int8_t posBuffer_[kEnrollPosTarget][kTemplateFrames][kNumCepstra] = {};
    float negDistances_[kEnrollNegTarget] = {};
    float enrollPosRefDist_ = 0.0f;

    static bool sanitizeWord(const char* raw, char out[16]);
    void buildSlotKey(size_t slot, char outKey[16]) const;
    bool loadSlot(size_t slot);
    bool saveSlot(size_t slot);
    void failEnrollment(const char* reason);
    void announceEnrollProgress() const;
    int findSlotForWord(const char* cleanWord, int requestedSlot) const;
};
