#pragma once

#include <cstddef>
#include <cstdint>

#include "AudioConfig.h"

class ModelRunner {
public:
    static constexpr size_t kNumClasses = 4;
    static constexpr size_t kEmbeddingDim = 64;
    static constexpr size_t kTensorArenaSize = 64 * 1024;
    static constexpr const char* kClassNames[kNumClasses] = {
        "silence", "speech", "uh", "um"
    };

    bool begin();

    bool predict(
        const float features[AudioConfig::FEATURE_FRAME_COUNT][AudioConfig::MFCC_COUNT],
        float outProbs[kNumClasses],
        float outEmbedding[kEmbeddingDim],
        float& outPreFillerRisk,
        uint32_t& elapsedMs
    );

    bool hasPreFillerHead() const { return hasPreFillerHead_; }
    size_t arenaUsedBytes() const;
    uint32_t modelFingerprint() const { return modelFingerprint_; }

private:
    bool initialized_ = false;
    bool hasPreFillerHead_ = false;
    size_t arenaUsed_ = 0;
    uint32_t modelFingerprint_ = 0;
};
