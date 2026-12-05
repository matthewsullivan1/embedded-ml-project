#pragma once

#include <cstddef>
#include <cstdint>

#include "AudioConfig.h"

class ModelRunner {
public:
    static constexpr size_t kNumClasses = 4;
    static constexpr size_t kEmbeddingDim = 64;
    static constexpr size_t kTensorArenaSize = 96 * 1024;
    static constexpr const char* kClassNames[kNumClasses] = {
        "silence", "speech", "uh", "um"
    };

    bool begin();

    bool predict(
        const float features[AudioConfig::FEATURE_FRAME_COUNT][AudioConfig::MFCC_COUNT],
        float outProbs[kNumClasses],
        float outEmbedding[kEmbeddingDim],
        uint32_t& elapsedMs
    );

    size_t arenaUsedBytes() const;

private:
    bool initialized_ = false;
    size_t arenaUsed_ = 0;
};
