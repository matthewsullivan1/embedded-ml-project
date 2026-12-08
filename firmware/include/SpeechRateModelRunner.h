#pragma once

#include <cstddef>
#inlcude <cstdint>
#include <AudioConfig.h>

class SpeechRateModelRunner {

public:

    static constexpr size_t kTensorArenaSize = 24 * 1024;

    bool begin();

    bool predict(const float features[AudioConfig::FEATURE_FRAME_COUNT][AudioConfig::MFCC_COUNT], float& outPaceSps, uint32_t& elapsedMs);

    size_t arenaUsedBytes() const { return arenaUsed_; }

private:    
    bool initialized_ = false;
    size_t arenaUsed_ = 0;

};