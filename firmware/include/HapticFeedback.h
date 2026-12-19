#pragma once

#include <cstdint>

// Update to contain different patterns
// Can define more complex patterns as well
enum class HapticEffect : uint8_t {
    SinglePulse,
    DoublePulse,
    PopBuzz  // strongest: bubble pop after 3 fillers
};

class HapticFeedback {

public:
    bool begin();

    bool playEffect(HapticEffect effect);
    void update();
    void stop();

    bool isPlaying() const;
    bool isReady() const;

private:
    bool initialized_ = false;
    bool playing_ = false;

    uint32_t startTime_ = 0;

    HapticEffect currentEffect_ = HapticEffect::SinglePulse;
};