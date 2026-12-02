#pragma once

#include <cstddef>
#include <cmath>

namespace AudioConfig {
    inline constexpr size_t SAMPLE_RATE = 16000;
    inline constexpr size_t CAPTURE_SIZE = 1600;
    inline constexpr size_t FRAME_SIZE = 480;
    inline constexpr size_t HOP_SIZE = 320;

    // pre emphasis alpha value
    inline constexpr float ALPHA = .97f;

    // doesn't change performance much but we only need single precision for pi
    inline constexpr float PI_F = static_cast<float>(M_PI);

    constexpr int ClockPin = 42;
    constexpr int DataPin = 41;
}