#pragma once

#include <cstddef>
#include <cstdint>

namespace AudioConfig {
    inline constexpr size_t SAMPLE_RATE = 16000;
    inline constexpr size_t CAPTURE_SIZE = 1600;
    inline constexpr size_t FRAME_SIZE = 480;
    inline constexpr size_t HOP_SIZE = 320;

    // pre emphasis alpha value
    constexpr float alpha = .97f;

    constexpr int ClockPin = 42;
    constexpr int DataPin = 41;
}