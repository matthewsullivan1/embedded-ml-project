#pragma once

#include <cstddef>
#include <cstdint>

namespace AudioConfig {
    constexpr uint32_t SampleRate = 16000; // samples per second
    constexpr size_t BlockSamples = 320; // samples per read -- 320/16000 = 20ms windows

    constexpr int ClockPin = 42;
    constexpr int DataPin = 41;
}