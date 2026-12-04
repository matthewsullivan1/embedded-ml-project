#pragma once

#include <cstddef>
#include <cmath>
#include <cstdint>

namespace AudioConfig {
    inline constexpr size_t SAMPLE_RATE = 16000;
    inline constexpr size_t CAPTURE_SIZE = 1600;
    inline constexpr size_t FRAME_SIZE = 480;
    inline constexpr size_t HOP_SIZE = 320;
    inline constexpr size_t FFT_SIZE = 512;

    // Assertions for FFT Cooley-Tukey compatibility
    static_assert(FFT_SIZE >= FRAME_SIZE, "FFT_SIZE must be larger than frame");
    static_assert(FFT_SIZE >= 2 && (FFT_SIZE & (FFT_SIZE - 1)) == 0, "FFT_SIZE must be a power of two");
    static_assert(FFT_SIZE <= 65536, "FFT indices must fit within uint16_t");
    static_assert(HOP_SIZE > 0, "HOP_SIZE must be nonzero");
    static_assert(HOP_SIZE <= FRAME_SIZE,"HOP_SIZE must not exceed FRAME_SIZE");

    inline constexpr size_t SPECTRUM_SIZE = FFT_SIZE / 2 + 1;

    inline constexpr size_t MEL_FILTER_COUNT = 40;
    inline constexpr size_t MFCC_COUNT = 13;

    inline constexpr float MEL_MIN_FREQ = 0.0f;
    inline constexpr float MEL_MAX_FREQ = SAMPLE_RATE / 2.0f;

    constexpr size_t MEL_POINT_COUNT = MEL_FILTER_COUNT + 2;

    inline constexpr size_t OBSERVATION_MS = 1000;
    inline constexpr size_t FEATURE_FRAME_COUNT = (SAMPLE_RATE * OBSERVATION_MS) / (1000 * HOP_SIZE);
    inline constexpr size_t FEATURE_SIZE = FEATURE_FRAME_COUNT * MFCC_COUNT;

    // pre emphasis alpha value
    inline constexpr float ALPHA = .97f;

    // doesn't change performance much but we only need single precision for pi
    inline constexpr float PI_F = static_cast<float>(M_PI);

    constexpr int ClockPin = 42;
    constexpr int DataPin = 41;




    // Calculate number of bits needed for FFT indices at compile time
    constexpr size_t bitWidth(size_t value) {
        size_t bits = 0;

        while (value != 0) {
            value >>= 1;
            bits++;
        }

        return bits;
    }

    inline constexpr uint8_t FFT_REVERSE_SHIFT = 16 - bitWidth(FFT_SIZE - 1);
}