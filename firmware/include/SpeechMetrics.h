
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>

class SpeechMetrics {
public:
    static constexpr uint32_t BOOT_CALIBRATION_MS = 1000;

    void begin(uint32_t nowMs = 0) {
        calibrationStartMs_ = nowMs;
        calibrationSum_ = 0.0f;
        calibrationSamples_ = 0;
        calibrationComplete_ = false;
        noiseFloor_ = 0.0f;
        currentLevel_ = 0.0f;
    }

    void update(
        const int16_t* samples,
        size_t count,
        uint32_t nowMs
    ) {
        if (!samples || count == 0) return;

        float level = 0.0f;

        for (size_t i = 0; i < count; ++i) {
            level += std::fabs(
                static_cast<float>(samples[i])
            );
        }

        currentLevel_ = level / static_cast<float>(count);

        if (!calibrationComplete_) {

            if (calibrationSamples_ == 0) {
                calibrationStartMs_ = nowMs;
            }

            calibrationSum_ += currentLevel_;
            calibrationSamples_++;

            if (nowMs - calibrationStartMs_ >=
                BOOT_CALIBRATION_MS) {

                noiseFloor_ =
                    calibrationSum_ /
                    static_cast<float>(calibrationSamples_);

                calibrationComplete_ = true;
            }
        }
    }

    bool calibrating() const {
        return !calibrationComplete_;
    }

    float noiseFloor() const {
        return noiseFloor_;
    }

    float currentLevel() const {
        return currentLevel_;
    }

private:
    uint32_t calibrationStartMs_ = 0;
    float calibrationSum_ = 0.0f;
    float noiseFloor_ = 0.0f;
    float currentLevel_ = 0.0f;
    size_t calibrationSamples_ = 0;
    bool calibrationComplete_ = false;
};
