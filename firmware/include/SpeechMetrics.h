#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>

class SpeechMetrics {
public:
    static constexpr uint32_t BOOT_CALIBRATION_MS = 1000;
    static constexpr uint32_t MIN_HESITATION_MS = 600;
    static constexpr uint32_t MAX_HESITATION_MS = 2500;
    static constexpr uint32_t PEAK_WINDOW_MS = 1000;
    static constexpr uint32_t PEAK_LOCKOUT_MS = 120;

    void begin(uint32_t nowMs = 0) {
        calibrationStartMs_ = nowMs;
        calibrationSum_ = 0.0f;
        calibrationSamples_ = 0;
        calibrationComplete_ = false;
        noiseFloor_ = 0.0f;
        talking_ = false;
        silenceStartMs_ = nowMs;
        lastHesitationMs_ = 0;
        peakCount_ = 0;
        lastWindowPeaks_ = 0;
        currentLevel_ = 0.0f;
        peakWindowStartMs_ = nowMs;
        lastPeakMs_ = 0;
    }

    void update(const int16_t* samples, size_t count, uint32_t nowMs) {
        if (!samples || count == 0) return;

        float level = 0.0f;
        for (size_t i = 0; i < count; ++i) {
            level += std::fabs(static_cast<float>(samples[i]));
        }
        level /= static_cast<float>(count);
        currentLevel_ = level;
        if (!calibrationComplete_) {
            if (calibrationSamples_ == 0 && nowMs - calibrationStartMs_ > BOOT_CALIBRATION_MS) {
                calibrationStartMs_ = nowMs;
            }
            calibrationSum_ += level;
            calibrationSamples_++;
            if (nowMs - calibrationStartMs_ >= BOOT_CALIBRATION_MS) {
                noiseFloor_ = calibrationSum_ / static_cast<float>(calibrationSamples_);
                calibrationComplete_ = true;
            }
            return;
        }

        if (nowMs - peakWindowStartMs_ >= PEAK_WINDOW_MS) {
            lastWindowPeaks_ = peakCount_;
            peakCount_ = 0;
            peakWindowStartMs_ = nowMs;
        }

        const float startThreshold = noiseFloor_ * 2.2f + 20.0f;
        const float stopThreshold = startThreshold * 0.72f;
        const bool wasTalking = talking_;
        talking_ = talking_ ? level >= stopThreshold : level >= startThreshold;

        if (talking_ && !wasTalking) {
            if (nowMs - silenceStartMs_ >= MIN_HESITATION_MS &&
                nowMs - silenceStartMs_ <= MAX_HESITATION_MS) {
                lastHesitationMs_ = nowMs - silenceStartMs_;
            }
            if (level >= startThreshold * 1.35f && nowMs - lastPeakMs_ >= PEAK_LOCKOUT_MS) {
                ++peakCount_;
                lastPeakMs_ = nowMs;
            }
        } else if (!talking_ && wasTalking) {
            silenceStartMs_ = nowMs;
        }

        if (talking_ && level >= startThreshold * 1.35f && nowMs - lastPeakMs_ >= PEAK_LOCKOUT_MS) {
            ++peakCount_;
            lastPeakMs_ = nowMs;
        }
    }

    bool calibrating() const { return !calibrationComplete_; }
    bool talking() const { return talking_; }
    float noiseFloor() const { return noiseFloor_; }
    float currentLevel() const { return currentLevel_; }
    uint32_t lastHesitationMs() const { return lastHesitationMs_; }
    uint16_t loudnessPeaks() const { return peakCount_; }
    float syllablesPerSecond() const {
        return static_cast<float>(peakCount_) / (PEAK_WINDOW_MS / 1000.0f);
    }
    // Non-flickering speaking pace combining current and previous completed 1s window
    float smoothedPace() const {
        const uint16_t best = (peakCount_ > lastWindowPeaks_) ? peakCount_ : lastWindowPeaks_;
        return static_cast<float>(best) / (PEAK_WINDOW_MS / 1000.0f);
    }

private:
    uint32_t calibrationStartMs_ = 0;
    uint32_t silenceStartMs_ = 0;
    uint32_t peakWindowStartMs_ = 0;
    uint32_t lastPeakMs_ = 0;
    float calibrationSum_ = 0.0f;
    float noiseFloor_ = 0.0f;
    float currentLevel_ = 0.0f;
    size_t calibrationSamples_ = 0;
    bool calibrationComplete_ = false;
    uint32_t lastHesitationMs_ = 0;
    uint16_t peakCount_ = 0;
    uint16_t lastWindowPeaks_ = 0;
    bool talking_ = false;
};
