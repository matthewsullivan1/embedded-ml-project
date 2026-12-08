#pragma once

#include <Preferences.h>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

struct SpeakingBaseline {
    float syllablesPerSecond = 0.0f;
    float loudness = 0.0f;
    uint32_t samples = 0;
};

class CoachingEngine {
public:
    static constexpr uint32_t CALIBRATION_MS = 60000;
    static constexpr uint32_t ROLLING_WINDOW_MS = 30000;
    static constexpr uint32_t COOLDOWN_MS = 12000;
    static constexpr size_t ROLLING_BUCKETS = 30;
    static constexpr size_t MAX_PROFILE_ID_LENGTH = 15;

    bool begin(const char* profileId) {
        if (!validProfileId(profileId)) return false;
        if (opened_) preferences_.end();
        opened_ = false;
        if (!preferences_.begin(profileId, false)) return false;
        opened_ = true;
        std::strncpy(profileId_, profileId, MAX_PROFILE_ID_LENGTH);
        profileId_[MAX_PROFILE_ID_LENGTH] = '\0';
        baseline_.syllablesPerSecond = preferences_.getFloat("ml_pace", 0.0f);
        baseline_.loudness = preferences_.getFloat("loud", 0.0f);
        baseline_.samples = preferences_.getULong("samples", 0);
        hasBaseline_ = preferences_.isKey("ml_pace") && baseline_.samples > 0;
        calibrating_ = false;
        lastCoachingMs_ = 0;
        resetWindow(0);
        return true;
    }

    void end() { preferences_.end(); opened_ = false; calibrating_ = false; }

    bool startCalibration(uint32_t nowMs) {
        if (!opened_ || calibrating_) return false;
        calibrating_ = true;
        calibrationStartMs_ = nowMs;
        calibrationPaceSum_ = 0.0f;
        calibrationLoudnessSum_ = 0.0f;
        calibrationSamples_ = 0;
        return true;
    }

    bool update(uint32_t nowMs, float syllablesPerSecond, float loudness) {
        if (!opened_ || !std::isfinite(syllablesPerSecond) || syllablesPerSecond < 0.0f ||
            !std::isfinite(loudness) || loudness < 0.0f) return false;
        if (!calibrating_ && !preferences_.isKey("ml_pace")) return false;
        addToRollingWindow(nowMs, syllablesPerSecond, loudness);

        if (!calibrating_) return false;
        calibrationPaceSum_ += syllablesPerSecond;
        calibrationLoudnessSum_ += loudness;
        ++calibrationSamples_;
        if (nowMs - calibrationStartMs_ < CALIBRATION_MS || calibrationSamples_ == 0) return false;

        const float pace = calibrationPaceSum_ / calibrationSamples_;
        const float volume = calibrationLoudnessSum_ / calibrationSamples_;
        const bool saved =
            preferences_.putFloat("ml_pace", pace) == sizeof(float) &&
            preferences_.putFloat("loud", volume) == sizeof(float) &&
            preferences_.putULong("samples", calibrationSamples_) == sizeof(uint32_t);
        if (!saved) return false;
        baseline_.syllablesPerSecond = pace;
        baseline_.loudness = volume;
        baseline_.samples = calibrationSamples_;
        hasBaseline_ = true;
        calibrating_ = false;
        return true;
    }

    bool canCoach(uint32_t nowMs) const { return opened_ && nowMs - lastCoachingMs_ >= COOLDOWN_MS; }
    void markCoached(uint32_t nowMs) { if (opened_) lastCoachingMs_ = nowMs; }
    bool calibrating() const { return calibrating_; }
    bool hasBaseline() const { return hasBaseline_; }
    const char* profileId() const { return profileId_; }
    const SpeakingBaseline& baseline() const { return baseline_; }
    float rollingPaceSum() const { return rollingPaceSum_; }
    float rollingLoudnessSum() const { return rollingLoudnessSum_; }
    float rollingPaceAvg() const {
        return (rollingSamples_ > 0) ? (rollingPaceSum_ / static_cast<float>(rollingSamples_)) : 0.0f;
    }
    float rollingLoudnessAvg() const {
        return (rollingSamples_ > 0) ? (rollingLoudnessSum_ / static_cast<float>(rollingSamples_)) : 0.0f;
    }
    uint8_t calibrationProgressPct(uint32_t nowMs) const {
        if (!calibrating_) return hasBaseline_ ? 100 : 0;
        const uint32_t elapsed = nowMs - calibrationStartMs_;
        if (elapsed >= CALIBRATION_MS) return 100;
        return static_cast<uint8_t>((elapsed * 100UL) / CALIBRATION_MS);
    }
    // Compare speaker's recent pace against their own saved baseline (with 12s cooldown)
    const char* evaluatePaceTip(uint32_t nowMs) {
        if (!hasBaseline_ || rollingSamples_ < 8 || baseline_.syllablesPerSecond <= 0.5f) {
            return "OK";
        }
        const float avgPace = rollingPaceAvg();
        const float ratio = avgPace / baseline_.syllablesPerSecond;
        if (ratio >= 1.30f && canCoach(nowMs)) {
            markCoached(nowMs);
            return "TOO FAST";
        }
        if (ratio <= 0.68f && avgPace > 0.4f && canCoach(nowMs)) {
            markCoached(nowMs);
            return "TOO SLOW";
        }
        return "OK";
    }

private:
    static bool validProfileId(const char* profileId) {
        if (!profileId || !profileId[0]) return false;
        size_t length = 0;
        for (; profileId[length] != '\0' && length <= MAX_PROFILE_ID_LENGTH; ++length) {
            const char c = profileId[length];
            if (!((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                  (c >= '0' && c <= '9') || c == '_' || c == '-')) return false;
        }
        return length <= MAX_PROFILE_ID_LENGTH;
    }

    void resetWindow(uint32_t nowMs) {
        rollingPaceSum_ = 0.0f;
        rollingLoudnessSum_ = 0.0f;
        rollingSamples_ = 0;
        for (size_t i = 0; i < ROLLING_BUCKETS; ++i) {
            paceBuckets_[i] = 0.0f;
            loudnessBuckets_[i] = 0.0f;
            countBuckets_[i] = 0;
            bucketStartMs_[i] = nowMs;
        }
    }

    void addToRollingWindow(uint32_t nowMs, float pace, float loudness) {
        // One-second buckets approximate the 30-second window.
        const uint32_t secondStartMs = nowMs - nowMs % 1000;
        const size_t index = (nowMs / 1000) % ROLLING_BUCKETS;
        for (size_t i = 0; i < ROLLING_BUCKETS; ++i) {
            if ((countBuckets_[i] > 0 || paceBuckets_[i] != 0.0f || loudnessBuckets_[i] != 0.0f) &&
                (nowMs - bucketStartMs_[i] >= ROLLING_WINDOW_MS ||
                 (i == index && bucketStartMs_[i] != secondStartMs))) {
                rollingPaceSum_ -= paceBuckets_[i];
                rollingLoudnessSum_ -= loudnessBuckets_[i];
                rollingSamples_ -= countBuckets_[i];
                paceBuckets_[i] = 0.0f;
                loudnessBuckets_[i] = 0.0f;
                countBuckets_[i] = 0;
            }
        }
        bucketStartMs_[index] = secondStartMs;
        paceBuckets_[index] += pace;
        loudnessBuckets_[index] += loudness;
        countBuckets_[index] += 1;
        rollingPaceSum_ += pace;
        rollingLoudnessSum_ += loudness;
        rollingSamples_ += 1;
    }

    Preferences preferences_;
    bool opened_ = false;
    bool hasBaseline_ = false;
    char profileId_[MAX_PROFILE_ID_LENGTH + 1] = "user1";
    SpeakingBaseline baseline_;
    bool calibrating_ = false;
    uint32_t calibrationStartMs_ = 0;
    float calibrationPaceSum_ = 0.0f;
    float calibrationLoudnessSum_ = 0.0f;
    uint32_t calibrationSamples_ = 0;
    uint32_t lastCoachingMs_ = 0;
    float rollingPaceSum_ = 0.0f;
    float rollingLoudnessSum_ = 0.0f;
    uint32_t rollingSamples_ = 0;
    float paceBuckets_[ROLLING_BUCKETS] = {};
    float loudnessBuckets_[ROLLING_BUCKETS] = {};
    uint32_t countBuckets_[ROLLING_BUCKETS] = {};
    uint32_t bucketStartMs_[ROLLING_BUCKETS] = {};
};
