#pragma once

#include <cstddef>
#include <cstdint>

#include "ModelRunner.h"

// On-device few-shot voice & accent adaptation using 64-dim class prototypes
// saved in ESP32-S3 NVS Flash so calibration persists across reboots.
class PersonalAdapter {
public:
    static constexpr size_t kNumClasses = ModelRunner::kNumClasses;
    static constexpr size_t kEmbDim = ModelRunner::kEmbeddingDim;

    // Give personal prototypes strong weight (50%) so your own "uh"/"um"/accent stands out
    static constexpr float kBlendAlpha = 0.50f;
    static constexpr float kCosineTemp = 8.0f;

    // Voice-gated calibration: skip 4 warmup steps (~1s), then collect 8 clean samples per class
    static constexpr size_t kWarmupStepsPerClass = 4;
    static constexpr size_t kTargetSamplesPerClass = 8;
    static constexpr size_t kMaxStepsPerClass = 60;  // ~14s timeout safety per class

    bool begin();

    bool isCalibrated() const { return calibrated_; }
    bool isCalibrating() const { return calibrating_; }
    size_t calibrationClassIndex() const { return calClassIdx_; }

    void startCalibration();
    void resetCalibration();

    // Feed one live embedding + base probabilities while calibrating.
    // Skips silent frames during speech/uh/um capture so prototypes stay pure voice.
    bool feedCalibrationStep(
        const float embedding[kEmbDim],
        const float baseProbs[kNumClasses]
    );

    // Blend general DS-CNN probabilities with personal voice prototype similarities
    void adapt(
        const float baseProbs[kNumClasses],
        const float embedding[kEmbDim],
        float outProbs[kNumClasses]
    ) const;

private:
    float prototypes_[kNumClasses][kEmbDim] = {};
    bool calibrated_ = false;

    bool calibrating_ = false;
    size_t calClassIdx_ = 0;
    size_t calElapsedSteps_ = 0;
    float accum_[kNumClasses][kEmbDim] = {};
    size_t accumCounts_[kNumClasses] = {};

    static void l2Normalize(const float in[kEmbDim], float out[kEmbDim]);
    void saveToFlash();
    bool loadFromFlash();
    void announceProgress() const;
};
