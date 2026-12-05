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

    // Blending & cosine-similarity softmax constants validated in ml/training/eval_adaptation.py
    static constexpr float kBlendAlpha = 0.35f;
    static constexpr float kCosineTemp = 8.0f;

    // Calibration timing (at ~240 ms per inference step):
    // 4 warmup steps (~1s) to let user react + 12 captured steps (~3s) per class
    static constexpr size_t kWarmupStepsPerClass = 4;
    static constexpr size_t kCaptureStepsPerClass = 12;

    bool begin();

    bool isCalibrated() const { return calibrated_; }
    bool isCalibrating() const { return calibrating_; }
    size_t calibrationClassIndex() const { return calClassIdx_; }

    void startCalibration();
    void resetCalibration();

    // Feed one live embedding while calibrating; returns true when all 4 classes finish
    bool feedCalibrationStep(const float embedding[kEmbDim]);

    // Blend general DS-CNN probabilities with personal voice prototype similarities
    void adapt(
        const float baseProbs[kNumClasses],
        const float embedding[kEmbDim],
        float outProbs[kNumClasses]
    ) const;

private:
    float prototypes_[kNumClasses][kEmbDim] = {};
    bool calibrated_ = false;

    // Active calibration state
    bool calibrating_ = false;
    size_t calClassIdx_ = 0;
    size_t calStepInClass_ = 0;
    float accum_[kNumClasses][kEmbDim] = {};
    size_t accumCounts_[kNumClasses] = {};

    static void l2Normalize(const float in[kEmbDim], float out[kEmbDim]);
    void saveToFlash();
    bool loadFromFlash();
    void announceCurrentClass() const;
};
