#pragma once

#include <cstddef>
#include <cstdint>

#include "ModelRunner.h"

struct AdapterStatus {
    bool calibrated;
    bool calibrating;
    size_t step;
    size_t totalSteps;
    size_t captured;
    size_t needed;
    const char* className;
    const char* prompt;
    uint32_t lastTrainMs;
    float lastLossBefore;
    float lastLossAfter;
    size_t lastEpochs;
};

// On-device few-shot voice & accent adaptation using real residual cross-entropy
// SGD backpropagation on 260 trainable float32 weights (W[4][64] + b[4]),
// persisted in ESP32-S3 NVS Flash across reboots.
class PersonalAdapter {
public:
    static constexpr size_t kNumClasses = ModelRunner::kNumClasses;
    static constexpr size_t kEmbDim = ModelRunner::kEmbeddingDim;

    // Voice-gated calibration: skip 4 warmup steps (~1s), collect 8 clean samples per class
    static constexpr size_t kWarmupStepsPerClass = 4;
    static constexpr size_t kTargetSamplesPerClass = 8;
    static constexpr size_t kMaxStepsPerClass = 60;  // ~14s safety timeout per class
    static constexpr size_t kMaxTotalSamples = kNumClasses * kTargetSamplesPerClass;

    // On-device residual SGD backpropagation hyperparameters (benchmarked across 19 unseen shows)
    static constexpr size_t kSgdEpochs = 80;
    static constexpr float kSgdLearningRate = 0.35f;
    static constexpr float kSgdL2Decay = 0.15f;

    bool begin(const char* profileId = "user1");
    bool switchProfile(const char* profileId);
    const char* profileId() const { return profileId_; }

    bool isCalibrated() const { return calibrated_; }
    bool isCalibrating() const { return calibrating_; }
    size_t calibrationClassIndex() const { return calClassIdx_; }
    AdapterStatus status() const;

    void startCalibration();
    void resetCalibration();

    // Feed one live embedding + base probabilities while calibrating.
    // Skips silent frames during speech/uh/um capture so training data stays pure voice.
    bool feedCalibrationStep(
        const float embedding[kEmbDim],
        const float baseProbs[kNumClasses]
    );

    // Apply trained on-device residual weights: softmax(log(baseProbs) + W * normEmb + b)
    void adapt(
        const float baseProbs[kNumClasses],
        const float embedding[kEmbDim],
        float outProbs[kNumClasses]
    ) const;

private:
    struct AdapterWeights {
        float W[kNumClasses][kEmbDim];
        float b[kNumClasses];
    };

    struct CalibrationSample {
        float normEmb[kEmbDim];
        float baseLogits[kNumClasses];
        uint8_t label;
    };

    AdapterWeights weights_ = {};
    bool calibrated_ = false;

    bool calibrating_ = false;
    size_t calClassIdx_ = 0;
    size_t calElapsedSteps_ = 0;
    size_t calClassCounts_[kNumClasses] = {};

    // Allocated only during the ~15-second calibration capture, freed immediately after SGD
    CalibrationSample* calBuffer_ = nullptr;
    size_t calSampleCount_ = 0;

    uint32_t lastTrainMs_ = 0;
    float lastLossBefore_ = 0.0f;
    float lastLossAfter_ = 0.0f;
    char profileId_[16] = "user1";
    char nvsKey_[16] = "sgd_user1";

    void buildNvsKey(const char* profileId);

    static void l2Normalize(const float in[kEmbDim], float out[kEmbDim]);
    static void computeSoftmax(const float logits[kNumClasses], float probs[kNumClasses]);
    void trainOnDeviceSGD();
    void freeCalibrationBuffer();
    void saveToFlash();
    bool loadFromFlash();
    void announceProgress() const;
};
