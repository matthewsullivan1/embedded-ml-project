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
    bool lastCalibrationFailed;
    const char* lastFailReason;
    uint32_t correctionCount;
    float lastCorrectionLossBefore;
    float lastCorrectionLossAfter;
    float lastParamDeltaNorm;
    size_t replayCount;
    bool dirty;
};

// On-device few-shot voice & accent adaptation using residual cross-entropy
// SGD backpropagation on 260 trainable float32 weights (W[4][64] + b[4]),
// persisted with version/model validation in ESP32-S3 NVS Flash across reboots.
class PersonalAdapter {
public:
    static constexpr size_t kNumClasses = ModelRunner::kNumClasses;
    static constexpr size_t kEmbDim = ModelRunner::kEmbeddingDim;

    // Voice-gated calibration: skip 4 warmup steps (~1s), collect 8 clean samples per class
    static constexpr size_t kWarmupStepsPerClass = 4;
    static constexpr size_t kTargetSamplesPerClass = 8;
    static constexpr size_t kMaxStepsPerClass = 80;  // ~19s timeout per class
    static constexpr size_t kMinStepsBetweenSamples = 2;  // ~480 ms spacing to avoid duplicate overlaps
    static constexpr size_t kMaxTotalSamples = kNumClasses * kTargetSamplesPerClass;

    static constexpr float kSilenceGateThresh = 0.45f;
    static constexpr float kDuplicateCosineThresh = 0.992f;
    static constexpr float kMaxWeightAbs = 2.5f;
    static constexpr float kMaxBiasAbs = 0.65f;

    // On-device residual SGD backpropagation hyperparameters (regularized to prevent bias hijack)
    static constexpr size_t kSgdEpochs = 70;
    static constexpr float kSgdLearningRate = 0.30f;
    static constexpr float kSgdL2Decay = 0.15f;

    // Conservative continual-learning hyperparameters for confirmed user corrections
    static constexpr float kIncrementalLearningRate = 0.01f;
    static constexpr float kIncrementalL2Decay = 0.01f;
    static constexpr size_t kIncrementalSteps = 3;
    static constexpr float kReplaySampleWeight = 0.25f;
    static constexpr float kMaxStepGradNorm = 2.0f;
    static constexpr size_t kReplayPerClass = 4;

    bool begin(const char* profileId = "user1", uint32_t modelFingerprint = 0);
    bool switchProfile(const char* profileId);
    const char* profileId() const { return profileId_; }
    uint32_t modelFingerprint() const { return modelFingerprint_; }

    bool isCalibrated() const { return calibrated_; }
    bool isCalibrating() const { return calibrating_; }
    bool lastCalibrationFailed() const { return calLastFailed_; }
    bool isDirty() const { return dirty_; }
    size_t calibrationClassIndex() const { return calClassIdx_; }
    uint32_t correctionCount() const { return correctionCount_; }
    size_t replayCount() const;
    AdapterStatus status() const;

    void startCalibration();
    void cancelCalibration();
    void resetCalibration();

    // Incremental update from a confirmed user correction without zeroing prior weights.
    // Marks weights dirty; caller flushes to flash via saveIfDirty().
    bool learnFromCorrection(
        const float embedding[kEmbDim],
        const float baseProbs[kNumClasses],
        uint8_t correctLabel,
        float learningRate = kIncrementalLearningRate,
        float l2Decay = kIncrementalL2Decay,
        size_t steps = kIncrementalSteps
    );

    bool saveIfDirty();

    // Feed one live embedding + base probabilities while calibrating.
    // Returns true only when full calibration succeeds across all classes.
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
    static constexpr uint32_t kBlobMagic = 0x50414450u;  // "PADP"
    static constexpr uint16_t kBlobSchemaVersion = 3u;

    struct AdapterWeights {
        float W[kNumClasses][kEmbDim];
        float b[kNumClasses];
    };

    struct PersistedAdapterBlob {
        uint32_t magic;
        uint16_t schemaVersion;
        uint16_t numClasses;
        uint16_t embDim;
        uint16_t flags;
        uint32_t modelFingerprint;
        uint32_t correctionCount;
        AdapterWeights weights;
    };

    struct CalibrationSample {
        float normEmb[kEmbDim];
        float baseLogits[kNumClasses];
        uint8_t label;
    };

    AdapterWeights weights_ = {};
    bool calibrated_ = false;
    bool dirty_ = false;
    uint32_t modelFingerprint_ = 0;
    uint32_t correctionCount_ = 0;
    float lastCorrectionLossBefore_ = 0.0f;
    float lastCorrectionLossAfter_ = 0.0f;
    float lastParamDeltaNorm_ = 0.0f;

    // Bounded per-class replay buffer of verified samples to reduce catastrophic forgetting
    CalibrationSample replayBuf_[kNumClasses][kReplayPerClass] = {};
    size_t replayCount_[kNumClasses] = {};
    size_t replayWriteIdx_[kNumClasses] = {};

    bool calibrating_ = false;
    bool calLastFailed_ = false;
    const char* calFailReason_ = "";
    size_t calClassIdx_ = 0;
    size_t calElapsedSteps_ = 0;
    size_t stepsSinceLastAccept_ = 0;
    bool hasPrevClassSample_ = false;
    float prevClassEmb_[kEmbDim] = {};
    size_t calClassCounts_[kNumClasses] = {};

    // Allocated only during calibration capture, freed immediately after SGD or abort
    CalibrationSample* calBuffer_ = nullptr;
    size_t calSampleCount_ = 0;

    uint32_t lastTrainMs_ = 0;
    float lastLossBefore_ = 0.0f;
    float lastLossAfter_ = 0.0f;
    char profileId_[16] = "user1";
    char nvsKey_[16] = "sgd_user1";

    void buildNvsKey(const char* profileId);

    static bool isValidInput(const float embedding[kEmbDim], const float baseProbs[kNumClasses]);
    static bool weightsValid(const AdapterWeights& w);
    static bool l2Normalize(const float in[kEmbDim], float out[kEmbDim]);
    static float dotProduct(const float a[kEmbDim], const float b[kEmbDim]);
    static void computeSoftmax(const float logits[kNumClasses], float probs[kNumClasses]);

    bool trainCandidateSGD(
        AdapterWeights& outCandidate,
        float& outLossBefore,
        float& outLossAfter,
        uint32_t& outTrainMs
    ) const;
    void addReplaySample(const CalibrationSample& sample);
    void clearReplayBuffer();
    void seedReplayFromCalibration();
    void failCalibration(const char* reason);
    void freeCalibrationBuffer();
    bool saveToFlash();
    bool loadFromFlash();
    void announceProgress() const;
};
