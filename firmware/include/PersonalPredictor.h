#pragma once

#include <cstddef>
#include <cstdint>

#include "ModelRunner.h"

struct PredictorStatus {
    bool loaded;
    bool dirty;
    bool biasOnly;
    uint32_t updateCount;
    uint32_t positiveUpdates;
    uint32_t negativeUpdates;
    float bias;
    float weightsL2Norm;
    float lastLoss;
    float lastError;
};

// Lightweight 65-parameter residual binary logistic predictor (w[64] + bias)
// layered on top of the frozen CNN's pre-filler head score and 64-dim embedding:
//   p0 = clamp(baseRisk, eps, 1 - eps)
//   z = log(p0 / (1 - p0)) + dot(w, normEmb) + bias
//   p_personal = sigmoid(z)
class PersonalPredictor {
public:
    static constexpr size_t kEmbeddingDim = ModelRunner::kEmbeddingDim;
    static constexpr float kEpsilon = 1e-6f;
    static constexpr float kDefaultLearningRate = 0.01f;
    static constexpr float kDefaultL2Decay = 0.005f;
    static constexpr float kMaxWeightAbs = 5.0f;

    PersonalPredictor() { clearInMemory(); }

    float predict(const float embedding[kEmbeddingDim], float baseRisk) const;

    bool learn(
        const float embedding[kEmbeddingDim],
        float baseRisk,
        bool fillerOccurred,
        float learningRate = kDefaultLearningRate,
        float l2Decay = kDefaultL2Decay
    );

    void reset();
    bool loadProfile(const char* profileId, uint32_t modelFingerprint);
    bool saveProfile();
    bool saveIfDirty();

    void setBiasOnly(bool biasOnly) { biasOnly_ = biasOnly; }
    bool isBiasOnly() const { return biasOnly_; }
    bool isDirty() const { return dirty_; }
    const char* profileId() const { return profileId_; }
    uint32_t modelFingerprint() const { return modelFingerprint_; }
    uint32_t updateCount() const { return updateCount_; }
    PredictorStatus status() const;

private:
    static constexpr uint32_t kBlobMagic = 0x50505244u;  // "PPRD"
    static constexpr uint16_t kBlobSchemaVersion = 1u;

    struct PersistedPredictorBlob {
        uint32_t magic;
        uint16_t schemaVersion;
        uint16_t embDim;
        uint32_t flags;
        uint32_t modelFingerprint;
        uint32_t updateCount;
        uint32_t positiveUpdates;
        uint32_t negativeUpdates;
        float w[kEmbeddingDim];
        float bias;
    };

    float w_[kEmbeddingDim] = {};
    float bias_ = 0.0f;
    bool loaded_ = false;
    bool dirty_ = false;
    bool biasOnly_ = false;
    uint32_t modelFingerprint_ = 0;
    uint32_t updateCount_ = 0;
    uint32_t positiveUpdates_ = 0;
    uint32_t negativeUpdates_ = 0;
    float lastLoss_ = 0.0f;
    float lastError_ = 0.0f;
    char profileId_[16] = "user1";
    char nvsKey_[16] = "prd_user1";

    void clearInMemory();
    void buildNvsKey(const char* profileId);
    static bool l2Normalize(const float in[kEmbeddingDim], float out[kEmbeddingDim]);
    static float stableSigmoid(float z);
    static float clampProb(float p);
    static bool weightsValid(const float w[kEmbeddingDim], float bias);
};
