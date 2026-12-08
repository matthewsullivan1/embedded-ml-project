#include "PersonalPredictor.h"

#include <Arduino.h>
#include <Preferences.h>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace {
constexpr const char* kPredNvsNamespace = "voice_pred";

float clampWeight(float v, float maxAbs) {
    if (v > maxAbs) return maxAbs;
    if (v < -maxAbs) return -maxAbs;
    return v;
}
}  // namespace

void PersonalPredictor::clearInMemory() {
    memset(w_, 0, sizeof(w_));
    bias_ = 0.0f;
    loaded_ = false;
    dirty_ = false;
    updateCount_ = 0;
    positiveUpdates_ = 0;
    negativeUpdates_ = 0;
    lastLoss_ = 0.0f;
    lastError_ = 0.0f;
}

void PersonalPredictor::buildNvsKey(const char* profileId) {
    const char* safe = (profileId && profileId[0]) ? profileId : "user1";
    strncpy(profileId_, safe, sizeof(profileId_) - 1);
    profileId_[sizeof(profileId_) - 1] = '\0';
    snprintf(nvsKey_, sizeof(nvsKey_), "prd_%.10s", profileId_);
}

bool PersonalPredictor::l2Normalize(
    const float in[kEmbeddingDim],
    float out[kEmbeddingDim]
) {
    if (in == nullptr || out == nullptr) {
        return false;
    }
    float sumSq = 0.0f;
    for (size_t i = 0; i < kEmbeddingDim; i++) {
        if (!std::isfinite(in[i])) {
            return false;
        }
        sumSq += in[i] * in[i];
    }
    if (!std::isfinite(sumSq) || sumSq <= 1e-12f) {
        return false;
    }
    const float invNorm = 1.0f / sqrtf(sumSq);
    for (size_t i = 0; i < kEmbeddingDim; i++) {
        out[i] = in[i] * invNorm;
    }
    return true;
}

float PersonalPredictor::stableSigmoid(float z) {
    if (!std::isfinite(z)) {
        return 0.5f;
    }
    if (z >= 0.0f) {
        const float ez = expf(-z);
        return 1.0f / (1.0f + ez);
    }
    const float ez = expf(z);
    return ez / (1.0f + ez);
}

float PersonalPredictor::clampProb(float p) {
    if (p < kEpsilon) return kEpsilon;
    if (p > 1.0f - kEpsilon) return 1.0f - kEpsilon;
    return p;
}

bool PersonalPredictor::weightsValid(const float w[kEmbeddingDim], float bias) {
    if (!std::isfinite(bias) || fabsf(bias) > kMaxWeightAbs) {
        return false;
    }
    for (size_t i = 0; i < kEmbeddingDim; i++) {
        if (!std::isfinite(w[i]) || fabsf(w[i]) > kMaxWeightAbs) {
            return false;
        }
    }
    return true;
}

float PersonalPredictor::predict(
    const float embedding[kEmbeddingDim],
    float baseRisk
) const {
    if (!std::isfinite(baseRisk)) {
        return 0.0f;
    }
    const float p0 = clampProb(baseRisk);
    const float baseLogit = logf(p0 / (1.0f - p0));

    float dot = 0.0f;
    if (!biasOnly_) {
        float normEmb[kEmbeddingDim];
        if (!l2Normalize(embedding, normEmb)) {
            return p0;
        }
        for (size_t i = 0; i < kEmbeddingDim; i++) {
            dot += w_[i] * normEmb[i];
        }
    } else if (embedding != nullptr) {
        // Still validate embedding finiteness even in bias-only mode
        for (size_t i = 0; i < kEmbeddingDim; i++) {
            if (!std::isfinite(embedding[i])) {
                return p0;
            }
        }
    }

    return stableSigmoid(baseLogit + dot + bias_);
}

bool PersonalPredictor::learn(
    const float embedding[kEmbeddingDim],
    float baseRisk,
    bool fillerOccurred,
    float learningRate,
    float l2Decay
) {
    if (!std::isfinite(baseRisk) || baseRisk < -1e-4f || baseRisk > 1.0001f ||
        !std::isfinite(learningRate) || learningRate <= 0.0f || learningRate > 1.0f ||
        !std::isfinite(l2Decay) || l2Decay < 0.0f || l2Decay > 10.0f) {
        return false;
    }

    float normEmb[kEmbeddingDim];
    if (!l2Normalize(embedding, normEmb)) {
        return false;
    }

    const float p0 = clampProb(baseRisk);
    const float baseLogit = logf(p0 / (1.0f - p0));
    float dot = 0.0f;
    if (!biasOnly_) {
        for (size_t i = 0; i < kEmbeddingDim; i++) {
            dot += w_[i] * normEmb[i];
        }
    }
    const float p = stableSigmoid(baseLogit + dot + bias_);
    const float y = fillerOccurred ? 1.0f : 0.0f;
    const float error = p - y;
    const float bceLoss = -(y * logf(fmaxf(p, 1e-7f)) + (1.0f - y) * logf(fmaxf(1.0f - p, 1e-7f)));
    if (!std::isfinite(error) || !std::isfinite(bceLoss)) {
        return false;
    }

    // Update into candidate state first so invalid values never corrupt weights
    float candW[kEmbeddingDim];
    memcpy(candW, w_, sizeof(candW));
    if (!biasOnly_) {
        for (size_t i = 0; i < kEmbeddingDim; i++) {
            const float grad = error * normEmb[i] + l2Decay * candW[i];
            if (!std::isfinite(grad)) {
                return false;
            }
            candW[i] = clampWeight(candW[i] - learningRate * grad, kMaxWeightAbs);
        }
    }
    const float candBias = clampWeight(bias_ - learningRate * error, kMaxWeightAbs);

    if (!weightsValid(candW, candBias)) {
        return false;
    }

    memcpy(w_, candW, sizeof(w_));
    bias_ = candBias;
    dirty_ = true;
    updateCount_++;
    if (fillerOccurred) {
        positiveUpdates_++;
    } else {
        negativeUpdates_++;
    }
    lastLoss_ = bceLoss;
    lastError_ = error;
    return true;
}

void PersonalPredictor::reset() {
    clearInMemory();
    Preferences prefs;
    if (prefs.begin(kPredNvsNamespace, false)) {
        prefs.remove(nvsKey_);
        prefs.end();
    }
    Serial.printf("PersonalPredictor [%s]: reset residual prediction weights.\n", profileId_);
}

bool PersonalPredictor::loadProfile(const char* profileId, uint32_t modelFingerprint) {
    clearInMemory();
    modelFingerprint_ = modelFingerprint;
    buildNvsKey(profileId);

    Preferences prefs;
    if (!prefs.begin(kPredNvsNamespace, true)) {
        return false;
    }
    const size_t expectedBytes = sizeof(PersistedPredictorBlob);
    const size_t stored = prefs.getBytesLength(nvsKey_);
    PersistedPredictorBlob blob{};
    bool ok = false;
    if (stored == expectedBytes) {
        ok = (prefs.getBytes(nvsKey_, &blob, expectedBytes) == expectedBytes);
    }
    prefs.end();

    if (!ok) {
        return false;
    }
    if (blob.magic != kBlobMagic ||
        blob.schemaVersion != kBlobSchemaVersion ||
        blob.embDim != kEmbeddingDim ||
        blob.modelFingerprint != modelFingerprint_ ||
        !weightsValid(blob.w, blob.bias)) {
        Serial.printf(
            "PersonalPredictor [%s]: ignoring incompatible saved weights (stored fp=0x%08lx, active fp=0x%08lx).\n",
            profileId_,
            static_cast<unsigned long>(blob.modelFingerprint),
            static_cast<unsigned long>(modelFingerprint_)
        );
        return false;
    }

    memcpy(w_, blob.w, sizeof(w_));
    bias_ = blob.bias;
    biasOnly_ = (blob.flags & 0x1u) != 0;
    updateCount_ = blob.updateCount;
    positiveUpdates_ = blob.positiveUpdates;
    negativeUpdates_ = blob.negativeUpdates;
    loaded_ = true;
    dirty_ = false;
    Serial.printf(
        "PersonalPredictor [%s]: loaded saved weights (updates=%lu, pos=%lu, neg=%lu, bias=%.3f).\n",
        profileId_,
        static_cast<unsigned long>(updateCount_),
        static_cast<unsigned long>(positiveUpdates_),
        static_cast<unsigned long>(negativeUpdates_),
        bias_
    );
    return true;
}

bool PersonalPredictor::saveProfile() {
    if (!weightsValid(w_, bias_)) {
        return false;
    }
    PersistedPredictorBlob blob{};
    blob.magic = kBlobMagic;
    blob.schemaVersion = kBlobSchemaVersion;
    blob.embDim = static_cast<uint16_t>(kEmbeddingDim);
    blob.flags = biasOnly_ ? 0x1u : 0x0u;
    blob.modelFingerprint = modelFingerprint_;
    blob.updateCount = updateCount_;
    blob.positiveUpdates = positiveUpdates_;
    blob.negativeUpdates = negativeUpdates_;
    memcpy(blob.w, w_, sizeof(blob.w));
    blob.bias = bias_;

    Preferences prefs;
    if (!prefs.begin(kPredNvsNamespace, false)) {
        return false;
    }
    const size_t written = prefs.putBytes(nvsKey_, &blob, sizeof(blob));
    prefs.end();

    if (written != sizeof(blob)) {
        return false;
    }
    loaded_ = true;
    dirty_ = false;
    return true;
}

bool PersonalPredictor::saveIfDirty() {
    if (!dirty_) {
        return true;
    }
    return saveProfile();
}

PredictorStatus PersonalPredictor::status() const {
    PredictorStatus st{};
    st.loaded = loaded_;
    st.dirty = dirty_;
    st.biasOnly = biasOnly_;
    st.updateCount = updateCount_;
    st.positiveUpdates = positiveUpdates_;
    st.negativeUpdates = negativeUpdates_;
    st.bias = bias_;
    float sumSq = 0.0f;
    for (size_t i = 0; i < kEmbeddingDim; i++) {
        sumSq += w_[i] * w_[i];
    }
    st.weightsL2Norm = sqrtf(sumSq);
    st.lastLoss = lastLoss_;
    st.lastError = lastError_;
    return st;
}
