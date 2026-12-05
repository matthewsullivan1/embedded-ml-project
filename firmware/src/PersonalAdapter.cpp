#include "PersonalAdapter.h"

#include <Arduino.h>
#include <Preferences.h>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <new>

namespace {
constexpr const char* kNvsNamespace = "voice_adapt";
constexpr const char* kCalPrompts[PersonalAdapter::kNumClasses] = {
    "Stay QUIET until 8/8 fills...",
    "Talk NORMALLY (no fillers) until 8/8 fills...",
    "Say 'UH' or 'EHH' repeatedly until 8/8 fills (silence is skipped)...",
    "Say 'UM' or 'UMM' repeatedly until 8/8 fills (silence is skipped)..."
};
}  // namespace

void PersonalAdapter::l2Normalize(const float in[kEmbDim], float out[kEmbDim]) {
    float sumSq = 0.0f;
    for (size_t i = 0; i < kEmbDim; i++) {
        sumSq += in[i] * in[i];
    }
    const float invNorm = (sumSq > 1e-12f) ? (1.0f / sqrtf(sumSq)) : 0.0f;
    for (size_t i = 0; i < kEmbDim; i++) {
        out[i] = in[i] * invNorm;
    }
}

void PersonalAdapter::computeSoftmax(
    const float logits[kNumClasses],
    float probs[kNumClasses]
) {
    float maxLogit = logits[0];
    for (size_t c = 1; c < kNumClasses; c++) {
        if (logits[c] > maxLogit) {
            maxLogit = logits[c];
        }
    }
    float expSum = 0.0f;
    for (size_t c = 0; c < kNumClasses; c++) {
        probs[c] = expf(logits[c] - maxLogit);
        expSum += probs[c];
    }
    const float invSum = (expSum > 1e-12f) ? (1.0f / expSum) : 1.0f;
    for (size_t c = 0; c < kNumClasses; c++) {
        probs[c] *= invSum;
    }
}

void PersonalAdapter::freeCalibrationBuffer() {
    if (calBuffer_ != nullptr) {
        delete[] calBuffer_;
        calBuffer_ = nullptr;
    }
    calSampleCount_ = 0;
}

void PersonalAdapter::buildNvsKey(const char* profileId) {
    const char* safe = (profileId && profileId[0]) ? profileId : "user1";
    strncpy(profileId_, safe, sizeof(profileId_) - 1);
    profileId_[sizeof(profileId_) - 1] = '\0';
    // Keep NVS key <= 15 chars (ESP32 Preferences limit)
    snprintf(nvsKey_, sizeof(nvsKey_), "sgd_%.10s", profileId_);
}

bool PersonalAdapter::begin(const char* profileId) {
    return switchProfile(profileId);
}

bool PersonalAdapter::switchProfile(const char* profileId) {
    calibrating_ = false;
    freeCalibrationBuffer();
    memset(&weights_, 0, sizeof(weights_));
    lastTrainMs_ = 0;
    lastLossBefore_ = 0.0f;
    lastLossAfter_ = 0.0f;

    buildNvsKey(profileId);
    calibrated_ = loadFromFlash();
    if (calibrated_) {
        Serial.printf("PersonalAdapter [%s]: loaded saved SGD weights from NVS flash.\n", profileId_);
    } else {
        Serial.printf("PersonalAdapter [%s]: using general model (tap Adapt Voice to train).\n", profileId_);
    }
    return true;
}

bool PersonalAdapter::loadFromFlash() {
    Preferences prefs;
    if (!prefs.begin(kNvsNamespace, true)) {
        return false;
    }
    const size_t expectedBytes = sizeof(weights_);
    const size_t stored = prefs.getBytesLength(nvsKey_);
    bool ok = false;
    if (stored == expectedBytes) {
        ok = (prefs.getBytes(nvsKey_, &weights_, expectedBytes) == expectedBytes);
    }
    prefs.end();
    return ok;
}

void PersonalAdapter::saveToFlash() {
    Preferences prefs;
    if (!prefs.begin(kNvsNamespace, false)) {
        Serial.println("PersonalAdapter: failed to open NVS flash for writing.");
        return;
    }
    prefs.putBytes(nvsKey_, &weights_, sizeof(weights_));
    prefs.end();
}

void PersonalAdapter::resetCalibration() {
    calibrating_ = false;
    calibrated_ = false;
    freeCalibrationBuffer();
    memset(&weights_, 0, sizeof(weights_));
    lastTrainMs_ = 0;
    lastLossBefore_ = 0.0f;
    lastLossAfter_ = 0.0f;

    Preferences prefs;
    if (prefs.begin(kNvsNamespace, false)) {
        prefs.remove(nvsKey_);
        prefs.end();
    }
    Serial.printf("PersonalAdapter [%s]: cleared personal SGD weights.\n", profileId_);
}

void PersonalAdapter::startCalibration() {
    freeCalibrationBuffer();
    calBuffer_ = new (std::nothrow) CalibrationSample[kMaxTotalSamples];
    if (calBuffer_ == nullptr) {
        Serial.println("PersonalAdapter: out of heap for calibration buffer.");
        calibrating_ = false;
        return;
    }

    calibrating_ = true;
    calClassIdx_ = 0;
    calElapsedSteps_ = 0;
    calSampleCount_ = 0;
    memset(calClassCounts_, 0, sizeof(calClassCounts_));

    Serial.println("\n=== ON-DEVICE SGD BACKPROPAGATION CALIBRATION ===");
    announceProgress();
}

AdapterStatus PersonalAdapter::status() const {
    AdapterStatus st{};
    st.calibrated = calibrated_;
    st.calibrating = calibrating_;
    st.step = calibrating_ ? (calClassIdx_ + 1) : 0;
    st.totalSteps = kNumClasses;
    st.captured = (calibrating_ && calClassIdx_ < kNumClasses) ? calClassCounts_[calClassIdx_] : 0;
    st.needed = kTargetSamplesPerClass;
    st.className = (calibrating_ && calClassIdx_ < kNumClasses)
                       ? ModelRunner::kClassNames[calClassIdx_]
                       : "";
    st.prompt = (calibrating_ && calClassIdx_ < kNumClasses)
                    ? kCalPrompts[calClassIdx_]
                    : "";
    st.lastTrainMs = lastTrainMs_;
    st.lastLossBefore = lastLossBefore_;
    st.lastLossAfter = lastLossAfter_;
    st.lastEpochs = kSgdEpochs;
    return st;
}

void PersonalAdapter::announceProgress() const {
    if (!Serial || Serial.availableForWrite() < 120) {
        return;
    }
    Serial.printf(
        "@JSON {\"type\":\"cal\",\"step\":%zu,\"total\":%zu,\"class\":\"%s\","
        "\"captured\":%zu,\"needed\":%zu,\"prompt\":\"%s\"}\n",
        calClassIdx_ + 1,
        kNumClasses,
        ModelRunner::kClassNames[calClassIdx_],
        calClassCounts_[calClassIdx_],
        kTargetSamplesPerClass,
        kCalPrompts[calClassIdx_]
    );
}

void PersonalAdapter::trainOnDeviceSGD() {
    memset(&weights_, 0, sizeof(weights_));
    if (calBuffer_ == nullptr || calSampleCount_ == 0) {
        return;
    }

    const uint32_t startMs = millis();
    const float invN = 1.0f / static_cast<float>(calSampleCount_);

    float gradW[kNumClasses][kEmbDim];
    float gradB[kNumClasses];
    float logits[kNumClasses];
    float probs[kNumClasses];

    float initialLoss = 0.0f;
    float finalLoss = 0.0f;

    for (size_t epoch = 0; epoch < kSgdEpochs; epoch++) {
        memset(gradW, 0, sizeof(gradW));
        memset(gradB, 0, sizeof(gradB));
        float ceLoss = 0.0f;

        for (size_t n = 0; n < calSampleCount_; n++) {
            const CalibrationSample& s = calBuffer_[n];

            // Forward pass: residual logits = log(baseProbs) + W * normEmb + b
            for (size_t c = 0; c < kNumClasses; c++) {
                float dot = weights_.b[c];
                for (size_t j = 0; j < kEmbDim; j++) {
                    dot += weights_.W[c][j] * s.normEmb[j];
                }
                logits[c] = s.baseLogits[c] + dot;
            }
            computeSoftmax(logits, probs);

            const float pTrue = fmaxf(probs[s.label], 1e-7f);
            ceLoss -= logf(pTrue);

            // Backward pass: d(CE)/d(logit_c) = (probs[c] - one_hot[c]) / N
            for (size_t c = 0; c < kNumClasses; c++) {
                const float target = (c == s.label) ? 1.0f : 0.0f;
                const float err = (probs[c] - target) * invN;
                gradB[c] += err;
                for (size_t j = 0; j < kEmbDim; j++) {
                    gradW[c][j] += err * s.normEmb[j];
                }
            }
        }

        float regLoss = 0.0f;
        for (size_t c = 0; c < kNumClasses; c++) {
            const float bVal = weights_.b[c];
            regLoss += bVal * bVal;
            weights_.b[c] = bVal - kSgdLearningRate * (gradB[c] + kSgdL2Decay * bVal);
            for (size_t j = 0; j < kEmbDim; j++) {
                const float w = weights_.W[c][j];
                regLoss += w * w;
                const float g = gradW[c][j] + kSgdL2Decay * w;
                weights_.W[c][j] = w - kSgdLearningRate * g;
            }
        }

        const float totalLoss = ceLoss * invN + 0.5f * kSgdL2Decay * regLoss;
        if (epoch == 0) {
            initialLoss = totalLoss;
        }
        finalLoss = totalLoss;
    }

    lastTrainMs_ = millis() - startMs;
    lastLossBefore_ = initialLoss;
    lastLossAfter_ = finalLoss;
}

bool PersonalAdapter::feedCalibrationStep(
    const float embedding[kEmbDim],
    const float baseProbs[kNumClasses]
) {
    if (!calibrating_ || calBuffer_ == nullptr) {
        return false;
    }

    calElapsedSteps_++;

    // Skip initial warmup steps so the user has ~1s to read the prompt
    if (calElapsedSteps_ > kWarmupStepsPerClass) {
        const bool isSilence = (baseProbs[0] >= 0.45f);
        const bool accept = (calClassIdx_ == 0) ? true : !isSilence;

        if (accept && calSampleCount_ < kMaxTotalSamples) {
            CalibrationSample& s = calBuffer_[calSampleCount_];
            l2Normalize(embedding, s.normEmb);
            for (size_t c = 0; c < kNumClasses; c++) {
                s.baseLogits[c] = logf(fmaxf(baseProbs[c], 1e-6f));
            }
            s.label = static_cast<uint8_t>(calClassIdx_);
            calSampleCount_++;
            calClassCounts_[calClassIdx_]++;
            announceProgress();
        }
    }

    const bool classDone =
        (calClassCounts_[calClassIdx_] >= kTargetSamplesPerClass) ||
        (calElapsedSteps_ >= kMaxStepsPerClass);

    if (classDone) {
        calClassIdx_++;
        calElapsedSteps_ = 0;

        if (calClassIdx_ >= kNumClasses) {
            trainOnDeviceSGD();
            freeCalibrationBuffer();
            calibrating_ = false;
            calibrated_ = true;
            saveToFlash();

            if (Serial && Serial.availableForWrite() >= 180) {
                Serial.printf(
                    "\n=== ON-DEVICE SGD COMPLETE! %zu epochs in %lu ms | loss: %.3f -> %.3f | saved to flash ===\n\n",
                    kSgdEpochs,
                    static_cast<unsigned long>(lastTrainMs_),
                    lastLossBefore_,
                    lastLossAfter_
                );
                Serial.printf(
                    "@JSON {\"type\":\"cal_done\",\"calibrated\":true,\"epochs\":%zu,"
                    "\"train_ms\":%lu,\"loss_before\":%.4f,\"loss_after\":%.4f}\n",
                    kSgdEpochs,
                    static_cast<unsigned long>(lastTrainMs_),
                    lastLossBefore_,
                    lastLossAfter_
                );
            }
            return true;
        }
        announceProgress();
    }
    return false;
}

void PersonalAdapter::adapt(
    const float baseProbs[kNumClasses],
    const float embedding[kEmbDim],
    float outProbs[kNumClasses]
) const {
    if (!calibrated_) {
        memcpy(outProbs, baseProbs, kNumClasses * sizeof(float));
        return;
    }

    float normEmb[kEmbDim];
    l2Normalize(embedding, normEmb);

    float logits[kNumClasses];
    for (size_t c = 0; c < kNumClasses; c++) {
        float delta = weights_.b[c];
        for (size_t j = 0; j < kEmbDim; j++) {
            delta += weights_.W[c][j] * normEmb[j];
        }
        logits[c] = logf(fmaxf(baseProbs[c], 1e-6f)) + delta;
    }
    computeSoftmax(logits, outProbs);
}
