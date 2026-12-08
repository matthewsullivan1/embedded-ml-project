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
    "Stay QUIET until 8/8 fills (voiced frames are skipped)...",
    "Talk NORMALLY (no fillers) until 8/8 fills...",
    "Say vowel fillers ('UH'/'AH'/'EH'/'ER') repeatedly until 8/8 fills...",
    "Say nasal fillers ('UM'/'UHM') repeatedly until 8/8 fills..."
};

float clampWeight(float v, float maxAbs) {
    if (v > maxAbs) return maxAbs;
    if (v < -maxAbs) return -maxAbs;
    return v;
}
}  // namespace

bool PersonalAdapter::isValidInput(
    const float embedding[kEmbDim],
    const float baseProbs[kNumClasses]
) {
    if (embedding == nullptr || baseProbs == nullptr) {
        return false;
    }
    float embNormSq = 0.0f;
    for (size_t i = 0; i < kEmbDim; i++) {
        if (!std::isfinite(embedding[i])) {
            return false;
        }
        embNormSq += embedding[i] * embedding[i];
    }
    if (!std::isfinite(embNormSq) || embNormSq <= 1e-12f) {
        return false;
    }

    float probSum = 0.0f;
    for (size_t c = 0; c < kNumClasses; c++) {
        if (!std::isfinite(baseProbs[c]) || baseProbs[c] < 0.0f || baseProbs[c] > 1.001f) {
            return false;
        }
        probSum += baseProbs[c];
    }
    return std::isfinite(probSum) && probSum > 1e-6f;
}

bool PersonalAdapter::weightsValid(const AdapterWeights& w) {
    for (size_t c = 0; c < kNumClasses; c++) {
        if (!std::isfinite(w.b[c]) || fabsf(w.b[c]) > kMaxBiasAbs) {
            return false;
        }
        for (size_t j = 0; j < kEmbDim; j++) {
            if (!std::isfinite(w.W[c][j]) || fabsf(w.W[c][j]) > kMaxWeightAbs) {
                return false;
            }
        }
    }
    return true;
}

bool PersonalAdapter::l2Normalize(const float in[kEmbDim], float out[kEmbDim]) {
    float sumSq = 0.0f;
    for (size_t i = 0; i < kEmbDim; i++) {
        if (!std::isfinite(in[i])) {
            return false;
        }
        sumSq += in[i] * in[i];
    }
    if (!std::isfinite(sumSq) || sumSq <= 1e-12f) {
        return false;
    }
    const float invNorm = 1.0f / sqrtf(sumSq);
    for (size_t i = 0; i < kEmbDim; i++) {
        out[i] = in[i] * invNorm;
    }
    return true;
}

float PersonalAdapter::dotProduct(const float a[kEmbDim], const float b[kEmbDim]) {
    float s = 0.0f;
    for (size_t i = 0; i < kEmbDim; i++) {
        s += a[i] * b[i];
    }
    return s;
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

bool PersonalAdapter::begin(const char* profileId, uint32_t modelFingerprint) {
    modelFingerprint_ = modelFingerprint;
    return switchProfile(profileId);
}

void PersonalAdapter::clearReplayBuffer() {
    memset(replayBuf_, 0, sizeof(replayBuf_));
    memset(replayCount_, 0, sizeof(replayCount_));
    memset(replayWriteIdx_, 0, sizeof(replayWriteIdx_));
}

void PersonalAdapter::addReplaySample(const CalibrationSample& sample) {
    if (sample.label >= kNumClasses) {
        return;
    }
    const size_t c = sample.label;
    replayBuf_[c][replayWriteIdx_[c]] = sample;
    replayWriteIdx_[c] = (replayWriteIdx_[c] + 1) % kReplayPerClass;
    if (replayCount_[c] < kReplayPerClass) {
        replayCount_[c]++;
    }
}

void PersonalAdapter::seedReplayFromCalibration() {
    clearReplayBuffer();
    if (calBuffer_ == nullptr || calSampleCount_ == 0) {
        return;
    }
    size_t seenPerClass[kNumClasses] = {};
    for (size_t i = 0; i < calSampleCount_; i++) {
        const CalibrationSample& s = calBuffer_[i];
        if (s.label >= kNumClasses) {
            continue;
        }
        // Take every other sample (8 samples -> 4 evenly spaced replay anchors per class)
        if ((seenPerClass[s.label] % 2) == 0 && replayCount_[s.label] < kReplayPerClass) {
            addReplaySample(s);
        }
        seenPerClass[s.label]++;
    }
}

size_t PersonalAdapter::replayCount() const {
    size_t total = 0;
    for (size_t c = 0; c < kNumClasses; c++) {
        total += replayCount_[c];
    }
    return total;
}

bool PersonalAdapter::switchProfile(const char* profileId) {
    calibrating_ = false;
    calLastFailed_ = false;
    calFailReason_ = "";
    freeCalibrationBuffer();
    clearReplayBuffer();
    memset(&weights_, 0, sizeof(weights_));
    dirty_ = false;
    correctionCount_ = 0;
    lastCorrectionLossBefore_ = 0.0f;
    lastCorrectionLossAfter_ = 0.0f;
    lastParamDeltaNorm_ = 0.0f;
    lastTrainMs_ = 0;
    lastLossBefore_ = 0.0f;
    lastLossAfter_ = 0.0f;

    buildNvsKey(profileId);
    calibrated_ = loadFromFlash();
    if (calibrated_) {
        Serial.printf(
            "PersonalAdapter [%s]: loaded saved SGD weights (fp=0x%08lx, corrections=%lu).\n",
            profileId_,
            static_cast<unsigned long>(modelFingerprint_),
            static_cast<unsigned long>(correctionCount_)
        );
    } else {
        Serial.printf(
            "PersonalAdapter [%s]: using general model (tap Adapt Voice to train).\n",
            profileId_
        );
    }
    return true;
}

bool PersonalAdapter::loadFromFlash() {
    Preferences prefs;
    if (!prefs.begin(kNvsNamespace, true)) {
        return false;
    }
    const size_t expectedBytes = sizeof(PersistedAdapterBlob);
    const size_t stored = prefs.getBytesLength(nvsKey_);
    PersistedAdapterBlob blob{};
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
        blob.numClasses != kNumClasses ||
        blob.embDim != kEmbDim ||
        blob.modelFingerprint != modelFingerprint_ ||
        !weightsValid(blob.weights)) {
        Serial.printf(
            "PersonalAdapter [%s]: ignoring incompatible saved weights (stored fp=0x%08lx, active fp=0x%08lx).\n",
            profileId_,
            static_cast<unsigned long>(blob.modelFingerprint),
            static_cast<unsigned long>(modelFingerprint_)
        );
        return false;
    }

    weights_ = blob.weights;
    correctionCount_ = blob.correctionCount;
    return (blob.flags & 0x1u) != 0;
}

bool PersonalAdapter::saveToFlash() {
    if (!weightsValid(weights_)) {
        return false;
    }
    PersistedAdapterBlob blob{};
    blob.magic = kBlobMagic;
    blob.schemaVersion = kBlobSchemaVersion;
    blob.numClasses = static_cast<uint16_t>(kNumClasses);
    blob.embDim = static_cast<uint16_t>(kEmbDim);
    blob.flags = calibrated_ ? 0x1u : 0x0u;
    blob.modelFingerprint = modelFingerprint_;
    blob.correctionCount = correctionCount_;
    blob.weights = weights_;

    Preferences prefs;
    if (!prefs.begin(kNvsNamespace, false)) {
        Serial.println("PersonalAdapter: failed to open NVS flash for writing.");
        return false;
    }
    const size_t written = prefs.putBytes(nvsKey_, &blob, sizeof(blob));
    prefs.end();

    if (written != sizeof(blob)) {
        Serial.printf("PersonalAdapter [%s]: NVS write failed.\n", profileId_);
        return false;
    }
    dirty_ = false;
    return true;
}

bool PersonalAdapter::saveIfDirty() {
    if (!dirty_) {
        return true;
    }
    return saveToFlash();
}

void PersonalAdapter::resetCalibration() {
    calibrating_ = false;
    calibrated_ = false;
    dirty_ = false;
    calLastFailed_ = false;
    calFailReason_ = "";
    correctionCount_ = 0;
    lastCorrectionLossBefore_ = 0.0f;
    lastCorrectionLossAfter_ = 0.0f;
    lastParamDeltaNorm_ = 0.0f;
    freeCalibrationBuffer();
    clearReplayBuffer();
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

void PersonalAdapter::cancelCalibration() {
    if (!calibrating_) {
        return;
    }
    freeCalibrationBuffer();
    calibrating_ = false;
    calLastFailed_ = true;
    calFailReason_ = "cancelled";
    Serial.printf("PersonalAdapter [%s]: calibration cancelled; previous profile preserved.\n", profileId_);
}

void PersonalAdapter::failCalibration(const char* reason) {
    freeCalibrationBuffer();
    calibrating_ = false;
    calLastFailed_ = true;
    calFailReason_ = reason ? reason : "failed";
    if (Serial && Serial.availableForWrite() >= 140) {
        Serial.printf(
            "@JSON {\"type\":\"cal_failed\",\"reason\":\"%s\",\"class\":\"%s\","
            "\"captured\":%zu,\"needed\":%zu,\"preserved\":%s}\n",
            calFailReason_,
            (calClassIdx_ < kNumClasses) ? ModelRunner::kClassNames[calClassIdx_] : "",
            (calClassIdx_ < kNumClasses) ? calClassCounts_[calClassIdx_] : 0,
            kTargetSamplesPerClass,
            calibrated_ ? "true" : "false"
        );
    }
}

void PersonalAdapter::startCalibration() {
    freeCalibrationBuffer();
    calBuffer_ = new (std::nothrow) CalibrationSample[kMaxTotalSamples];
    if (calBuffer_ == nullptr) {
        Serial.println("PersonalAdapter: out of heap for calibration buffer.");
        calibrating_ = false;
        calLastFailed_ = true;
        calFailReason_ = "oom";
        return;
    }

    calibrating_ = true;
    calLastFailed_ = false;
    calFailReason_ = "";
    calClassIdx_ = 0;
    calElapsedSteps_ = 0;
    stepsSinceLastAccept_ = kMinStepsBetweenSamples;
    hasPrevClassSample_ = false;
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
    st.lastCalibrationFailed = calLastFailed_;
    st.lastFailReason = calFailReason_;
    st.correctionCount = correctionCount_;
    st.lastCorrectionLossBefore = lastCorrectionLossBefore_;
    st.lastCorrectionLossAfter = lastCorrectionLossAfter_;
    st.lastParamDeltaNorm = lastParamDeltaNorm_;
    st.replayCount = replayCount();
    st.dirty = dirty_;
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

bool PersonalAdapter::trainCandidateSGD(
    AdapterWeights& outCandidate,
    float& outLossBefore,
    float& outLossAfter,
    uint32_t& outTrainMs
) const {
    memset(&outCandidate, 0, sizeof(outCandidate));
    if (calBuffer_ == nullptr || calSampleCount_ < kMaxTotalSamples) {
        return false;
    }
    for (size_t c = 0; c < kNumClasses; c++) {
        if (calClassCounts_[c] < kTargetSamplesPerClass) {
            return false;
        }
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
                float dot = outCandidate.b[c];
                for (size_t j = 0; j < kEmbDim; j++) {
                    dot += outCandidate.W[c][j] * s.normEmb[j];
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
        float bMean = 0.0f;
        for (size_t c = 0; c < kNumClasses; c++) {
            const float bVal = outCandidate.b[c];
            regLoss += bVal * bVal;
            outCandidate.b[c] = clampWeight(
                bVal - kSgdLearningRate * (gradB[c] + kSgdL2Decay * bVal),
                kMaxBiasAbs
            );
            bMean += outCandidate.b[c];
            for (size_t j = 0; j < kEmbDim; j++) {
                const float w = outCandidate.W[c][j];
                regLoss += w * w;
                const float g = gradW[c][j] + kSgdL2Decay * w;
                outCandidate.W[c][j] = clampWeight(w - kSgdLearningRate * g, kMaxWeightAbs);
            }
        }
        // Zero-mean center class biases so calibration cannot drift into global filler bias
        bMean /= static_cast<float>(kNumClasses);
        for (size_t c = 0; c < kNumClasses; c++) {
            outCandidate.b[c] = clampWeight(outCandidate.b[c] - bMean, kMaxBiasAbs);
        }

        const float totalLoss = ceLoss * invN + 0.5f * kSgdL2Decay * regLoss;
        if (!std::isfinite(totalLoss)) {
            return false;
        }
        if (epoch == 0) {
            initialLoss = totalLoss;
        }
        finalLoss = totalLoss;
    }

    if (!weightsValid(outCandidate)) {
        return false;
    }

    // Sanity check: candidate must not collapse normal speech recall into fillers
    size_t speechTotal = 0;
    size_t speechCorrect = 0;
    for (size_t n = 0; n < calSampleCount_; n++) {
        const CalibrationSample& s = calBuffer_[n];
        if (s.label != 1) continue;
        speechTotal++;
        for (size_t c = 0; c < kNumClasses; c++) {
            float dot = outCandidate.b[c];
            for (size_t j = 0; j < kEmbDim; j++) {
                dot += outCandidate.W[c][j] * s.normEmb[j];
            }
            logits[c] = s.baseLogits[c] + dot;
        }
        computeSoftmax(logits, probs);
        size_t bestC = 0;
        for (size_t c = 1; c < kNumClasses; c++) {
            if (probs[c] > probs[bestC]) bestC = c;
        }
        if (bestC == 1) speechCorrect++;
    }
    if (speechTotal > 0 && speechCorrect * 8 < speechTotal * 5) {
        return false;
    }

    outTrainMs = millis() - startMs;
    outLossBefore = initialLoss;
    outLossAfter = finalLoss;
    return true;
}

bool PersonalAdapter::feedCalibrationStep(
    const float embedding[kEmbDim],
    const float baseProbs[kNumClasses]
) {
    if (!calibrating_ || calBuffer_ == nullptr) {
        return false;
    }

    calElapsedSteps_++;
    stepsSinceLastAccept_++;

    // Reject non-finite inputs without accepting them
    if (calElapsedSteps_ > kWarmupStepsPerClass && isValidInput(embedding, baseProbs)) {
        const bool isSilence = (baseProbs[0] >= kSilenceGateThresh);
        // Silence class requires quiet frames; speech/filler classes require voiced frames
        const bool gatePass = (calClassIdx_ == 0) ? isSilence : !isSilence;

        if (gatePass &&
            stepsSinceLastAccept_ >= kMinStepsBetweenSamples &&
            calSampleCount_ < kMaxTotalSamples) {
            float normEmb[kEmbDim];
            if (l2Normalize(embedding, normEmb)) {
                bool tooSimilar = false;
                if (calClassIdx_ > 0 && hasPrevClassSample_ && stepsSinceLastAccept_ < 4) {
                    const float cosSim = dotProduct(normEmb, prevClassEmb_);
                    if (cosSim >= kDuplicateCosineThresh) {
                        tooSimilar = true;
                    }
                }

                if (!tooSimilar) {
                    CalibrationSample& s = calBuffer_[calSampleCount_];
                    memcpy(s.normEmb, normEmb, sizeof(s.normEmb));
                    for (size_t c = 0; c < kNumClasses; c++) {
                        s.baseLogits[c] = logf(fmaxf(baseProbs[c], 1e-6f));
                    }
                    s.label = static_cast<uint8_t>(calClassIdx_);
                    calSampleCount_++;
                    calClassCounts_[calClassIdx_]++;
                    memcpy(prevClassEmb_, normEmb, sizeof(prevClassEmb_));
                    hasPrevClassSample_ = true;
                    stepsSinceLastAccept_ = 0;
                    announceProgress();
                }
            }
        }
    }

    const bool classComplete = (calClassCounts_[calClassIdx_] >= kTargetSamplesPerClass);
    const bool classTimedOut = (calElapsedSteps_ >= kMaxStepsPerClass);

    if (!classComplete && classTimedOut) {
        failCalibration("timeout_incomplete");
        return false;
    }

    if (classComplete) {
        calClassIdx_++;
        calElapsedSteps_ = 0;
        stepsSinceLastAccept_ = kMinStepsBetweenSamples;
        hasPrevClassSample_ = false;

        if (calClassIdx_ >= kNumClasses) {
            AdapterWeights candidate{};
            float lossBefore = 0.0f;
            float lossAfter = 0.0f;
            uint32_t trainMs = 0;
            const bool trained = trainCandidateSGD(candidate, lossBefore, lossAfter, trainMs);
            if (trained) {
                seedReplayFromCalibration();
            }
            freeCalibrationBuffer();
            calibrating_ = false;

            if (!trained) {
                calLastFailed_ = true;
                calFailReason_ = "training_failed";
                return false;
            }

            // Replace profile only after candidate training succeeds
            weights_ = candidate;
            calibrated_ = true;
            calLastFailed_ = false;
            calFailReason_ = "";
            correctionCount_ = 0;
            lastTrainMs_ = trainMs;
            lastLossBefore_ = lossBefore;
            lastLossAfter_ = lossAfter;
            dirty_ = true;

            const bool saved = saveToFlash();

            if (Serial && Serial.availableForWrite() >= 180) {
                Serial.printf(
                    "\n=== ON-DEVICE SGD COMPLETE! %zu epochs in %lu ms | loss: %.3f -> %.3f | saved=%s ===\n\n",
                    kSgdEpochs,
                    static_cast<unsigned long>(lastTrainMs_),
                    lastLossBefore_,
                    lastLossAfter_,
                    saved ? "true" : "false"
                );
                Serial.printf(
                    "@JSON {\"type\":\"cal_done\",\"calibrated\":true,\"saved\":%s,\"epochs\":%zu,"
                    "\"train_ms\":%lu,\"loss_before\":%.4f,\"loss_after\":%.4f}\n",
                    saved ? "true" : "false",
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

bool PersonalAdapter::learnFromCorrection(
    const float embedding[kEmbDim],
    const float baseProbs[kNumClasses],
    uint8_t correctLabel,
    float learningRate,
    float l2Decay,
    size_t steps
) {
    if (correctLabel >= kNumClasses ||
        !isValidInput(embedding, baseProbs) ||
        !std::isfinite(learningRate) || learningRate <= 0.0f || learningRate > 1.0f ||
        !std::isfinite(l2Decay) || l2Decay < 0.0f || l2Decay > 10.0f ||
        steps == 0) {
        return false;
    }

    CalibrationSample newSample{};
    if (!l2Normalize(embedding, newSample.normEmb)) {
        return false;
    }
    for (size_t c = 0; c < kNumClasses; c++) {
        newSample.baseLogits[c] = logf(fmaxf(baseProbs[c], 1e-6f));
    }
    newSample.label = correctLabel;

    // Operate on a candidate copy starting from current weights (never zeroes prior learning)
    AdapterWeights candidate = weights_;
    float gradW[kNumClasses][kEmbDim];
    float gradB[kNumClasses];
    float logits[kNumClasses];
    float probs[kNumClasses];

    auto evalSampleLoss = [&](const AdapterWeights& w, const CalibrationSample& s) -> float {
        for (size_t c = 0; c < kNumClasses; c++) {
            float dot = w.b[c];
            for (size_t j = 0; j < kEmbDim; j++) {
                dot += w.W[c][j] * s.normEmb[j];
            }
            logits[c] = s.baseLogits[c] + dot;
        }
        computeSoftmax(logits, probs);
        return -logf(fmaxf(probs[s.label], 1e-7f));
    };

    const float lossBefore = evalSampleLoss(candidate, newSample);
    if (!std::isfinite(lossBefore)) {
        return false;
    }

    for (size_t step = 0; step < steps; step++) {
        memset(gradW, 0, sizeof(gradW));
        memset(gradB, 0, sizeof(gradB));
        float totalWeight = 0.0f;

        auto accumulateSample = [&](const CalibrationSample& s, float sampleWeight) {
            for (size_t c = 0; c < kNumClasses; c++) {
                float dot = candidate.b[c];
                for (size_t j = 0; j < kEmbDim; j++) {
                    dot += candidate.W[c][j] * s.normEmb[j];
                }
                logits[c] = s.baseLogits[c] + dot;
            }
            computeSoftmax(logits, probs);

            // Compute all class errors from the same forward pass before modifying weights
            for (size_t c = 0; c < kNumClasses; c++) {
                const float target = (c == s.label) ? 1.0f : 0.0f;
                const float err = (probs[c] - target) * sampleWeight;
                gradB[c] += err;
                for (size_t j = 0; j < kEmbDim; j++) {
                    gradW[c][j] += err * s.normEmb[j];
                }
            }
            totalWeight += sampleWeight;
        };

        accumulateSample(newSample, 1.0f);
        for (size_t c = 0; c < kNumClasses; c++) {
            for (size_t idx = 0; idx < replayCount_[c]; idx++) {
                accumulateSample(replayBuf_[c][idx], kReplaySampleWeight);
            }
        }

        const float invWeight = (totalWeight > 1e-6f) ? (1.0f / totalWeight) : 1.0f;

        // Add L2 regularization and compute gradient norm for bounded step protection
        float gradNormSq = 0.0f;
        for (size_t c = 0; c < kNumClasses; c++) {
            gradB[c] = gradB[c] * invWeight + l2Decay * candidate.b[c];
            if (!std::isfinite(gradB[c])) {
                return false;
            }
            gradNormSq += gradB[c] * gradB[c];
            for (size_t j = 0; j < kEmbDim; j++) {
                gradW[c][j] = gradW[c][j] * invWeight + l2Decay * candidate.W[c][j];
                if (!std::isfinite(gradW[c][j])) {
                    return false;
                }
                gradNormSq += gradW[c][j] * gradW[c][j];
            }
        }

        float clipScale = 1.0f;
        const float gradNorm = sqrtf(gradNormSq);
        if (gradNorm > kMaxStepGradNorm) {
            clipScale = kMaxStepGradNorm / gradNorm;
        }

        for (size_t c = 0; c < kNumClasses; c++) {
            candidate.b[c] = clampWeight(
                candidate.b[c] - learningRate * clipScale * gradB[c],
                kMaxBiasAbs
            );
            for (size_t j = 0; j < kEmbDim; j++) {
                candidate.W[c][j] = clampWeight(
                    candidate.W[c][j] - learningRate * clipScale * gradW[c][j],
                    kMaxWeightAbs
                );
            }
        }
    }

    const float lossAfter = evalSampleLoss(candidate, newSample);
    if (!std::isfinite(lossAfter) || !weightsValid(candidate)) {
        return false;
    }

    float deltaSq = 0.0f;
    for (size_t c = 0; c < kNumClasses; c++) {
        const float db = candidate.b[c] - weights_.b[c];
        deltaSq += db * db;
        for (size_t j = 0; j < kEmbDim; j++) {
            const float dw = candidate.W[c][j] - weights_.W[c][j];
            deltaSq += dw * dw;
        }
    }

    weights_ = candidate;
    calibrated_ = true;
    dirty_ = true;
    correctionCount_++;
    lastCorrectionLossBefore_ = lossBefore;
    lastCorrectionLossAfter_ = lossAfter;
    lastParamDeltaNorm_ = sqrtf(deltaSq);
    addReplaySample(newSample);

    if (Serial && Serial.availableForWrite() >= 160) {
        Serial.printf(
            "@JSON {\"type\":\"correction_applied\",\"profile\":\"%s\",\"label\":\"%s\","
            "\"count\":%lu,\"loss_before\":%.4f,\"loss_after\":%.4f,\"delta_norm\":%.4f,\"replay\":%zu}\n",
            profileId_,
            ModelRunner::kClassNames[correctLabel],
            static_cast<unsigned long>(correctionCount_),
            lastCorrectionLossBefore_,
            lastCorrectionLossAfter_,
            lastParamDeltaNorm_,
            replayCount()
        );
    }
    return true;
}

void PersonalAdapter::adapt(
    const float baseProbs[kNumClasses],
    const float embedding[kEmbDim],
    float outProbs[kNumClasses]
) const {
    if (!calibrated_ || !isValidInput(embedding, baseProbs)) {
        memcpy(outProbs, baseProbs, kNumClasses * sizeof(float));
        return;
    }

    float normEmb[kEmbDim];
    if (!l2Normalize(embedding, normEmb)) {
        memcpy(outProbs, baseProbs, kNumClasses * sizeof(float));
        return;
    }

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
