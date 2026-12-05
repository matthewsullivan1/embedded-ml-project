#include "PersonalAdapter.h"

#include <Arduino.h>
#include <Preferences.h>
#include <cmath>
#include <cstring>

namespace {
constexpr const char* kNvsNamespace = "voice_adapt";
constexpr const char* kNvsKeyProtos = "protos_v1";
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

bool PersonalAdapter::begin() {
    calibrated_ = loadFromFlash();
    if (calibrated_) {
        Serial.println("PersonalAdapter: loaded saved personal voice profile from NVS flash.");
    } else {
        Serial.println("PersonalAdapter: using general model (send 'c' to adapt to your voice).");
    }
    return true;
}

bool PersonalAdapter::loadFromFlash() {
    Preferences prefs;
    if (!prefs.begin(kNvsNamespace, true)) {
        return false;
    }
    const size_t expectedBytes = sizeof(prototypes_);
    const size_t stored = prefs.getBytesLength(kNvsKeyProtos);
    bool ok = false;
    if (stored == expectedBytes) {
        ok = (prefs.getBytes(kNvsKeyProtos, prototypes_, expectedBytes) == expectedBytes);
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
    prefs.putBytes(kNvsKeyProtos, prototypes_, sizeof(prototypes_));
    prefs.end();
}

void PersonalAdapter::resetCalibration() {
    calibrating_ = false;
    calibrated_ = false;
    memset(prototypes_, 0, sizeof(prototypes_));

    Preferences prefs;
    if (prefs.begin(kNvsNamespace, false)) {
        prefs.remove(kNvsKeyProtos);
        prefs.end();
    }
    Serial.println("PersonalAdapter: cleared personal voice profile (reverted to general model).");
}

void PersonalAdapter::startCalibration() {
    calibrating_ = true;
    calClassIdx_ = 0;
    calElapsedSteps_ = 0;
    memset(accum_, 0, sizeof(accum_));
    memset(accumCounts_, 0, sizeof(accumCounts_));

    Serial.println("\n=== VOICE-GATED ON-DEVICE ADAPTATION ===");
    announceProgress();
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
        accumCounts_[calClassIdx_],
        kTargetSamplesPerClass,
        kCalPrompts[calClassIdx_]
    );
}

bool PersonalAdapter::feedCalibrationStep(
    const float embedding[kEmbDim],
    const float baseProbs[kNumClasses]
) {
    if (!calibrating_) {
        return false;
    }

    calElapsedSteps_++;

    // Skip initial warmup steps so the user has ~1s to read the prompt
    if (calElapsedSteps_ > kWarmupStepsPerClass) {
        // Voice gate: for silence (class 0) accept quiet frames; for speech/uh/um ignore silent gaps
        const bool isSilence = (baseProbs[0] >= 0.45f);
        const bool accept = (calClassIdx_ == 0) ? true : !isSilence;

        if (accept) {
            float normEmb[kEmbDim];
            l2Normalize(embedding, normEmb);
            for (size_t i = 0; i < kEmbDim; i++) {
                accum_[calClassIdx_][i] += normEmb[i];
            }
            accumCounts_[calClassIdx_]++;
            announceProgress();
        }
    }

    const bool classDone =
        (accumCounts_[calClassIdx_] >= kTargetSamplesPerClass) ||
        (calElapsedSteps_ >= kMaxStepsPerClass);

    if (classDone) {
        const float invCount =
            (accumCounts_[calClassIdx_] > 0)
                ? (1.0f / static_cast<float>(accumCounts_[calClassIdx_]))
                : 1.0f;
        float avg[kEmbDim];
        for (size_t i = 0; i < kEmbDim; i++) {
            avg[i] = accum_[calClassIdx_][i] * invCount;
        }
        l2Normalize(avg, prototypes_[calClassIdx_]);

        calClassIdx_++;
        calElapsedSteps_ = 0;

        if (calClassIdx_ >= kNumClasses) {
            calibrating_ = false;
            calibrated_ = true;
            saveToFlash();
            Serial.println("\n=== ADAPTATION COMPLETE! Personal voice profile saved to ESP32 flash. ===\n");
            Serial.println("@JSON {\"type\":\"cal_done\",\"calibrated\":true}");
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
    float maxLogit = -1e30f;
    for (size_t c = 0; c < kNumClasses; c++) {
        float dot = 0.0f;
        for (size_t i = 0; i < kEmbDim; i++) {
            dot += normEmb[i] * prototypes_[c][i];
        }
        logits[c] = dot * kCosineTemp;
        if (logits[c] > maxLogit) {
            maxLogit = logits[c];
        }
    }

    float expSum = 0.0f;
    float protoProbs[kNumClasses];
    for (size_t c = 0; c < kNumClasses; c++) {
        protoProbs[c] = expf(logits[c] - maxLogit);
        expSum += protoProbs[c];
    }

    for (size_t c = 0; c < kNumClasses; c++) {
        protoProbs[c] /= (expSum > 1e-12f ? expSum : 1.0f);
        outProbs[c] = (1.0f - kBlendAlpha) * baseProbs[c] + kBlendAlpha * protoProbs[c];
    }
}
