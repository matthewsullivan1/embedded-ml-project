#include "CustomFillerDetector.h"

#include <Arduino.h>
#include <Preferences.h>
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace {
constexpr const char* kCustomNvsNamespace = "custom_fill";
constexpr float kUnitQuantScale = 120.0f;

int8_t quantizeUnit(float v) {
    float scaled = v * kUnitQuantScale;
    if (scaled > 127.0f) scaled = 127.0f;
    if (scaled < -127.0f) scaled = -127.0f;
    return static_cast<int8_t>(lroundf(scaled));
}

void l2NormalizeFrame(
    const float in[CustomFillerDetector::kNumCepstra],
    int8_t out[CustomFillerDetector::kNumCepstra]
) {
    float sumSq = 0.0f;
    for (size_t c = 0; c < CustomFillerDetector::kNumCepstra; c++) {
        const float v = std::isfinite(in[c]) ? in[c] : 0.0f;
        sumSq += v * v;
    }
    const float invNorm = (sumSq > 1e-8f) ? (1.0f / sqrtf(sumSq)) : 0.0f;
    for (size_t c = 0; c < CustomFillerDetector::kNumCepstra; c++) {
        const float v = std::isfinite(in[c]) ? in[c] : 0.0f;
        out[c] = quantizeUnit(v * invNorm);
    }
}

float clampf(float v, float lo, float hi) {
    if (v < lo) return lo;
    if (v > hi) return hi;
    return v;
}

float frameCosineDist(
    const int8_t a[CustomFillerDetector::kNumCepstra],
    const int8_t b[CustomFillerDetector::kNumCepstra]
) {
    int32_t dot = 0;
    for (size_t c = 0; c < CustomFillerDetector::kNumCepstra; c++) {
        dot += static_cast<int32_t>(a[c]) * static_cast<int32_t>(b[c]);
    }
    const float cosSim = static_cast<float>(dot) / (kUnitQuantScale * kUnitQuantScale);
    return clampf(1.0f - cosSim, 0.0f, 2.0f);
}
}  // namespace

bool CustomFillerDetector::sanitizeWord(const char* raw, char out[16]) {
    if (!raw || !out) return false;
    size_t len = 0;
    bool prevSpace = true;
    for (const char* p = raw; *p != '\0' && len < 15; ++p) {
        const unsigned char uc = static_cast<unsigned char>(*p);
        if (std::isalnum(uc) || uc == '\'' || uc == '-') {
            out[len++] = static_cast<char>(std::tolower(uc));
            prevSpace = false;
        } else if (uc == ' ' && !prevSpace && len < 14) {
            out[len++] = ' ';
            prevSpace = true;
        }
    }
    while (len > 0 && out[len - 1] == ' ') {
        len--;
    }
    out[len] = '\0';
    return len >= 2;
}

void CustomFillerDetector::buildSlotKey(size_t slot, char outKey[16]) const {
    // Keep NVS key <= 15 chars: e.g. "cw_user1_0"
    snprintf(outKey, 16, "cw_%.9s_%u", profileId_, static_cast<unsigned>(slot));
}

bool CustomFillerDetector::begin(const char* profileId) {
    return switchProfile(profileId);
}

bool CustomFillerDetector::switchProfile(const char* profileId) {
    cancelEnrollment();
    const char* safe = (profileId && profileId[0]) ? profileId : "user1";
    strncpy(profileId_, safe, sizeof(profileId_) - 1);
    profileId_[sizeof(profileId_) - 1] = '\0';

    memset(slots_, 0, sizeof(slots_));
    memset(cooldowns_, 0, sizeof(cooldowns_));
    memset(slotDirty_, 0, sizeof(slotDirty_));
    dirty_ = false;
    lastFailed_ = false;
    lastFailReason_ = "";

    size_t loaded = 0;
    for (size_t s = 0; s < kMaxWords; s++) {
        if (loadSlot(s)) {
            loaded++;
        }
    }
    Serial.printf(
        "CustomFillerDetector [%s]: loaded %zu custom filler word(s) from NVS.\n",
        profileId_,
        loaded
    );
    return true;
}

bool CustomFillerDetector::loadSlot(size_t slot) {
    if (slot >= kMaxWords) return false;
    char key[16];
    buildSlotKey(slot, key);

    Preferences prefs;
    if (!prefs.begin(kCustomNvsNamespace, true)) {
        return false;
    }
    PersistedWordBlob blob{};
    const size_t expected = sizeof(PersistedWordBlob);
    const bool ok = (prefs.getBytesLength(key) == expected) &&
                    (prefs.getBytes(key, &blob, expected) == expected);
    prefs.end();

    if (!ok ||
        blob.magic != kBlobMagic ||
        blob.schemaVersion != kBlobSchemaVersion ||
        blob.numCepstra != kNumCepstra ||
        blob.templateFrames != kTemplateFrames ||
        blob.templateCount == 0 ||
        blob.templateCount > kTemplatesPerWord ||
        !std::isfinite(blob.threshold) ||
        blob.threshold < kMinThreshold * 0.5f ||
        blob.threshold > kMaxThreshold * 2.0f) {
        return false;
    }

    char clean[16];
    if (!sanitizeWord(blob.word, clean)) {
        return false;
    }

    WordSlot& dst = slots_[slot];
    dst = {};
    dst.active = true;
    dst.enabled = (blob.enabled != 0);
    strncpy(dst.word, clean, sizeof(dst.word) - 1);
    dst.threshold = clampf(blob.threshold, kMinThreshold, kMaxThreshold);
    dst.hitCount = blob.hitCount;
    dst.falseAlarmCount = blob.falseAlarmCount;
    dst.templateCount = blob.templateCount;
    memcpy(dst.templates, blob.templates, sizeof(dst.templates));
    return true;
}

bool CustomFillerDetector::saveSlot(size_t slot) {
    if (slot >= kMaxWords) return false;
    char key[16];
    buildSlotKey(slot, key);

    Preferences prefs;
    if (!prefs.begin(kCustomNvsNamespace, false)) {
        return false;
    }

    if (!slots_[slot].active) {
        prefs.remove(key);
        prefs.end();
        slotDirty_[slot] = false;
        return true;
    }

    const WordSlot& src = slots_[slot];
    PersistedWordBlob blob{};
    blob.magic = kBlobMagic;
    blob.schemaVersion = kBlobSchemaVersion;
    blob.numCepstra = static_cast<uint16_t>(kNumCepstra);
    blob.templateFrames = static_cast<uint8_t>(kTemplateFrames);
    blob.templateCount = src.templateCount;
    blob.enabled = src.enabled ? 1 : 0;
    strncpy(blob.word, src.word, sizeof(blob.word) - 1);
    blob.threshold = src.threshold;
    blob.hitCount = src.hitCount;
    blob.falseAlarmCount = src.falseAlarmCount;
    memcpy(blob.templates, src.templates, sizeof(blob.templates));

    const size_t written = prefs.putBytes(key, &blob, sizeof(blob));
    prefs.end();

    if (written != sizeof(blob)) {
        return false;
    }
    slotDirty_[slot] = false;
    return true;
}

bool CustomFillerDetector::saveIfDirty() {
    if (!dirty_) return true;
    bool allOk = true;
    for (size_t s = 0; s < kMaxWords; s++) {
        if (slotDirty_[s]) {
            if (!saveSlot(s)) {
                allOk = false;
            }
        }
    }
    if (allOk) {
        dirty_ = false;
    }
    return allOk;
}

int CustomFillerDetector::findSlotForWord(const char* cleanWord, int requestedSlot) const {
    if (requestedSlot >= 0 && requestedSlot < static_cast<int>(kMaxWords)) {
        return requestedSlot;
    }
    // Overwrite matching word name if already enrolled
    for (size_t s = 0; s < kMaxWords; s++) {
        if (slots_[s].active && strcmp(slots_[s].word, cleanWord) == 0) {
            return static_cast<int>(s);
        }
    }
    // Otherwise pick first empty slot
    for (size_t s = 0; s < kMaxWords; s++) {
        if (!slots_[s].active) {
            return static_cast<int>(s);
        }
    }
    return -1;
}

bool CustomFillerDetector::startEnrollment(const char* word, int requestedSlot) {
    char clean[16];
    if (!sanitizeWord(word, clean)) {
        lastFailed_ = true;
        lastFailReason_ = "invalid_word";
        return false;
    }

    const int slot = findSlotForWord(clean, requestedSlot);
    if (slot < 0) {
        lastFailed_ = true;
        lastFailReason_ = "slots_full";
        return false;
    }

    enrolling_ = true;
    positivePhase_ = true;
    lastFailed_ = false;
    lastFailReason_ = "";
    enrollSlot_ = static_cast<size_t>(slot);
    strncpy(enrollWord_, clean, sizeof(enrollWord_) - 1);
    enrollWord_[sizeof(enrollWord_) - 1] = '\0';
    enrollElapsedSteps_ = 0;
    stepsSinceLastCapture_ = kPosMinSpacingSteps;
    posCaptured_ = 0;
    negCaptured_ = 0;
    enrollPosRefDist_ = 0.0f;
    memset(posBuffer_, 0, sizeof(posBuffer_));
    memset(negDistances_, 0, sizeof(negDistances_));

    Serial.printf("\n=== CUSTOM FILLER ENROLLMENT: '%s' (slot %zu) ===\n", enrollWord_, enrollSlot_);
    announceEnrollProgress();
    return true;
}

void CustomFillerDetector::cancelEnrollment() {
    if (!enrolling_) return;
    enrolling_ = false;
    lastFailed_ = true;
    lastFailReason_ = "cancelled";
    if (Serial && Serial.availableForWrite() >= 120) {
        Serial.printf(
            "@JSON {\"type\":\"cw_failed\",\"word\":\"%s\",\"reason\":\"cancelled\"}\n",
            enrollWord_
        );
    }
}

void CustomFillerDetector::failEnrollment(const char* reason) {
    enrolling_ = false;
    lastFailed_ = true;
    lastFailReason_ = reason ? reason : "failed";
    if (Serial && Serial.availableForWrite() >= 140) {
        Serial.printf(
            "@JSON {\"type\":\"cw_failed\",\"word\":\"%s\",\"reason\":\"%s\"}\n",
            enrollWord_,
            lastFailReason_
        );
    }
}

CustomEnrollStatus CustomFillerDetector::enrollStatus() const {
    CustomEnrollStatus st{};
    st.enrolling = enrolling_;
    st.positivePhase = positivePhase_;
    st.lastFailed = lastFailed_;
    st.lastFailReason = lastFailReason_;
    st.targetSlot = enrollSlot_;
    strncpy(st.word, enrollWord_, sizeof(st.word) - 1);
    st.captured = positivePhase_ ? posCaptured_ : negCaptured_;
    st.needed = positivePhase_ ? kEnrollPosTarget : kEnrollNegTarget;
    if (enrolling_) {
        if (positivePhase_) {
            snprintf(
                st.prompt,
                sizeof(st.prompt),
                "Say '%s' clearly (%zu/%zu)...",
                enrollWord_,
                posCaptured_,
                kEnrollPosTarget
            );
        } else {
            snprintf(
                st.prompt,
                sizeof(st.prompt),
                "Speak normally WITHOUT saying '%s' (%zu/%zu)...",
                enrollWord_,
                negCaptured_,
                kEnrollNegTarget
            );
        }
    }
    return st;
}

void CustomFillerDetector::announceEnrollProgress() const {
    if (!Serial || Serial.availableForWrite() < 160) return;
    const CustomEnrollStatus st = enrollStatus();
    Serial.printf(
        "@JSON {\"type\":\"cw_enroll\",\"slot\":%zu,\"word\":\"%s\",\"phase\":\"%s\","
        "\"captured\":%zu,\"needed\":%zu,\"prompt\":\"%s\"}\n",
        st.targetSlot,
        st.word,
        st.positivePhase ? "pos" : "neg",
        st.captured,
        st.needed,
        st.prompt
    );
}

bool CustomFillerDetector::extractNormalizedTemplate(
    const float features[AudioConfig::FEATURE_FRAME_COUNT][AudioConfig::MFCC_COUNT],
    int8_t outTemplate[kTemplateFrames][kNumCepstra]
) {
    constexpr size_t kT = AudioConfig::FEATURE_FRAME_COUNT;
    float minC0 = features[0][0];
    float maxC0 = features[0][0];
    size_t peakIdx = 0;

    for (size_t t = 0; t < kT; t++) {
        const float c0 = features[t][0];
        if (!std::isfinite(c0)) return false;
        if (c0 < minC0) minC0 = c0;
        if (c0 > maxC0) {
            maxC0 = c0;
            peakIdx = t;
        }
    }

    if ((maxC0 - minC0) < kMinEnergyRange) {
        return false;
    }

    // Use 28% energy threshold and bridge internal voiceless consonant closures (up to 5 frames
    // ~100 ms, e.g. /t/ in "matlab") so multi-syllable words stay intact instead of splitting.
    const float thresh = minC0 + 0.28f * (maxC0 - minC0);
    size_t start = peakIdx;
    size_t end = peakIdx;

    while (start > 0) {
        size_t jump = 0;
        const size_t maxLook = (start < kMaxConsonantDipFrames) ? start : kMaxConsonantDipFrames;
        for (size_t k = 1; k <= maxLook; k++) {
            if (features[start - k][0] >= thresh) {
                jump = k;
                break;
            }
        }
        if (jump > 0 && (end - (start - jump) + 1) <= kMaxActiveFrames) {
            start -= jump;
        } else {
            break;
        }
    }

    while (end + 1 < kT) {
        size_t jump = 0;
        const size_t rem = (kT - 1) - end;
        const size_t maxLook = (rem < kMaxConsonantDipFrames) ? rem : kMaxConsonantDipFrames;
        for (size_t k = 1; k <= maxLook; k++) {
            if (features[end + k][0] >= thresh) {
                jump = k;
                break;
            }
        }
        if (jump > 0 && ((end + jump) - start + 1) <= kMaxActiveFrames) {
            end += jump;
        } else {
            break;
        }
    }

    const size_t segLen = end - start + 1;
    if (segLen < kMinActiveFrames || segLen > kMaxActiveFrames) {
        return false;
    }

    // Linearly resample active segment [start..end] to kTemplateFrames
    float resampled[kTemplateFrames][kNumCepstra];
    const float span = static_cast<float>(segLen - 1);
    for (size_t i = 0; i < kTemplateFrames; i++) {
        const float pos = static_cast<float>(start) +
                          (span * static_cast<float>(i)) / static_cast<float>(kTemplateFrames - 1);
        const size_t idx0 = static_cast<size_t>(pos);
        const size_t idx1 = (idx0 + 1 < kT) ? (idx0 + 1) : idx0;
        const float frac = pos - static_cast<float>(idx0);
        for (size_t c = 0; c < kNumCepstra; c++) {
            const float v0 = features[idx0][c + 1];
            const float v1 = features[idx1][c + 1];
            if (!std::isfinite(v0) || !std::isfinite(v1)) return false;
            resampled[i][c] = v0 + frac * (v1 - v0);
        }
    }

    // Per-frame L2 normalization across C1..C12 so isolated templates and continuous
    // running-speech frames live on the exact same unit hypersphere (volume & silence invariant).
    for (size_t i = 0; i < kTemplateFrames; i++) {
        l2NormalizeFrame(resampled[i], outTemplate[i]);
    }
    return true;
}

void CustomFillerDetector::normalizeWindow(
    const float features[AudioConfig::FEATURE_FRAME_COUNT][AudioConfig::MFCC_COUNT],
    int8_t outWindow[AudioConfig::FEATURE_FRAME_COUNT][kNumCepstra]
) {
    constexpr size_t kT = AudioConfig::FEATURE_FRAME_COUNT;
    for (size_t t = 0; t < kT; t++) {
        l2NormalizeFrame(&features[t][1], outWindow[t]);
    }
}

float CustomFillerDetector::subsequenceDtwDistance(
    const int8_t tmpl[kTemplateFrames][kNumCepstra],
    const int8_t window[AudioConfig::FEATURE_FRAME_COUNT][kNumCepstra],
    size_t minEndFrame
) {
    constexpr size_t kM = kTemplateFrames;
    constexpr size_t kN = AudioConfig::FEATURE_FRAME_COUNT;
    constexpr float kInf = 1e9f;
    constexpr float kWarpPenalty = 0.015f;

    // Slope-constrained [0.5, 2.0] Subsequence DTW (Itakura-style step pattern):
    //   (i-1, j-1): 1:1 speech rate
    //   (i-1, j-2): 0.5x speech rate (2 live frames per template frame)
    //   (i-2, j-1): 2.0x speech rate (2 template frames per live frame, paying both distances)
    // This guarantees a 16-frame template spans 9..31 live frames (180..620 ms) and cannot
    // collapse onto 2-3 vowel frames during normal speech or negative calibration.
    float prev2[kN];
    float prev1[kN];
    float curr[kN];
    float dPrev[kN];
    float dCurr[kN];

    for (size_t j = 0; j < kN; j++) {
        dPrev[j] = frameCosineDist(tmpl[0], window[j]);
        prev1[j] = dPrev[j];
        prev2[j] = kInf;
    }

    for (size_t i = 1; i < kM; i++) {
        for (size_t j = 0; j < kN; j++) {
            dCurr[j] = frameCosineDist(tmpl[i], window[j]);
        }
        curr[0] = kInf;
        for (size_t j = 1; j < kN; j++) {
            float best = prev1[j - 1] + dCurr[j];
            if (j >= 2) {
                const float slow = prev1[j - 2] + 0.5f * (dCurr[j - 1] + dCurr[j]) + kWarpPenalty;
                if (slow < best) best = slow;
            }
            if (i >= 2) {
                const float fast = prev2[j - 1] + dPrev[j] + dCurr[j] + kWarpPenalty;
                if (fast < best) best = fast;
            }
            curr[j] = best;
        }
        memcpy(prev2, prev1, sizeof(prev1));
        memcpy(prev1, curr, sizeof(curr));
        memcpy(dPrev, dCurr, sizeof(dCurr));
    }

    const size_t startJ = (minEndFrame < kN) ? minEndFrame : 0;
    float bestEnd = prev1[startJ];
    for (size_t j = startJ + 1; j < kN; j++) {
        if (prev1[j] < bestEnd) {
            bestEnd = prev1[j];
        }
    }
    return bestEnd / static_cast<float>(kM);
}

float CustomFillerDetector::templatePairDistance(
    const int8_t a[kTemplateFrames][kNumCepstra],
    const int8_t b[kTemplateFrames][kNumCepstra]
) {
    constexpr size_t kM = kTemplateFrames;
    constexpr float kInf = 1e9f;
    float prev[kM];
    float curr[kM];

    prev[0] = frameCosineDist(a[0], b[0]);
    for (size_t j = 1; j < kM; j++) {
        prev[j] = prev[j - 1] + frameCosineDist(a[0], b[j]);
    }
    for (size_t i = 1; i < kM; i++) {
        curr[0] = prev[0] + frameCosineDist(a[i], b[0]);
        for (size_t j = 1; j < kM; j++) {
            const int diff = static_cast<int>(i) - static_cast<int>(j);
            if (diff > 4 || diff < -4) {
                curr[j] = kInf;
                continue;
            }
            float best = prev[j - 1];
            if (prev[j] < best) best = prev[j];
            if (curr[j - 1] < best) best = curr[j - 1];
            curr[j] = frameCosineDist(a[i], b[j]) + best;
        }
        memcpy(prev, curr, sizeof(prev));
    }
    return prev[kM - 1] / static_cast<float>(kM);
}

bool CustomFillerDetector::feedEnrollmentStep(
    const float features[AudioConfig::FEATURE_FRAME_COUNT][AudioConfig::MFCC_COUNT],
    bool isVoiced
) {
    if (!enrolling_) return false;

    enrollElapsedSteps_++;
    stepsSinceLastCapture_++;

    if (enrollElapsedSteps_ > kWarmupSteps && isVoiced) {
        if (positivePhase_) {
            if (stepsSinceLastCapture_ >= kPosMinSpacingSteps && posCaptured_ < kEnrollPosTarget) {
                if (extractNormalizedTemplate(features, posBuffer_[posCaptured_])) {
                    posCaptured_++;
                    stepsSinceLastCapture_ = 0;
                    announceEnrollProgress();
                }
            }
        } else {
            if (stepsSinceLastCapture_ >= kNegMinSpacingSteps && negCaptured_ < kEnrollNegTarget) {
                int8_t liveWin[AudioConfig::FEATURE_FRAME_COUNT][kNumCepstra];
                normalizeWindow(features, liveWin);
                // Score negative speech using the exact same top-2 blended score over the
                // selected kTemplatesPerWord templates that live detect() uses.
                float minD = 1e9f;
                float secondD = 1e9f;
                for (size_t p = 0; p < kTemplatesPerWord; p++) {
                    const float d = subsequenceDtwDistance(posBuffer_[p], liveWin, 22);
                    if (d < minD) {
                        secondD = minD;
                        minD = d;
                    } else if (d < secondD) {
                        secondD = d;
                    }
                }
                negDistances_[negCaptured_] = 0.65f * minD + 0.35f * secondD;
                negCaptured_++;
                stepsSinceLastCapture_ = 0;
                announceEnrollProgress();
            }
        }
    }

    const bool phaseComplete = positivePhase_ ? (posCaptured_ >= kEnrollPosTarget)
                                              : (negCaptured_ >= kEnrollNegTarget);
    const bool phaseTimedOut = (enrollElapsedSteps_ >= kMaxStepsPerPhase);

    if (!phaseComplete && phaseTimedOut) {
        failEnrollment(positivePhase_ ? "timeout_word_samples" : "timeout_normal_speech");
        return false;
    }

    if (phaseComplete) {
        if (positivePhase_) {
            // Select the 4 most mutually-consistent positive templates before Phase 2 so
            // negative-speech calibration scores against the exact final template set.
            float avgPairDist[kEnrollPosTarget] = {};
            for (size_t i = 0; i < kEnrollPosTarget; i++) {
                float sum = 0.0f;
                for (size_t j = 0; j < kEnrollPosTarget; j++) {
                    if (i != j) sum += templatePairDistance(posBuffer_[i], posBuffer_[j]);
                }
                avgPairDist[i] = sum / static_cast<float>(kEnrollPosTarget - 1);
            }

            size_t order[kEnrollPosTarget];
            for (size_t i = 0; i < kEnrollPosTarget; i++) order[i] = i;
            std::sort(order, order + kEnrollPosTarget, [&](size_t a, size_t b) {
                return avgPairDist[a] < avgPairDist[b];
            });

            int8_t kept[kTemplatesPerWord][kTemplateFrames][kNumCepstra];
            for (size_t k = 0; k < kTemplatesPerWord; k++) {
                memcpy(kept[k], posBuffer_[order[k]], sizeof(kept[k]));
            }
            for (size_t k = 0; k < kTemplatesPerWord; k++) {
                memcpy(posBuffer_[k], kept[k], sizeof(kept[k]));
            }
            enrollPosRefDist_ = avgPairDist[order[1]];

            positivePhase_ = false;
            enrollElapsedSteps_ = 0;
            stepsSinceLastCapture_ = kNegMinSpacingSteps;
            announceEnrollProgress();
            return false;
        }

        // Phase 2 finished: calibrate threshold between intra-word and negative-speech scores
        const float posRefDist = enrollPosRefDist_;
        float sortedNeg[kEnrollNegTarget];
        memcpy(sortedNeg, negDistances_, sizeof(sortedNeg));
        std::sort(sortedNeg, sortedNeg + kEnrollNegTarget);
        const float negLowDist = sortedNeg[1];  // ~25th percentile negative score

        float threshold = kDefaultThreshold;
        if (negLowDist > posRefDist + 0.04f) {
            threshold = posRefDist + 0.45f * (negLowDist - posRefDist);
        } else {
            // Keep threshold near the midpoint rather than collapsing below intra-word distance
            threshold = 0.5f * (posRefDist + negLowDist);
        }
        threshold = clampf(threshold, kMinThreshold, kMaxThreshold);

        WordSlot& slot = slots_[enrollSlot_];
        slot = {};
        slot.active = true;
        slot.enabled = true;
        strncpy(slot.word, enrollWord_, sizeof(slot.word) - 1);
        slot.threshold = threshold;
        slot.templateCount = kTemplatesPerWord;
        for (size_t k = 0; k < kTemplatesPerWord; k++) {
            memcpy(slot.templates[k], posBuffer_[k], sizeof(slot.templates[k]));
        }

        cooldowns_[enrollSlot_] = kCooldownSteps;
        slotDirty_[enrollSlot_] = true;
        dirty_ = true;
        enrolling_ = false;
        lastFailed_ = false;
        lastFailReason_ = "";

        const bool saved = saveSlot(enrollSlot_);
        if (saved) {
            bool anyDirty = false;
            for (size_t s = 0; s < kMaxWords; s++) {
                if (slotDirty_[s]) anyDirty = true;
            }
            dirty_ = anyDirty;
        }

        if (Serial && Serial.availableForWrite() >= 180) {
            Serial.printf(
                "@JSON {\"type\":\"cw_done\",\"slot\":%zu,\"word\":\"%s\",\"threshold\":%.3f,"
                "\"pos_dist\":%.3f,\"neg_dist\":%.3f,\"saved\":%s}\n",
                enrollSlot_,
                slot.word,
                slot.threshold,
                posRefDist,
                negLowDist,
                saved ? "true" : "false"
            );
        }
        return true;
    }

    return false;
}

CustomDetectResult CustomFillerDetector::detect(
    const float features[AudioConfig::FEATURE_FRAME_COUNT][AudioConfig::MFCC_COUNT],
    bool isVoiced
) {
    CustomDetectResult res{};
    for (size_t s = 0; s < kMaxWords; s++) {
        if (cooldowns_[s] > 0) cooldowns_[s]--;
    }

    if (enrolling_ || !isVoiced || activeCount() == 0) {
        return res;
    }

    int8_t liveWin[AudioConfig::FEATURE_FRAME_COUNT][kNumCepstra];
    normalizeWindow(features, liveWin);

    float bestRatio = 10.0f;
    int bestSlot = -1;
    float bestDist = 10.0f;

    for (size_t s = 0; s < kMaxWords; s++) {
        const WordSlot& slot = slots_[s];
        if (!slot.active || !slot.enabled || cooldowns_[s] > 0 || slot.templateCount == 0) {
            continue;
        }

        float minD = 1e9f;
        float secondD = 1e9f;
        for (size_t k = 0; k < slot.templateCount; k++) {
            const float d = subsequenceDtwDistance(slot.templates[k], liveWin, 22);
            if (d < minD) {
                secondD = minD;
                minD = d;
            } else if (d < secondD) {
                secondD = d;
            }
        }

        // Blend best + second-best template distance to suppress single-template fluke matches
        const float scoreDist = (slot.templateCount >= 2) ? (0.65f * minD + 0.35f * secondD) : minD;
        if (scoreDist <= slot.threshold) {
            const float ratio = scoreDist / fmaxf(slot.threshold, 1e-4f);
            if (ratio < bestRatio) {
                bestRatio = ratio;
                bestSlot = static_cast<int>(s);
                bestDist = scoreDist;
            }
        }
    }

    if (bestSlot >= 0) {
        WordSlot& win = slots_[bestSlot];
        win.hitCount++;
        cooldowns_[bestSlot] = kCooldownSteps;

        res.detected = true;
        res.slot = static_cast<size_t>(bestSlot);
        strncpy(res.word, win.word, sizeof(res.word) - 1);
        res.distance = bestDist;
        // Convert distance ratio (<= 1.0) into an intuitive 0.55..0.99 confidence score
        res.confidence = clampf(1.0f - 0.45f * bestRatio, 0.55f, 0.99f);
    }
    return res;
}

bool CustomFillerDetector::refineThreshold(size_t slot, bool wasFalsePositive) {
    if (slot >= kMaxWords || !slots_[slot].active) return false;
    WordSlot& w = slots_[slot];
    if (wasFalsePositive) {
        w.falseAlarmCount++;
        w.threshold = clampf(w.threshold * 0.94f, kMinThreshold, kMaxThreshold);
    } else {
        w.threshold = clampf(w.threshold * 1.05f, kMinThreshold, kMaxThreshold);
    }
    slotDirty_[slot] = true;
    dirty_ = true;
    if (Serial && Serial.availableForWrite() >= 140) {
        Serial.printf(
            "@JSON {\"type\":\"cw_refined\",\"slot\":%zu,\"word\":\"%s\",\"fp\":%s,\"threshold\":%.3f}\n",
            slot,
            w.word,
            wasFalsePositive ? "true" : "false",
            w.threshold
        );
    }
    return true;
}

bool CustomFillerDetector::setSlotEnabled(size_t slot, bool enabled) {
    if (slot >= kMaxWords || !slots_[slot].active) return false;
    slots_[slot].enabled = enabled;
    slotDirty_[slot] = true;
    dirty_ = true;
    saveSlot(slot);
    return true;
}

bool CustomFillerDetector::deleteSlot(size_t slot) {
    if (slot >= kMaxWords || !slots_[slot].active) return false;
    slots_[slot] = {};
    cooldowns_[slot] = 0;
    slotDirty_[slot] = true;
    saveSlot(slot);
    return true;
}

void CustomFillerDetector::resetProfile() {
    cancelEnrollment();
    for (size_t s = 0; s < kMaxWords; s++) {
        slots_[s] = {};
        cooldowns_[s] = 0;
        slotDirty_[s] = true;
        saveSlot(s);
    }
    dirty_ = false;
}

size_t CustomFillerDetector::activeCount() const {
    size_t n = 0;
    for (size_t s = 0; s < kMaxWords; s++) {
        if (slots_[s].active) n++;
    }
    return n;
}

CustomFillerSlotInfo CustomFillerDetector::slotInfo(size_t slot) const {
    CustomFillerSlotInfo info{};
    if (slot >= kMaxWords) return info;
    const WordSlot& s = slots_[slot];
    info.active = s.active;
    info.enabled = s.enabled;
    strncpy(info.word, s.word, sizeof(info.word) - 1);
    info.threshold = s.threshold;
    info.hitCount = s.hitCount;
    info.falseAlarmCount = s.falseAlarmCount;
    return info;
}
