#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>

#include "Arduino.h"
#include "CorrectionHistory.h"
#include "CustomFillerDetector.h"
#include "OutcomeMatcher.h"
#include "PersonalAdapter.h"
#include "PersonalPredictor.h"
#include "Preferences.h"
#include "SpeechCoach.h"

namespace {

void makeUnitVector(float out[ModelRunner::kEmbeddingDim], size_t hotIdx, float extraIdxVal = 0.0f, size_t extraIdx = 0) {
    memset(out, 0, sizeof(float) * ModelRunner::kEmbeddingDim);
    out[hotIdx % ModelRunner::kEmbeddingDim] = 1.0f;
    if (extraIdxVal != 0.0f) {
        out[extraIdx % ModelRunner::kEmbeddingDim] += extraIdxVal;
    }
}

void runFullValidCalibration(PersonalAdapter& adapter, uint32_t seedOffset = 0) {
    adapter.startCalibration();
    assert(adapter.isCalibrating());

    bool done = false;
    for (size_t c = 0; c < PersonalAdapter::kNumClasses; c++) {
        // Warmup steps
        float emb[ModelRunner::kEmbeddingDim];
        makeUnitVector(emb, c * 8 + seedOffset);
        float probs[ModelRunner::kNumClasses] = {0.05f, 0.05f, 0.05f, 0.05f};
        probs[c] = 0.85f;
        for (size_t w = 0; w < PersonalAdapter::kWarmupStepsPerClass; w++) {
            assert(!adapter.feedCalibrationStep(emb, probs));
        }

        // Feed distinct spaced valid samples clustered around the speaker's class direction
        size_t sampleIdx = 0;
        for (size_t step = 0; step < 30 && adapter.isCalibrating() && adapter.calibrationClassIndex() == c; step++) {
            makeUnitVector(emb, c * 8 + seedOffset, 0.25f, c * 8 + 1 + (sampleIdx % 6));
            // Simulate a base model that confuses class 2 ("uh") with class 1 ("speech")
            float feedProbs[ModelRunner::kNumClasses] = {0.05f, 0.05f, 0.05f, 0.05f};
            if (c == 0) {
                feedProbs[0] = 0.85f;
            } else if (c == 2) {
                feedProbs[1] = 0.70f;
                feedProbs[2] = 0.20f;
            } else {
                feedProbs[c] = 0.85f;
            }
            HostTestStub::advanceMillis(240);
            done = adapter.feedCalibrationStep(emb, feedProbs);
            sampleIdx++;
        }
    }
    assert(done);
    assert(!adapter.isCalibrating());
    assert(adapter.isCalibrated());
    assert(!adapter.lastCalibrationFailed());
}

void testZeroResidualsPreserveBaseProbs() {
    Preferences::clearAll();
    PersonalAdapter adapter;
    adapter.begin("u_zero", 0x11111111u);

    float emb[ModelRunner::kEmbeddingDim];
    makeUnitVector(emb, 3);
    const float base[4] = {0.10f, 0.60f, 0.20f, 0.10f};
    float out[4] = {};

    adapter.adapt(base, emb, out);
    for (size_t c = 0; c < 4; c++) {
        assert(fabsf(out[c] - base[c]) < 1e-5f);
    }
}

void testCalibrationGatingAndFailurePreservation() {
    Preferences::clearAll();
    const uint32_t fp = 0x22222222u;
    PersonalAdapter adapter;
    adapter.begin("u_cal", fp);

    // 1. Complete a valid calibration first
    runFullValidCalibration(adapter);
    assert(adapter.isCalibrated());

    float uhEmb[ModelRunner::kEmbeddingDim];
    makeUnitVector(uhEmb, 2 * 8, 0.25f, 2 * 8 + 2);
    const float confusedBase[4] = {0.05f, 0.70f, 0.20f, 0.05f};
    float beforeFailProbs[4] = {};
    adapter.adapt(confusedBase, uhEmb, beforeFailProbs);
    // Calibration should have corrected the confused "uh" embedding above base 0.20
    assert(beforeFailProbs[2] > 0.50f);

    // 2. Start a second calibration and feed ONLY voiced frames during silence step (class 0) -> must reject & timeout!
    adapter.startCalibration();
    assert(adapter.isCalibrating());
    const float voicedProbs[4] = {0.05f, 0.85f, 0.05f, 0.05f};
    for (size_t s = 0; s < PersonalAdapter::kMaxStepsPerClass + 5 && adapter.isCalibrating(); s++) {
        assert(!adapter.feedCalibrationStep(uhEmb, voicedProbs));
    }
    assert(!adapter.isCalibrating());
    assert(adapter.lastCalibrationFailed());
    // Existing valid profile MUST be preserved intact!
    assert(adapter.isCalibrated());

    float afterFailProbs[4] = {};
    adapter.adapt(confusedBase, uhEmb, afterFailProbs);
    for (size_t c = 0; c < 4; c++) {
        assert(fabsf(afterFailProbs[c] - beforeFailProbs[c]) < 1e-6f);
    }

    // 3. Cancel calibration midway -> existing profile still preserved
    adapter.startCalibration();
    assert(adapter.isCalibrating());
    adapter.cancelCalibration();
    assert(!adapter.isCalibrating());
    assert(adapter.isCalibrated());
    adapter.adapt(confusedBase, uhEmb, afterFailProbs);
    for (size_t c = 0; c < 4; c++) {
        assert(fabsf(afterFailProbs[c] - beforeFailProbs[c]) < 1e-6f);
    }

    // 4. Reject NaN inputs during calibration
    adapter.startCalibration();
    float nanEmb[ModelRunner::kEmbeddingDim];
    makeUnitVector(nanEmb, 0);
    nanEmb[5] = std::numeric_limits<float>::quiet_NaN();
    const float silentProbs[4] = {0.90f, 0.05f, 0.03f, 0.02f};
    for (size_t s = 0; s < PersonalAdapter::kWarmupStepsPerClass + 10; s++) {
        assert(!adapter.feedCalibrationStep(nanEmb, silentProbs));
    }
    assert(adapter.status().captured == 0);
    adapter.cancelCalibration();
}

void testContinualCorrectionAndNoReset() {
    Preferences::clearAll();
    const uint32_t fp = 0x33333333u;
    PersonalAdapter adapter;
    adapter.begin("u_cont", fp);

    float embA[ModelRunner::kEmbeddingDim];
    float embB[ModelRunner::kEmbeddingDim];
    makeUnitVector(embA, 10);
    makeUnitVector(embB, 25);

    const float baseA[4] = {0.05f, 0.70f, 0.20f, 0.05f};  // Missed "uh" (true = 2)
    const float baseB[4] = {0.05f, 0.20f, 0.05f, 0.70f};  // False "um" (true = 1)

    // Reject invalid inputs and out-of-range labels
    float nanEmb[ModelRunner::kEmbeddingDim];
    makeUnitVector(nanEmb, 1);
    nanEmb[0] = std::numeric_limits<float>::quiet_NaN();
    assert(!adapter.learnFromCorrection(nanEmb, baseA, 2));
    assert(!adapter.learnFromCorrection(embA, baseA, 4));
    assert(!adapter.isCalibrated());
    assert(adapter.correctionCount() == 0);

    // Apply valid correction for sample A (true label = 2)
    float probsBefore[4] = {};
    adapter.adapt(baseA, embA, probsBefore);
    assert(adapter.learnFromCorrection(embA, baseA, 2, 0.05f, 0.0f, 3));
    assert(adapter.isCalibrated());
    assert(adapter.isDirty());
    assert(adapter.correctionCount() == 1);

    float probsAfterA[4] = {};
    adapter.adapt(baseA, embA, probsAfterA);
    assert(probsAfterA[2] > probsBefore[2]);

    // Apply second correction on orthogonal sample B (true label = 1) -> must NOT reset A's learned weights!
    float probsBBefore[4] = {};
    adapter.adapt(baseB, embB, probsBBefore);
    assert(adapter.learnFromCorrection(embB, baseB, 1, 0.05f, 0.0f, 3));
    assert(adapter.correctionCount() == 2);

    float probsBAfter[4] = {};
    float probsAStill[4] = {};
    adapter.adapt(baseB, embB, probsBAfter);
    adapter.adapt(baseA, embA, probsAStill);
    assert(probsBAfter[1] > probsBBefore[1]);
    assert(probsAStill[2] > probsBefore[2]);  // Prior learned behavior retained!

    // Persist dirty weights and reload
    assert(adapter.saveIfDirty());
    assert(!adapter.isDirty());

    PersonalAdapter reloaded;
    reloaded.begin("u_cont", fp);
    assert(reloaded.isCalibrated());
    assert(reloaded.correctionCount() == 2);
    float probsReloaded[4] = {};
    reloaded.adapt(baseA, embA, probsReloaded);
    assert(fabsf(probsReloaded[2] - probsAStill[2]) < 1e-6f);

    // Incompatible model fingerprint MUST be rejected safely
    PersonalAdapter wrongModel;
    wrongModel.begin("u_cont", fp + 1u);
    assert(!wrongModel.isCalibrated());
    assert(wrongModel.correctionCount() == 0);
}

void testCorrectionHistoryValidation() {
    Preferences::clearAll();
    const uint32_t fp = 0x44444444u;
    PersonalAdapter adapter;
    adapter.begin("user1", fp);

    CorrectionHistory history;
    float emb[ModelRunner::kEmbeddingDim];
    makeUnitVector(emb, 5);
    const float base[4] = {0.05f, 0.65f, 0.25f, 0.05f};

    const uint32_t id1 = history.recordEvent(1000, emb, base, 1, false, "user1", fp);
    assert(id1 == 1);

    // Wrong profile rejected
    assert(!history.applyCorrection(id1, 2, "user2", fp, adapter));
    // Wrong model fingerprint rejected
    assert(!history.applyCorrection(id1, 2, "user1", fp + 99u, adapter));
    // Out-of-range class rejected
    assert(!history.applyCorrection(id1, 9, "user1", fp, adapter));
    // Valid correction succeeds
    assert(history.applyCorrection(id1, 2, "user1", fp, adapter));
    assert(adapter.correctionCount() == 1);
    // Duplicate correction on same eventId MUST be rejected
    assert(!history.applyCorrection(id1, 2, "user1", fp, adapter));
    assert(adapter.correctionCount() == 1);

    // Fill past ring capacity so id1 expires -> stale ID rejected
    for (size_t i = 0; i < CorrectionHistory::kMaxEvents + 2; i++) {
        history.recordEvent(2000 + static_cast<uint32_t>(i * 240), emb, base, 1, false, "user1", fp);
    }
    assert(history.findById(id1) == nullptr);
    assert(!history.applyCorrection(id1, 2, "user1", fp, adapter));
}

void testPersonalPredictorDirectionAndPersistence() {
    Preferences::clearAll();
    const uint32_t fp = 0x55555555u;
    PersonalPredictor pred;
    assert(!pred.loadProfile("user1", fp));  // None saved yet

    float emb[ModelRunner::kEmbeddingDim];
    makeUnitVector(emb, 7);
    const float baseRisk = 0.35f;

    // Zero residual weights reproduce base risk within tolerance
    const float pInit = pred.predict(emb, baseRisk);
    assert(fabsf(pInit - baseRisk) < 1e-5f);

    // Invalid inputs rejected
    float nanEmb[ModelRunner::kEmbeddingDim];
    makeUnitVector(nanEmb, 7);
    nanEmb[3] = std::numeric_limits<float>::quiet_NaN();
    assert(!pred.learn(nanEmb, baseRisk, true));
    assert(!pred.learn(emb, std::numeric_limits<float>::quiet_NaN(), true));
    assert(!pred.learn(emb, 1.5f, true));
    assert(pred.updateCount() == 0);

    // Positive example increases score (with L2 = 0 per unit test spec)
    assert(pred.learn(emb, baseRisk, true, 0.05f, 0.0f));
    const float pAfterPos = pred.predict(emb, baseRisk);
    assert(pAfterPos > pInit);

    // Negative example decreases score
    assert(pred.learn(emb, baseRisk, false, 0.05f, 0.0f));
    const float pAfterNeg = pred.predict(emb, baseRisk);
    assert(pAfterNeg < pAfterPos);

    // Save and reload across simulated reboot
    assert(pred.saveProfile());
    PersonalPredictor reloaded;
    assert(reloaded.loadProfile("user1", fp));
    assert(reloaded.updateCount() == 2);
    assert(fabsf(reloaded.predict(emb, baseRisk) - pAfterNeg) < 1e-6f);

    // Profile isolation: user2 must not see user1's weights
    PersonalPredictor user2;
    assert(!user2.loadProfile("user2", fp));
    assert(fabsf(user2.predict(emb, baseRisk) - baseRisk) < 1e-5f);

    // Incompatible model fingerprint must be rejected
    PersonalPredictor badFp;
    assert(!badFp.loadProfile("user1", fp + 1u));
    assert(fabsf(badFp.predict(emb, baseRisk) - baseRisk) < 1e-5f);

    // Explicit reset clears only user1
    assert(user2.learn(emb, baseRisk, true, 0.05f, 0.0f));
    assert(user2.saveProfile());
    reloaded.reset();
    PersonalPredictor user1AfterReset;
    assert(!user1AfterReset.loadProfile("user1", fp));
    PersonalPredictor user2StillSaved;
    assert(user2StillSaved.loadProfile("user2", fp));
    assert(user2StillSaved.updateCount() == 1);

    // Failed NVS write must report false and keep dirty flag set
    Preferences::failWrites(true);
    assert(user2StillSaved.learn(emb, baseRisk, true, 0.02f, 0.0f));
    assert(!user2StillSaved.saveProfile());
    assert(user2StillSaved.isDirty());
    Preferences::failWrites(false);
    assert(user2StillSaved.saveProfile());
    assert(!user2StillSaved.isDirty());
}

void testOutcomeMatcherCausalityDedupAndSafeguards() {
    Preferences::clearAll();
    const uint32_t fp = 0x66666666u;
    PersonalPredictor pred;
    pred.loadProfile("user1", fp);

    // 1000 ms horizon, 480 ms grace period, 240 ms min enqueue spacing
    OutcomeMatcher matcher(1000, 480, 240);
    float emb[ModelRunner::kEmbeddingDim];
    makeUnitVector(emb, 12);

    // 1. Ongoing filler or silence must NOT be enqueued
    assert(!matcher.enqueueForecast(1000, emb, 0.4f, 0.4f, true, true, "user1", fp));
    assert(!matcher.enqueueForecast(1000, emb, 0.4f, 0.4f, false, false, "user1", fp));
    assert(matcher.pendingCount() == 0);

    // 2. Enqueue two overlapping forecasts at t=1000 (horizon (1000, 2000]) and t=1400 (horizon (1400, 2400])
    assert(matcher.enqueueForecast(1000, emb, 0.3f, 0.3f, false, true, "user1", fp));
    assert(matcher.enqueueForecast(1400, emb, 0.3f, 0.3f, false, true, "user1", fp));
    assert(matcher.pendingCount() == 2);

    // Event BEFORE or AT forecast timestamp (t=1000) must be rejected
    assert(!matcher.recordFillerOnset(900, 1));
    assert(!matcher.recordFillerOnset(1000, 1));

    // Event AFTER horizon (t=2500) must be rejected
    assert(!matcher.recordFillerOnset(2500, 2));

    // Valid event at t=1600 (eventId=10) falls in BOTH horizons -> matches earliest (t=1000) ONLY
    // and invalidates the overlapping forecast (t=1400) so it cannot falsely train as negative!
    assert(matcher.recordFillerOnset(1600, 10));
    // Duplicate call with same eventId=10 must do nothing
    assert(!matcher.recordFillerOnset(1600, 10));

    // No update BEFORE horizon + grace expires (t=1000 -> resolves at 1000+1000+480 = 2480)
    assert(matcher.resolveExpired(2479, pred, "user1", fp) == 0);
    assert(pred.updateCount() == 0);

    // At t=2480, t=1000 resolves as positive (1 update); t=1400 not yet expired
    assert(matcher.resolveExpired(2480, pred, "user1", fp) == 1);
    assert(pred.updateCount() == 1);
    assert(matcher.stats().acceptedPositives == 1);
    assert(matcher.stats().acceptedNegatives == 0);

    // At t=2900, overlapping t=1400 expires -> MUST be skipped, NOT trained as negative!
    assert(matcher.resolveExpired(2900, pred, "user1", fp) == 0);
    assert(pred.updateCount() == 1);
    assert(matcher.stats().acceptedNegatives == 0);
    assert(matcher.stats().skippedInvalid >= 1);

    // 3. Valid negative example: voiced speech observed inside horizon, no filler onset
    const float pBeforeNeg = pred.predict(emb, 0.3f);
    assert(matcher.enqueueForecast(4000, emb, 0.3f, pBeforeNeg, false, true, "user1", fp));
    matcher.recordVoiceActivity(4500, true);
    assert(matcher.resolveExpired(5480, pred, "user1", fp) == 1);
    assert(matcher.stats().acceptedNegatives == 1);
    assert(pred.predict(emb, 0.3f) < pBeforeNeg);

    // 4. Silence-only horizon MUST be skipped (not labeled negative)
    assert(matcher.enqueueForecast(7000, emb, 0.3f, 0.3f, false, true, "user1", fp));
    assert(matcher.resolveExpired(8480, pred, "user1", fp) == 0);
    assert(matcher.stats().skippedSilence == 1);

    // 5. Audio gap MUST invalidate active forecasts
    assert(matcher.enqueueForecast(10000, emb, 0.3f, 0.3f, false, true, "user1", fp));
    matcher.recordVoiceActivity(10400, true);
    matcher.recordAudioGap();
    assert(matcher.resolveExpired(11480, pred, "user1", fp) == 0);
    assert(matcher.stats().skippedGap == 1);

    // 6. Coaching intervention MUST invalidate active forecasts
    assert(matcher.enqueueForecast(13000, emb, 0.3f, 0.3f, false, true, "user1", fp));
    matcher.recordVoiceActivity(13400, true);
    matcher.recordIntervention();
    assert(matcher.resolveExpired(14480, pred, "user1", fp) == 0);
    assert(matcher.stats().skippedIntervention == 1);

    // 7. Profile mismatch on resolve MUST skip safely
    assert(matcher.enqueueForecast(16000, emb, 0.3f, 0.3f, false, true, "user1", fp));
    matcher.recordVoiceActivity(16400, true);
    assert(matcher.resolveExpired(17480, pred, "user2", fp) == 0);
    assert(pred.updateCount() == 2);
}

void testObservationModeSuppressesCues() {
    SpeechCoach coach;
    coach.reset();
    float dummyFeatures[AudioConfig::FEATURE_FRAME_COUNT][AudioConfig::MFCC_COUNT] = {};
    const float speechProbs[4] = {0.02f, 0.90f, 0.04f, 0.04f};

    // In observation mode, high pre-filler risk must NEVER emit earlyWarning cues
    for (int i = 0; i < 40; i++) {
        const CoachSnapshot snap = coach.update(dummyFeatures, speechProbs, 0.95f, true, 0.24f, true);
        assert(!snap.earlyWarning);
    }

    // In live coaching mode, persistent high risk emits a cue and then enforces 10-15s cooldown
    coach.reset();
    int warnings = 0;
    for (int i = 0; i < 30; i++) {
        const CoachSnapshot snap = coach.update(dummyFeatures, speechProbs, 0.95f, true, 0.24f, false);
        if (snap.earlyWarning) {
            warnings++;
        }
    }
    assert(warnings == 1);  // 30 steps = 7.2s < 12s cooldown -> at most 1 cue
}

void makeSyntheticWordWindow(
    float out[AudioConfig::FEATURE_FRAME_COUNT][AudioConfig::MFCC_COUNT],
    size_t startFrame,
    size_t lenFrames,
    float freqA,
    float freqB,
    float phaseShift = 0.0f
) {
    memset(out, 0, sizeof(float) * AudioConfig::FEATURE_FRAME_COUNT * AudioConfig::MFCC_COUNT);
    for (size_t t = 0; t < AudioConfig::FEATURE_FRAME_COUNT; t++) {
        out[t][0] = -12.0f;  // background silence C0
        for (size_t c = 1; c < AudioConfig::MFCC_COUNT; c++) {
            out[t][c] = 0.05f * sinf(static_cast<float>(t + c));
        }
    }
    for (size_t k = 0; k < lenFrames && (startFrame + k) < AudioConfig::FEATURE_FRAME_COUNT; k++) {
        const size_t t = startFrame + k;
        const float u = static_cast<float>(k) / static_cast<float>(lenFrames - 1);
        out[t][0] = 2.0f + 4.0f * sinf(3.14159f * u);  // voiced C0 bump
        for (size_t c = 1; c < AudioConfig::MFCC_COUNT; c++) {
            const float cf = static_cast<float>(c);
            out[t][c] = 3.0f * sinf(freqA * u * 6.28318f + cf * 0.5f + phaseShift) +
                        1.5f * cosf(freqB * u * 6.28318f - cf * 0.3f);
        }
    }
}

void testCustomFillerEnrollmentDetectionAndPersistence() {
    Preferences::clearAll();
    CustomFillerDetector det;
    det.begin("user1");
    assert(det.activeCount() == 0);

    // Reject too-short / empty word names
    assert(!det.startEnrollment("a"));
    assert(!det.startEnrollment("   "));

    // Start enrollment for Nepali filler "ani"
    assert(det.startEnrollment("Ani"));
    assert(det.isEnrolling());

    float wordWin[AudioConfig::FEATURE_FRAME_COUNT][AudioConfig::MFCC_COUNT];
    float negWin[AudioConfig::FEATURE_FRAME_COUNT][AudioConfig::MFCC_COUNT];

    // Phase 1: warmup + 5 spaced positive repetitions of "ani" (slight timing/phase variation)
    for (size_t w = 0; w < CustomFillerDetector::kWarmupSteps; w++) {
        makeSyntheticWordWindow(wordWin, 15, 18, 1.0f, 2.0f);
        assert(!det.feedEnrollmentStep(wordWin, true));
    }
    for (size_t rep = 0; rep < CustomFillerDetector::kEnrollPosTarget; rep++) {
        for (size_t gap = 0; gap < CustomFillerDetector::kPosMinSpacingSteps; gap++) {
            makeSyntheticWordWindow(wordWin, 14 + (rep % 3), 16 + (rep % 4), 1.0f, 2.0f, 0.05f * static_cast<float>(rep));
            assert(!det.feedEnrollmentStep(wordWin, true));
        }
    }
    assert(det.isEnrolling());
    assert(!det.enrollStatus().positivePhase);

    // Phase 2: warmup + 6 spaced negative normal-speech windows (different spectral contour)
    for (size_t w = 0; w < CustomFillerDetector::kWarmupSteps; w++) {
        makeSyntheticWordWindow(negWin, 10, 26, 3.7f, 0.4f);
        assert(!det.feedEnrollmentStep(negWin, true));
    }
    bool enrolled = false;
    for (size_t rep = 0; rep < CustomFillerDetector::kEnrollNegTarget && !enrolled; rep++) {
        for (size_t gap = 0; gap < CustomFillerDetector::kNegMinSpacingSteps && !enrolled; gap++) {
            makeSyntheticWordWindow(negWin, 8 + rep, 24, 3.5f + 0.3f * static_cast<float>(rep), 0.5f, 1.2f * static_cast<float>(rep));
            enrolled = det.feedEnrollmentStep(negWin, true);
        }
    }
    assert(enrolled);
    assert(!det.isEnrolling());
    assert(det.activeCount() == 1);
    const CustomFillerSlotInfo info = det.slotInfo(0);
    assert(info.active && info.enabled);
    assert(strcmp(info.word, "ani") == 0);

    // Wait out initial post-enrollment cooldown
    for (size_t k = 0; k < CustomFillerDetector::kCooldownSteps; k++) {
        det.detect(negWin, false);
    }

    // Normal speech should NOT trigger "ani"
    makeSyntheticWordWindow(negWin, 18, 22, 4.1f, 0.3f, 2.1f);
    const CustomDetectResult negRes = det.detect(negWin, true);
    assert(!negRes.detected);

    // Saying "ani" shifted into the trailing half of the window MUST detect "ani"
    makeSyntheticWordWindow(wordWin, 24, 18, 1.0f, 2.0f, 0.08f);
    const CustomDetectResult posRes = det.detect(wordWin, true);
    assert(posRes.detected);
    assert(strcmp(posRes.word, "ani") == 0);
    assert(posRes.confidence >= 0.55f);

    // Immediate next frame must be suppressed by dedup cooldown
    const CustomDetectResult dupRes = det.detect(wordWin, true);
    assert(!dupRes.detected);

    // False-positive refinement tightens threshold
    const float thrBefore = det.slotInfo(0).threshold;
    assert(det.refineThreshold(0, true));
    assert(det.slotInfo(0).threshold <= thrBefore);
    assert(det.saveIfDirty());

    // Reload across simulated reboot and verify user2 isolation
    CustomFillerDetector reloaded;
    reloaded.begin("user1");
    assert(reloaded.activeCount() == 1);
    assert(strcmp(reloaded.slotInfo(0).word, "ani") == 0);

    CustomFillerDetector user2;
    user2.begin("user2");
    assert(user2.activeCount() == 0);

    // Disable and delete slot cleanly
    assert(reloaded.setSlotEnabled(0, false));
    assert(!reloaded.slotInfo(0).enabled);
    assert(reloaded.deleteSlot(0));
    assert(reloaded.activeCount() == 0);
}

void makeTwoSyllableStopWord(
    float out[AudioConfig::FEATURE_FRAME_COUNT][AudioConfig::MFCC_COUNT],
    size_t startFrame,
    size_t syl1Len,
    size_t stopDipLen,
    size_t syl2Len,
    float phaseShift = 0.0f
) {
    memset(out, 0, sizeof(float) * AudioConfig::FEATURE_FRAME_COUNT * AudioConfig::MFCC_COUNT);
    for (size_t t = 0; t < AudioConfig::FEATURE_FRAME_COUNT; t++) {
        out[t][0] = -12.0f;
        for (size_t c = 1; c < AudioConfig::MFCC_COUNT; c++) {
            out[t][c] = 0.05f * sinf(static_cast<float>(t + c));
        }
    }
    const size_t total = syl1Len + stopDipLen + syl2Len;
    for (size_t k = 0; k < total && (startFrame + k) < AudioConfig::FEATURE_FRAME_COUNT; k++) {
        const size_t t = startFrame + k;
        const float u = static_cast<float>(k) / static_cast<float>(total - 1);
        if (k < syl1Len) {
            const float u1 = static_cast<float>(k) / static_cast<float>(syl1Len);
            out[t][0] = 2.0f + 4.0f * sinf(3.14159f * u1);  // "ma-"
        } else if (k < syl1Len + stopDipLen) {
            out[t][0] = -11.0f;  // voiceless stop closure "/t/"
        } else {
            const float u2 = static_cast<float>(k - syl1Len - stopDipLen) / static_cast<float>(syl2Len);
            out[t][0] = 2.5f + 4.5f * sinf(3.14159f * u2);  // "-lab"
        }
        for (size_t c = 1; c < AudioConfig::MFCC_COUNT; c++) {
            const float cf = static_cast<float>(c);
            out[t][c] = 3.0f * sinf(1.4f * u * 6.28318f + cf * 0.65f + phaseShift) +
                        1.8f * cosf(2.6f * u * 6.28318f - cf * 0.45f);
        }
    }
}

void testMultiSyllableStopWordAndSpeechCoachFalseAlarmGates() {
    // 1. Multi-syllable word with a 4-frame mid-word stop consonant dip ("ma-t-lab")
    Preferences::clearAll();
    CustomFillerDetector det;
    det.begin("user1");
    assert(det.startEnrollment("matlab"));

    float matlabWin[AudioConfig::FEATURE_FRAME_COUNT][AudioConfig::MFCC_COUNT];
    float negWin[AudioConfig::FEATURE_FRAME_COUNT][AudioConfig::MFCC_COUNT];

    for (size_t w = 0; w < CustomFillerDetector::kWarmupSteps; w++) {
        makeTwoSyllableStopWord(matlabWin, 10, 8, 3, 9);
        assert(!det.feedEnrollmentStep(matlabWin, true));
    }
    for (size_t rep = 0; rep < CustomFillerDetector::kEnrollPosTarget; rep++) {
        for (size_t gap = 0; gap < CustomFillerDetector::kPosMinSpacingSteps; gap++) {
            makeTwoSyllableStopWord(
                matlabWin,
                10 + (rep % 3),
                7 + (rep % 2),
                3 + (rep % 2),  // 3..4 frame voiceless stop dip
                9 + (rep % 2),
                0.04f * static_cast<float>(rep)
            );
            assert(!det.feedEnrollmentStep(matlabWin, true));
        }
    }
    assert(!det.enrollStatus().positivePhase);

    for (size_t w = 0; w < CustomFillerDetector::kWarmupSteps; w++) {
        makeSyntheticWordWindow(negWin, 8, 28, 3.9f, 0.5f);
        assert(!det.feedEnrollmentStep(negWin, true));
    }
    bool enrolled = false;
    for (size_t rep = 0; rep < CustomFillerDetector::kEnrollNegTarget && !enrolled; rep++) {
        for (size_t gap = 0; gap < CustomFillerDetector::kNegMinSpacingSteps && !enrolled; gap++) {
            makeSyntheticWordWindow(negWin, 6 + rep, 26, 3.6f + 0.35f * static_cast<float>(rep), 0.7f, 0.9f * static_cast<float>(rep));
            enrolled = det.feedEnrollmentStep(negWin, true);
        }
    }
    assert(enrolled);
    const CustomFillerSlotInfo info = det.slotInfo(0);
    assert(strcmp(info.word, "matlab") == 0);
    assert(info.threshold >= CustomFillerDetector::kMinThreshold);

    for (size_t k = 0; k < CustomFillerDetector::kCooldownSteps; k++) {
        det.detect(negWin, false);
    }

    // Slightly slower "ma-t-lab" must still be detected cleanly
    makeTwoSyllableStopWord(matlabWin, 18, 9, 4, 11, 0.06f);
    const CustomDetectResult pos = det.detect(matlabWin, true);
    assert(pos.detected);
    assert(strcmp(pos.word, "matlab") == 0);

    // Normal unrelated speech must NOT trigger "matlab"
    for (size_t k = 0; k < CustomFillerDetector::kCooldownSteps; k++) {
        det.detect(negWin, false);
    }
    makeSyntheticWordWindow(negWin, 16, 24, 4.2f, 0.4f, 1.7f);
    assert(!det.detect(negWin, true).detected);

    // 2. SpeechCoach must reject single-frame transient blips and low-margin uh/um frames
    SpeechCoach coach;
    coach.reset();
    float dummy[AudioConfig::FEATURE_FRAME_COUNT][AudioConfig::MFCC_COUNT] = {};
    const float speech[4] = {0.02f, 0.92f, 0.03f, 0.03f};
    const float lowMarginUh[4] = {0.02f, 0.42f, 0.52f, 0.04f};
    const float singleBlipUh[4] = {0.02f, 0.14f, 0.80f, 0.04f};
    const float sustainedUh[4] = {0.02f, 0.12f, 0.82f, 0.04f};

    // Low-margin uh frames repeated must NOT fire filler events
    for (int i = 0; i < 4; i++) {
        const CoachSnapshot s = coach.update(dummy, lowMarginUh, 0.1f, true, 0.24f, false);
        assert(!s.newFillerEvent);
        assert(s.labelIdx == 1);
    }

    // Single-step 80% uh blip followed by speech must NOT fire filler event
    const CoachSnapshot blip = coach.update(dummy, singleBlipUh, 0.1f, true, 0.24f, false);
    assert(!blip.newFillerEvent);
    const CoachSnapshot back = coach.update(dummy, speech, 0.1f, true, 0.24f, false);
    assert(!back.newFillerEvent);

    // Two consecutive confident uh frames MUST fire exactly 1 uh event
    const CoachSnapshot s1 = coach.update(dummy, sustainedUh, 0.1f, true, 0.24f, false);
    assert(!s1.newFillerEvent);
    const CoachSnapshot s2 = coach.update(dummy, sustainedUh, 0.1f, true, 0.24f, false);
    assert(s2.newFillerEvent);
    assert(s2.labelIdx == 2);
    assert(s2.uhEvents60s == 1);

    // Custom-word suppression must prevent CNN uh/um firing on that frame and trailing step
    coach.reset();
    const CoachSnapshot sup1 = coach.update(dummy, sustainedUh, 0.1f, true, 0.24f, false, true);
    assert(!sup1.newFillerEvent);
    const CoachSnapshot sup2 = coach.update(dummy, sustainedUh, 0.1f, true, 0.24f, false, false);
    assert(!sup2.newFillerEvent);
    const CoachSnapshot sup3 = coach.update(dummy, sustainedUh, 0.1f, true, 0.24f, false, false);
    assert(!sup3.newFillerEvent);  // still inside custom-word cooldown

    // A custom word ("ani") may only override the CNN when the CNN leans speech; a real um stays um
    const float realUm[4] = {0.03f, 0.20f, 0.10f, 0.67f};
    assert(!SpeechCoach::customOverridesCnn(realUm));
    assert(!SpeechCoach::customOverridesCnn(sustainedUh));
    assert(SpeechCoach::customOverridesCnn(speech));
}

}  // namespace

int main() {
    testZeroResidualsPreserveBaseProbs();
    testCalibrationGatingAndFailurePreservation();
    testContinualCorrectionAndNoReset();
    testCorrectionHistoryValidation();
    testPersonalPredictorDirectionAndPersistence();
    testOutcomeMatcherCausalityDedupAndSafeguards();
    testObservationModeSuppressesCues();
    testCustomFillerEnrollmentDetectionAndPersistence();
    testMultiSyllableStopWordAndSpeechCoachFalseAlarmGates();
    std::printf("ALL SELF-LEARNING UNIT TESTS PASSED\n");
    return 0;
}
