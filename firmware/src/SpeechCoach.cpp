#include "SpeechCoach.h"

#include <Arduino.h>
#include <cmath>
#include <cstring>

void SpeechCoach::reset() {
    memset(history_, 0, sizeof(history_));
    writeIdx_ = 0;
    count_ = 0;
    silenceStreakSec_ = 0.0f;
    pauseCountedThisStreak_ = false;
    fillerCooldownSteps_ = 0;
    earlyWarnCooldownSteps_ = 0;
    prevFillerSoftProb_ = 0.0f;
}

void SpeechCoach::extractAcoustics(
    const float features[AudioConfig::FEATURE_FRAME_COUNT][AudioConfig::MFCC_COUNT],
    float& outEnergy,
    float& outFlux
) {
    // Inspect the newest 12 frames (~240 ms) at the end of the chronological 50-frame window
    constexpr size_t kStart = AudioConfig::FEATURE_FRAME_COUNT - 12;
    float energySum = 0.0f;
    float fluxSum = 0.0f;

    for (size_t t = kStart; t < AudioConfig::FEATURE_FRAME_COUNT; t++) {
        energySum += features[t][0];  // C0 tracks log loudness
        if (t > kStart) {
            float diffSq = 0.0f;
            for (size_t c = 1; c < AudioConfig::MFCC_COUNT; c++) {
                const float d = features[t][c] - features[t - 1][c];
                diffSq += d * d;
            }
            fluxSum += sqrtf(diffSq);
        }
    }

    outEnergy = energySum / 12.0f;
    outFlux = fluxSum / 11.0f;
}

CoachSnapshot SpeechCoach::update(
    const float features[AudioConfig::FEATURE_FRAME_COUNT][AudioConfig::MFCC_COUNT],
    const float probs[ModelRunner::kNumClasses],
    float stepSec
) {
    float energy = 0.0f;
    float flux = 0.0f;
    extractAcoustics(features, energy, flux);

    uint8_t bestIdx = 0;
    for (uint8_t i = 1; i < ModelRunner::kNumClasses; i++) {
        if (probs[i] > probs[bestIdx]) {
            bestIdx = i;
        }
    }
    const float conf = probs[bestIdx];

    // 1. Track silence streak and rising-edge awkward pauses (>= 2.0s)
    bool pauseEvent = false;
    if (bestIdx == 0 && conf >= kFillerThreshold) {
        silenceStreakSec_ = (silenceStreakSec_ == 0.0f) ? 1.0f : (silenceStreakSec_ + stepSec);
        if (silenceStreakSec_ >= kPauseAlertSec && !pauseCountedThisStreak_) {
            pauseEvent = true;
            pauseCountedThisStreak_ = true;
        }
    } else {
        silenceStreakSec_ = 0.0f;
        pauseCountedThisStreak_ = false;
    }

    // 2. De-duplicate filler events (cooldown of 3 steps ~ 0.72s prevents counting 1 "um" four times)
    if (fillerCooldownSteps_ > 0) {
        fillerCooldownSteps_--;
    }
    bool uhEvent = false;
    bool umEvent = false;
    if ((bestIdx == 2 || bestIdx == 3) && conf >= kFillerThreshold && fillerCooldownSteps_ == 0) {
        uhEvent = (bestIdx == 2);
        umEvent = (bestIdx == 3);
        fillerCooldownSteps_ = 3;
    }

    // 3. Compute speaker's recent baseline spectral flux during normal speech (past 60s)
    float speechFluxSum = 0.0f;
    size_t speechFrames = 0;
    for (size_t i = 0; i < count_; i++) {
        if (history_[i].label == 1) {
            speechFluxSum += history_[i].flux;
            speechFrames++;
        }
    }
    const float baselineFlux = (speechFrames >= 5) ? (speechFluxSum / static_cast<float>(speechFrames)) : 12.0f;

    // 4. Pre-filler Early Hesitation Risk (0.0 .. 1.0)
    // Combines 3 precursors right before a speaker blurts out "uh"/"um":
    //   (a) soft filler probability rising into the 0.15..0.64 gray zone
    //   (b) vowel stretching (voiced audio with flux well below speaker's normal speech flux)
    //   (c) micro-pause stall (recent brief silence followed by restarting speech)
    const float fillerSoftProb = probs[2] + probs[3];
    const float fillerSlope = fmaxf(0.0f, fillerSoftProb - prevFillerSoftProb_);
    prevFillerSoftProb_ = fillerSoftProb;

    float risk = 0.0f;
    const bool isFullFiller = ((bestIdx == 2 || bestIdx == 3) && conf >= kFillerThreshold);
    const bool isVoiced = (probs[0] < 0.45f);

    if (!isFullFiller && isVoiced) {
        // Precursor A: soft filler probability & upward slope
        const float softSignal = fminf(1.0f, fillerSoftProb / 0.55f);
        const float slopeSignal = fminf(1.0f, fillerSlope / 0.25f);

        // Precursor B: vowel stretching (steady/flat MFCC spectrum while speaking)
        const float fluxRatio = flux / fmaxf(baselineFlux, 1.0f);
        const float stretchSignal = (fluxRatio < 0.75f) ? fminf(1.0f, (0.75f - fluxRatio) / 0.45f) : 0.0f;

        // Precursor C: recent micro-pause in last 5 steps (~1.2s)
        bool recentMicroPause = false;
        const size_t lookback = (count_ < 5) ? count_ : 5;
        for (size_t k = 1; k <= lookback; k++) {
            const size_t idx = (writeIdx_ + kWindowSteps - k) % kWindowSteps;
            if (history_[idx].label == 0) {
                recentMicroPause = true;
                break;
            }
        }
        const float microPauseBoost = recentMicroPause ? 0.20f : 0.0f;

        risk = 0.45f * softSignal + 0.25f * slopeSignal + 0.25f * stretchSignal + microPauseBoost;
        risk = fminf(1.0f, fmaxf(0.0f, risk));
    }

    if (earlyWarnCooldownSteps_ > 0) {
        earlyWarnCooldownSteps_--;
    }
    bool earlyWarnEvent = false;
    if (!isFullFiller && risk >= kEarlyWarnThreshold && earlyWarnCooldownSteps_ == 0) {
        earlyWarnEvent = true;
        earlyWarnCooldownSteps_ = 5;  // ~1.2s cooldown
    }

    // 5. Append step to the 60-second rolling ring buffer
    StepRecord rec{};
    memcpy(rec.probs, probs, sizeof(rec.probs));
    rec.label = bestIdx;
    rec.energy = energy;
    rec.flux = flux;
    rec.uhEvent = uhEvent;
    rec.umEvent = umEvent;
    rec.pauseEvent = pauseEvent;
    rec.earlyWarnEvent = earlyWarnEvent;

    history_[writeIdx_] = rec;
    writeIdx_ = (writeIdx_ + 1) % kWindowSteps;
    if (count_ < kWindowSteps) {
        count_++;
    }

    // 6. Aggregate 60-second speaking metrics & live 0-100 Fluency Score
    uint16_t uh60 = 0;
    uint16_t um60 = 0;
    uint16_t pauses60 = 0;
    uint16_t warns60 = 0;
    size_t voicedSteps = 0;
    float eSum = 0.0f;
    float eSqSum = 0.0f;
    float voicedFluxSum = 0.0f;

    for (size_t i = 0; i < count_; i++) {
        const StepRecord& r = history_[i];
        if (r.uhEvent) uh60++;
        if (r.umEvent) um60++;
        if (r.pauseEvent) pauses60++;
        if (r.earlyWarnEvent) warns60++;

        if (r.label != 0) {
            voicedSteps++;
            eSum += r.energy;
            eSqSum += r.energy * r.energy;
            voicedFluxSum += r.flux;
        }
    }

    const float windowSec = static_cast<float>(count_) * stepSec;
    const float normMinutes = fmaxf(windowSec / 60.0f, 10.0f / 60.0f);
    const float fillersPerMin = static_cast<float>(uh60 + um60) / normMinutes;
    const float pausesPerMin = static_cast<float>(pauses60) / normMinutes;

    // Expressiveness (0..100): measures loudness dynamics + spectral articulation during voiced speech
    float expressiveness = 50.0f;
    if (voicedSteps >= 5) {
        const float meanE = eSum / static_cast<float>(voicedSteps);
        const float varE = fmaxf(0.0f, (eSqSum / static_cast<float>(voicedSteps)) - meanE * meanE);
        const float stdE = sqrtf(varE);
        const float avgFlux = voicedFluxSum / static_cast<float>(voicedSteps);

        // Typical expressive speech has C0 std ~ 15..55 and MFCC flux ~ 10..26
        const float energyScore = fminf(1.0f, stdE / 40.0f) * 50.0f;
        const float fluxScore = fminf(1.0f, avgFlux / 22.0f) * 50.0f;
        expressiveness = fminf(100.0f, energyScore + fluxScore);
    }

    // Overall Fluency Rating (0..100)
    float fluency = 100.0f;
    fluency -= fminf(45.0f, fillersPerMin * 4.5f);      // ~10 fillers/min = -45 pts
    fluency -= fminf(25.0f, pausesPerMin * 5.0f);       // ~5 awkward pauses/min = -25 pts
    if (voicedSteps >= 10 && expressiveness < 45.0f) {
        fluency -= (45.0f - expressiveness) * 0.45f;    // monotone penalty
    }
    fluency -= fminf(10.0f, static_cast<float>(warns60) * 1.2f);
    fluency = fminf(100.0f, fmaxf(0.0f, fluency));

    const char* deliveryTag = "STEADY";
    const float voicedRatio = static_cast<float>(voicedSteps) / static_cast<float>(count_ > 0 ? count_ : 1);
    if (voicedRatio < 0.15f) {
        deliveryTag = "QUIET";
    } else if (fillersPerMin >= 8.0f || pausesPerMin >= 4.0f) {
        deliveryTag = "HESITANT";
    } else if (expressiveness < 38.0f) {
        deliveryTag = "MONOTONE";
    } else if (expressiveness >= 68.0f && fillersPerMin <= 3.0f) {
        deliveryTag = "EXPRESSIVE";
    }

    CoachSnapshot snap{};
    snap.labelIdx = bestIdx;
    snap.confidence = conf;
    snap.energyC0 = energy;
    snap.spectralFlux = flux;
    snap.hesitationRisk = risk;
    snap.earlyWarning = earlyWarnEvent;
    snap.newFillerEvent = (uhEvent || umEvent);
    snap.longPauseActive = (bestIdx == 0 && silenceStreakSec_ >= kPauseAlertSec);
    snap.silenceStreakSec = silenceStreakSec_;
    snap.windowSeconds = windowSec;
    snap.uhEvents60s = uh60;
    snap.umEvents60s = um60;
    snap.awkwardPauses60s = pauses60;
    snap.earlyWarnings60s = warns60;
    snap.fillersPerMin = fillersPerMin;
    snap.expressivenessScore = expressiveness;
    snap.fluencyScore = fluency;
    snap.deliveryTag = deliveryTag;
    return snap;
}

void SpeechCoach::printReport(const CoachSnapshot& snap) const {
    Serial.println("\n================ 1-MINUTE SPEAKING COACH REPORT ================");
    Serial.printf(
        "Window: %.0fs | Fluency Rating: %.0f / 100 | Style: %s\n",
        snap.windowSeconds,
        snap.fluencyScore,
        snap.deliveryTag
    );
    Serial.printf(
        "Fillers (last 60s): %u ('uh': %u, 'um': %u) | Rate: %.1f / min\n",
        static_cast<unsigned>(snap.uhEvents60s + snap.umEvents60s),
        static_cast<unsigned>(snap.uhEvents60s),
        static_cast<unsigned>(snap.umEvents60s),
        snap.fillersPerMin
    );
    Serial.printf(
        "Awkward pauses (>=2s): %u | Early hesitation warnings: %u | Expressiveness: %.0f / 100\n",
        static_cast<unsigned>(snap.awkwardPauses60s),
        static_cast<unsigned>(snap.earlyWarnings60s),
        snap.expressivenessScore
    );
    Serial.println("Commands: [c] calibrate voice (16s) | [r] reset voice | [s] report | [x] reset stats");
    Serial.println("================================================================\n");
}
