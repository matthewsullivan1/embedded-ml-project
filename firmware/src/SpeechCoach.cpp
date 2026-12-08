#include "SpeechCoach.h"

#include <Arduino.h>
#include <cmath>
#include <cstring>

namespace {
float clampf(float v, float lo, float hi) {
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}
}  // namespace

void SpeechCoach::reset() {
    memset(history_, 0, sizeof(history_));
    writeIdx_ = 0;
    count_ = 0;
    hasSpoken_ = false;
    silenceStreakSec_ = 0.0f;
    pauseCountedThisStreak_ = false;
    fillerCooldownSteps_ = 0;
    fillerStreak_ = 0;
    earlyWarnCooldownSteps_ = 0;
    highRiskStreak_ = 0;
    prevFillerSoftProb_ = 0.0f;
    smoothedRisk_ = 0.0f;
    smoothedExpress_ = 55.0f;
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
    float preFillerProb,
    bool hasPreFillerHead,
    float stepSec,
    bool observationMode,
    bool suppressFillerEvent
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

    // Combined filler confidence catches split "uh" + "um" frames.
    // Require clear margin over speech plus either 2 consecutive sustained frames OR very
    // high isolated filler confidence so ordinary vowels/nasals in running speech do not
    // falsely fire "uh"/"um". When a custom filler word matched this window, suppress CNN
    // uh/um firing so words like "matlab" are not miscounted as "um"/"uh".
    const float combinedFiller = probs[2] + probs[3];
    const bool fillerBeatsSpeech =
        (probs[0] < 0.35f) && (combinedFiller >= probs[1] + kFillerSpeechMargin);
    const bool softFillerFrame =
        !suppressFillerEvent && fillerBeatsSpeech && (
            (combinedFiller >= kCombinedFillerThresh) ||
            (bestIdx == 2 && probs[2] >= kUhSoloThresh) ||
            (bestIdx == 3 && probs[3] >= kUmSoloThresh)
        );
    const bool instantFillerFrame =
        !suppressFillerEvent &&
        (probs[0] < 0.10f) &&
        (probs[1] <= kInstantMaxSpeechProb) && (
            (bestIdx == 2 && probs[2] >= kUhInstantThresh) ||
            (bestIdx == 3 && probs[3] >= kUmInstantThresh)
        );

    if (suppressFillerEvent) {
        fillerStreak_ = 0;
    } else if (softFillerFrame) {
        if (fillerStreak_ < 255) {
            fillerStreak_++;
        }
    } else {
        fillerStreak_ = 0;
    }

    const bool isFullFiller = !suppressFillerEvent && (instantFillerFrame || (fillerStreak_ >= 2));

    uint8_t displayLabel = bestIdx;
    float displayConf = conf;
    if (isFullFiller) {
        displayLabel = (probs[2] >= probs[3]) ? 2 : 3;
        displayConf = fmaxf(probs[displayLabel], combinedFiller);
    } else if (bestIdx >= 2) {
        // Unconfirmed 1-step or low-margin filler blip stays shown as speech
        displayLabel = 1;
        displayConf = probs[1];
    }

    const bool isVoiced = (probs[0] < 0.45f);
    if (isVoiced) {
        hasSpoken_ = true;
    }

    // 1. Track awkward pauses (>= 2.0s) ONLY after the speaker has actually started talking
    bool pauseEvent = false;
    if (hasSpoken_ && bestIdx == 0 && conf >= kSilenceThresh) {
        silenceStreakSec_ = (silenceStreakSec_ == 0.0f) ? 1.0f : (silenceStreakSec_ + stepSec);
        if (silenceStreakSec_ >= kPauseAlertSec && !pauseCountedThisStreak_) {
            pauseEvent = true;
            pauseCountedThisStreak_ = true;
        }
    } else {
        silenceStreakSec_ = 0.0f;
        pauseCountedThisStreak_ = false;
    }

    // 2. De-duplicate filler events (~1.2s cooldown prevents counting one filler twice,
    //    and suppresses trailing uh/um blips right after a custom filler word match)
    if (fillerCooldownSteps_ > 0) {
        fillerCooldownSteps_--;
    }
    bool uhEvent = false;
    bool umEvent = false;
    if (suppressFillerEvent) {
        if (fillerCooldownSteps_ < kFillerCooldownSteps) {
            fillerCooldownSteps_ = kFillerCooldownSteps;
        }
    } else if (isFullFiller && fillerCooldownSteps_ == 0) {
        uhEvent = (displayLabel == 2);
        umEvent = (displayLabel == 3);
        fillerCooldownSteps_ = kFillerCooldownSteps;
    }

    // 3. Speaker's recent baseline spectral flux during steady speech (past 60s)
    float speechFluxSum = 0.0f;
    size_t steadySpeechCount = 0;
    for (size_t i = 0; i < count_; i++) {
        if (history_[i].steadySpeech) {
            speechFluxSum += history_[i].flux;
            steadySpeechCount++;
        }
    }
    const float baselineFlux =
        (steadySpeechCount >= 5) ? (speechFluxSum / static_cast<float>(steadySpeechCount)) : 22.0f;

    // 4. Smoothed Pre-filler Early Hesitation Risk (0.0 .. 1.0)
    //    Uses the trained multi-task neural-network pre_filler head directly when present,
    //    falling back to acoustic cues only if an older 2-output model is loaded.
    const float fillerSlope = fmaxf(0.0f, combinedFiller - prevFillerSoftProb_);
    prevFillerSoftProb_ = combinedFiller;

    float instantRisk = 0.0f;
    if (!isFullFiller && isVoiced) {
        if (hasPreFillerHead) {
            instantRisk = clampf(preFillerProb, 0.0f, 1.0f);
        } else {
            const float softSignal = clampf((combinedFiller - 0.10f) / 0.45f, 0.0f, 1.0f);
            const float slopeSignal = clampf(fillerSlope / 0.22f, 0.0f, 1.0f);
            const float fluxRatio = flux / fmaxf(baselineFlux, 1.0f);
            const float stretchSignal = clampf((0.78f - fluxRatio) / 0.45f, 0.0f, 1.0f);

            bool recentMicroPause = false;
            const size_t lookback = (count_ < 4) ? count_ : 4;
            for (size_t k = 1; k <= lookback; k++) {
                const size_t idx = (writeIdx_ + kWindowSteps - k) % kWindowSteps;
                if (history_[idx].label == 0) {
                    recentMicroPause = true;
                    break;
                }
            }
            const float microPauseBoost = recentMicroPause ? 0.18f : 0.0f;
            instantRisk = clampf(
                0.45f * softSignal + 0.22f * slopeSignal + 0.25f * stretchSignal + microPauseBoost,
                0.0f,
                1.0f
            );
        }
    }

    // Smooth over ~3-4 seconds (tau ~ 1.6s at 0.24s step) so coaching cues respond to
    // persistent hesitation trends rather than noisy single-frame spikes.
    if (isVoiced && !isFullFiller) {
        smoothedRisk_ = 0.84f * smoothedRisk_ + 0.16f * instantRisk;
    } else if (!isVoiced) {
        smoothedRisk_ *= 0.90f;
    }

    if (!isFullFiller && isVoiced && smoothedRisk_ >= kEarlyWarnThresh) {
        if (highRiskStreak_ < 255) {
            highRiskStreak_++;
        }
    } else {
        highRiskStreak_ = 0;
    }

    if (earlyWarnCooldownSteps_ > 0) {
        earlyWarnCooldownSteps_--;
    }
    bool earlyWarnEvent = false;
    if (!observationMode &&
        !isFullFiller &&
        highRiskStreak_ >= kEarlyWarnPersistSteps &&
        earlyWarnCooldownSteps_ == 0) {
        earlyWarnEvent = true;
        earlyWarnCooldownSteps_ = kEarlyWarnCooldownSteps;  // ~12s cooldown
        highRiskStreak_ = 0;
    }

    // 5. Append step to the 60-second rolling ring buffer
    StepRecord rec{};
    rec.steadySpeech = (displayLabel == 1 && probs[1] >= 0.65f);
    rec.label = displayLabel;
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
    size_t pureSpeechSteps = 0;
    float eSum = 0.0f;
    float eSqSum = 0.0f;
    float pureFluxSum = 0.0f;

    for (size_t i = 0; i < count_; i++) {
        const StepRecord& r = history_[i];
        if (r.uhEvent) uh60++;
        if (r.umEvent) um60++;
        if (r.pauseEvent) pauses60++;
        if (r.earlyWarnEvent) warns60++;

        if (r.label != 0) {
            voicedSteps++;
        }
        // Only measure loudness/pitch expressiveness inside pure steady speech (no silence-edge drops!)
        if (r.steadySpeech) {
            pureSpeechSteps++;
            eSum += r.energy;
            eSqSum += r.energy * r.energy;
            pureFluxSum += r.flux;
        }
    }

    const float windowSec = static_cast<float>(count_) * stepSec;
    const float normMinutes = fmaxf(windowSec / 60.0f, 15.0f / 60.0f);
    const float fillersPerMin = static_cast<float>(uh60 + um60) / normMinutes;
    const float pausesPerMin = static_cast<float>(pauses60) / normMinutes;

    // Expressiveness (0..100): compares loudness variation (stdE) & articulation (flux) during speech
    if (pureSpeechSteps >= 6) {
        const float meanE = eSum / static_cast<float>(pureSpeechSteps);
        const float varE = fmaxf(0.0f, (eSqSum / static_cast<float>(pureSpeechSteps)) - meanE * meanE);
        const float stdE = sqrtf(varE);
        const float avgFlux = pureFluxSum / static_cast<float>(pureSpeechSteps);

        // Flat monotone robot: stdE ~ 5-15, avgFlux ~ 12-18
        // Lively expressive speaker: stdE ~ 35-70, avgFlux ~ 28-45
        const float energyScore = clampf((stdE - 8.0f) / 45.0f, 0.0f, 1.0f) * 55.0f;
        const float fluxScore = clampf((avgFlux - 14.0f) / 24.0f, 0.0f, 1.0f) * 45.0f;
        const float rawExpress = clampf(energyScore + fluxScore, 0.0f, 100.0f);
        smoothedExpress_ = 0.80f * smoothedExpress_ + 0.20f * rawExpress;
    }

    // Overall Fluency Rating (0..100): stays at 100 ("READY") until the user starts talking
    float fluency = 100.0f;
    const char* deliveryTag = "READY";

    if (voicedSteps >= 4) {
        fluency -= fminf(45.0f, fillersPerMin * 4.5f);
        fluency -= fminf(25.0f, pausesPerMin * 5.0f);
        if (pureSpeechSteps >= 8 && smoothedExpress_ < 40.0f) {
            fluency -= (40.0f - smoothedExpress_) * 0.45f;
        }
        fluency -= fminf(10.0f, static_cast<float>(warns60) * 1.2f);
        fluency = clampf(fluency, 0.0f, 100.0f);

        if (fillersPerMin >= 8.0f || pausesPerMin >= 4.0f) {
            deliveryTag = "HESITANT";
        } else if (pureSpeechSteps >= 8 && smoothedExpress_ < 36.0f) {
            deliveryTag = "MONOTONE";
        } else if (pureSpeechSteps >= 8 && smoothedExpress_ >= 65.0f && fillersPerMin <= 3.0f) {
            deliveryTag = "EXPRESSIVE";
        } else {
            deliveryTag = "STEADY";
        }
    }

    CoachSnapshot snap{};
    snap.labelIdx = displayLabel;
    snap.confidence = displayConf;
    snap.energyC0 = energy;
    snap.spectralFlux = flux;
    snap.rawPreFillerProb = clampf(preFillerProb, 0.0f, 1.0f);
    snap.hesitationRisk = smoothedRisk_;
    snap.earlyWarning = earlyWarnEvent;
    snap.newFillerEvent = (uhEvent || umEvent);
    snap.ongoingFiller = isFullFiller;
    snap.uncertainFillerFrame = (softFillerFrame && !isFullFiller);
    snap.isVoiced = isVoiced;
    snap.fillerStreak = fillerStreak_;
    snap.longPauseActive = (hasSpoken_ && bestIdx == 0 && silenceStreakSec_ >= kPauseAlertSec);
    snap.silenceStreakSec = silenceStreakSec_;
    snap.windowSeconds = windowSec;
    snap.uhEvents60s = uh60;
    snap.umEvents60s = um60;
    snap.awkwardPauses60s = pauses60;
    snap.earlyWarnings60s = warns60;
    snap.fillersPerMin = fillersPerMin;
    snap.expressivenessScore = smoothedExpress_;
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
    Serial.println("Commands: [c] calibrate voice | [r] reset voice | [s] report | [x] reset stats");
    Serial.println("================================================================\n");
}
