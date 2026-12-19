#include <Arduino.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <esp_heap_caps.h>

#include "AudioConfig.h"
#include "CoachingEngine.h"
#include "CoachingGate.h"
#include "CoachScore.h"
#include "CorrectionHistory.h"
#include "CustomFillerDetector.h"
#include "FeatureExtractor.h"
#include "HapticConfig.h"
#include "HapticFeedback.h"
#include "Microphone.h"
#include "ModelRunner.h"
#include "OutcomeMatcher.h"
#include "PersonalAdapter.h"
#include "PersonalPredictor.h"
#include "SpeechCoach.h"
#include "SpeechMetrics.h"
#include "SpeechRateModelRunner.h"
#include "WifiDashboard.h"

Microphone microphone;
FeatureExtractor featureExtractor;
SpeechMetrics speechMetrics;
CoachingEngine coachingEngine;
ModelRunner modelRunner;
SpeechRateModelRunner speechRateModelRunner;
PersonalAdapter personalAdapter;
PersonalPredictor personalPredictor;
OutcomeMatcher outcomeMatcher;
CorrectionHistory correctionHistory;
CustomFillerDetector customFiller;
SpeechCoach speechCoach;
WifiDashboard wifiDashboard;
HapticFeedback haptic;

using AudioConfig::SAMPLE_RATE;
using AudioConfig::HOP_SIZE;
using AudioConfig::MFCC_COUNT;
using AudioConfig::FEATURE_FRAME_COUNT;

// Read in 20 ms chunks (HOP_SIZE = 320 samples) so the 90 ms I2S DMA buffer never fills up
constexpr size_t kReadChunkSize = HOP_SIZE;
constexpr uint32_t kHopMs = (HOP_SIZE * 1000UL) / SAMPLE_RATE;  // 20 ms

// Run inference every 12 chunks (~240 ms) on Core 0 so Core 1 never drops audio DMA
constexpr size_t kInferenceStepFrames = 12;
constexpr uint32_t kInferenceStepMs = kInferenceStepFrames * kHopMs;  // 240 ms

// Periodically flush dirty learned weights (never on every inference frame)
constexpr uint32_t kPeriodicFlushMs = 30000;
// Sample one normal-speech candidate into CorrectionHistory every ~2s so missed fillers can be corrected
constexpr uint32_t kSpeechSampleIntervalMs = 2000;
// Minimum spacing between automatic haptic/LED cues in live coaching mode
constexpr uint32_t kHapticCooldownMs = 3000;

int16_t samples[kReadChunkSize];
int16_t dcBlockedSamples[kReadChunkSize];
float inferenceInput[FEATURE_FRAME_COUNT][MFCC_COUNT];
volatile bool inferenceBusy = false;
volatile uint32_t g_audioClockMs = 0;
volatile uint32_t g_snapshotAudioEndMs = 0;
volatile bool g_audioGapOccurred = false;
TaskHandle_t inferenceTaskHandle = nullptr;
size_t chunksSinceInference = 0;
float dcOffsetEstimate = 0.0f;
bool dcOffsetInitialized = false;

// Shared lightweight acoustic snapshot written on Core 1 and read on Core 0
volatile float g_liveLoudness = 0.0f;
volatile float g_noiseFloor = 0.0f;

static CoachSnapshot g_lastSnap{};
static bool g_hasSnap = false;
static const char* g_activeProfile = "user1";
// Boot into live coaching so the bubble-pop buzz works without a manual toggle; observe ('o') still mutes cues
static bool g_observationMode = false;  // cues still need a dashboard session lease (CoachingGate)
static uint32_t g_nextFillerEventId = 1;
static uint32_t g_lastSpeechSampleMs = 0;
static uint32_t g_lastScoreSampleMs = 0;
static uint32_t g_hapticCues = 0;
static uint32_t g_lastHapticMs = 0;
static CoachingGate g_coachingGate;
static CoachScore g_coachScore;  // Session score + posture-light decision (posture state from the laptop).

static bool coachingAllowed() {
    return g_coachingGate.allows(millis(), g_observationMode);
}

static const char* hapticModeName() {
    if (!haptic.isReady()) return "off";
    return HapticConfig::USE_LED_STUB ? "led" : "drv2605l";
}

static bool triggerHapticCue(HapticEffect effect, bool recordIntervention, bool force = false) {
    if (!coachingAllowed() || (!force && millis() - g_lastHapticMs < kHapticCooldownMs)) return false;
    if (force) haptic.stop();  // the bubble pop must land even over a running pulse
    if (!haptic.playEffect(effect)) {
        return false;
    }
    g_hapticCues++;
    g_lastHapticMs = millis();
    if (recordIntervention && !g_observationMode) {
        outcomeMatcher.recordIntervention();
    }
    return true;
}

static char g_serialLineBuf[128] = {};
static size_t g_serialLineLen = 0;

// Run from the inference task via serial command 'm', including during capture.
static void printMemoryStats() {
    constexpr uint32_t psramCaps = MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT;
    constexpr uint32_t intCaps = MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT;

    Serial.printf(
        "PSRAM | detected: %s | total: %zu | free: %zu | minimum: %zu | largest block: %zu bytes\n",
        psramFound() ? "YES" : "NO",
        heap_caps_get_total_size(psramCaps),
        heap_caps_get_free_size(psramCaps),
        heap_caps_get_minimum_free_size(psramCaps),
        heap_caps_get_largest_free_block(psramCaps)
    );
    Serial.printf(
        "RAM | internal free: %zu | KWS arena: %zu / %zu | speech rate arena: %zu / %zu | stack min free: %u bytes\n",
        heap_caps_get_free_size(intCaps),
        modelRunner.arenaUsedBytes(),
        ModelRunner::kTensorArenaSize,
        speechRateModelRunner.arenaUsedBytes(),
        SpeechRateModelRunner::kTensorArenaSize,
        static_cast<unsigned>(uxTaskGetStackHighWaterMark(nullptr))
    );
}

static bool parseJsonUintField(const char* json, const char* key, uint32_t& outVal) {
    if (!json || !key) return false;
    const char* pos = strstr(json, key);
    if (!pos) return false;
    pos = strchr(pos, ':');
    if (!pos) return false;
    pos++;
    while (*pos == ' ' || *pos == '\t') pos++;
    if (*pos < '0' || *pos > '9') return false;
    char* endPtr = nullptr;
    const unsigned long val = strtoul(pos, &endPtr, 10);
    if (endPtr == pos) return false;
    outVal = static_cast<uint32_t>(val);
    return true;
}

static bool parseJsonStringField(const char* json, const char* key, char* outBuf, size_t outSize) {
    if (!json || !key || !outBuf || outSize < 2) return false;
    const char* pos = strstr(json, key);
    if (!pos) return false;
    pos = strchr(pos, ':');
    if (!pos) return false;
    pos = strchr(pos, '"');
    if (!pos) return false;
    pos++;
    size_t len = 0;
    while (*pos && *pos != '"' && len + 1 < outSize) {
        if (*pos == '\\' && *(pos + 1)) pos++;
        outBuf[len++] = *pos++;
    }
    outBuf[len] = '\0';
    return len > 0;
}

static void announceCustomWords() {
    if (!Serial || Serial.availableForWrite() < 120) return;
    char buf[512];
    size_t pos = static_cast<size_t>(snprintf(
        buf, sizeof(buf), "@JSON {\"type\":\"cw_list\",\"profile\":\"%s\",\"words\":[", g_activeProfile
    ));
    bool first = true;
    for (size_t s = 0; s < CustomFillerDetector::kMaxWords; s++) {
        const CustomFillerSlotInfo info = customFiller.slotInfo(s);
        if (!info.active) continue;
        pos += static_cast<size_t>(snprintf(
            buf + pos,
            sizeof(buf) - pos,
            "%s{\"slot\":%zu,\"word\":\"%s\",\"enabled\":%s,\"thr\":%.3f,\"hits\":%lu,\"fp\":%lu}",
            first ? "" : ",",
            s,
            info.word,
            info.enabled ? "true" : "false",
            info.threshold,
            static_cast<unsigned long>(info.hitCount),
            static_cast<unsigned long>(info.falseAlarmCount)
        ));
        first = false;
    }
    snprintf(buf + pos, sizeof(buf) - pos, "]}\n");
    Serial.print(buf);
}

static bool handleCorrectionRequest(uint32_t eventId, uint8_t correctClass) {
    const bool ok = correctionHistory.applyCorrection(
        eventId,
        correctClass,
        g_activeProfile,
        modelRunner.modelFingerprint(),
        personalAdapter
    );
    if (Serial && Serial.availableForWrite() >= 120) {
        if (ok) {
            Serial.printf(
                "Correction applied: event #%lu -> class %u (%s) | profile=%s | total=%lu\n",
                static_cast<unsigned long>(eventId),
                static_cast<unsigned>(correctClass),
                ModelRunner::kClassNames[correctClass],
                g_activeProfile,
                static_cast<unsigned long>(personalAdapter.correctionCount())
            );
        } else {
            Serial.printf(
                "Correction rejected: event #%lu -> class %u (expired, duplicate, or wrong profile)\n",
                static_cast<unsigned long>(eventId),
                static_cast<unsigned>(correctClass)
            );
        }
    }
    return ok;
}

static void flushLearnedWeights(bool announce) {
    const bool adapterDirty = personalAdapter.isDirty();
    const bool predDirty = personalPredictor.isDirty();
    const bool cwDirty = customFiller.isDirty();
    const bool adapterOk = personalAdapter.saveIfDirty();
    const bool predOk = personalPredictor.saveIfDirty();
    const bool cwOk = customFiller.saveIfDirty();
    if (announce && Serial && Serial.availableForWrite() >= 140) {
        Serial.printf(
            "NVS checkpoint [%s]: adapter=%s (%s) | predictor=%s (%s) | custom=%s (%s)\n",
            g_activeProfile,
            adapterDirty ? "flushed" : "clean",
            adapterOk ? "ok" : "err",
            predDirty ? "flushed" : "clean",
            predOk ? "ok" : "err",
            cwDirty ? "flushed" : "clean",
            cwOk ? "ok" : "err"
        );
    }
}

static void switchSpeakerProfile(const char* profileId) {
    // Persist any dirty weights for the outgoing profile before switching
    flushLearnedWeights(false);

    // Clear pending forecasts and candidate event history so state never leaks across profiles
    outcomeMatcher.clearPending();
    correctionHistory.clear();

    g_activeProfile = profileId;
    coachingEngine.begin(profileId);
    personalAdapter.switchProfile(profileId);
    personalPredictor.loadProfile(profileId, modelRunner.modelFingerprint());
    customFiller.switchProfile(profileId);
    speechCoach.reset();
    g_coachScore.clear();
    g_lastScoreSampleMs = 0;
    g_hasSnap = false;
    g_lastSpeechSampleMs = 0;
    g_hapticCues = 0;
    g_lastHapticMs = 0;

    Serial.printf(
        "Switched active speaker profile to '%s' (pace: %s, SGD voice: %s, pred updates: %lu, custom words: %zu)\n",
        profileId,
        coachingEngine.hasBaseline() ? "saved" : "not set",
        personalAdapter.isCalibrated() ? "saved" : "general",
        static_cast<unsigned long>(personalPredictor.updateCount()),
        customFiller.activeCount()
    );
    announceCustomWords();
}

static void dispatchCommand(char cmd) {
    if (cmd == 'c' || cmd == 'C') {
        customFiller.cancelEnrollment();
        personalAdapter.startCalibration();
        wifiDashboard.updateCalibration(personalAdapter.status(), g_activeProfile);
    } else if (cmd == 'k' || cmd == 'K') {
        personalAdapter.cancelCalibration();
        customFiller.cancelEnrollment();
        wifiDashboard.updateCalibration(personalAdapter.status(), g_activeProfile);
    } else if (cmd == 'p' || cmd == 'P') {
        if (coachingEngine.startCalibration(millis())) {
            Serial.printf("CoachingEngine [%s]: calibrating 60s speaking pace baseline...\n", g_activeProfile);
        }
    } else if (cmd == '1') {
        switchSpeakerProfile("user1");
    } else if (cmd == '2') {
        switchSpeakerProfile("user2");
    } else if (cmd == '3') {
        switchSpeakerProfile("user3");
    } else if (cmd == 'r' || cmd == 'R') {
        personalAdapter.resetCalibration();
        personalPredictor.reset();
        customFiller.resetProfile();
        outcomeMatcher.reset();
        correctionHistory.clear();
        announceCustomWords();
    } else if (cmd == 'w' || cmd == 'W') {
        announceCustomWords();
    } else if (cmd == 'x' || cmd == 'X') {
        speechCoach.reset();
        g_hapticCues = 0;
        Serial.println("SpeechCoach: cleared 1-minute speaking stats.");
    } else if (cmd == 'o' || cmd == 'O') {
        g_observationMode = !g_observationMode;
        if (g_observationMode) haptic.stop();
        Serial.printf(
            "Mode switched: %s\n",
            g_observationMode ? "SILENT OBSERVATION (learning enabled, cues muted)"
                              : "LIVE COACHING (cues enabled)"
        );
    } else if (cmd == 'b' || cmd == 'B') {
        personalPredictor.setBiasOnly(!personalPredictor.isBiasOnly());
        Serial.printf(
            "PersonalPredictor [%s]: mode=%s\n",
            g_activeProfile,
            personalPredictor.isBiasOnly() ? "bias-only fallback" : "65-param residual"
        );
    } else if (cmd == 'f' || cmd == 'F') {
        flushLearnedWeights(true);
    } else if (cmd == 'm' || cmd == 'M') {
        printMemoryStats();
    } else if (cmd == 'h' || cmd == 'H') {
        triggerHapticCue(HapticEffect::SinglePulse, true);
    } else if (cmd == 'j' || cmd == 'J') {
        triggerHapticCue(HapticEffect::DoublePulse, true);
    } else if (cmd == 'v' || cmd == 'V') {
        triggerHapticCue(HapticEffect::PopBuzz, true, true);  // dashboard bubble pop (3 fillers)
    } else if ((cmd == 's' || cmd == 'S') && g_hasSnap) {
        speechCoach.printReport(g_lastSnap);
        const OutcomeStats& os = outcomeMatcher.stats();
        const PredictorStatus ps = personalPredictor.status();
        Serial.printf(
            "Self-learning [%s] | mode=%s | corrections=%lu | pred_updates=%lu (pos=%lu, neg=%lu, skip=%lu) | "
            "brier=%.4f (base=%.4f) | bias=%.3f | ||w||=%.3f | free_heap=%lu\n",
            g_activeProfile,
            g_observationMode ? "observe" : "coach",
            static_cast<unsigned long>(personalAdapter.correctionCount()),
            static_cast<unsigned long>(ps.updateCount),
            static_cast<unsigned long>(os.acceptedPositives),
            static_cast<unsigned long>(os.acceptedNegatives),
            static_cast<unsigned long>(os.totalSkipped()),
            os.meanPrequentialBrier(),
            os.meanBaseBrier(),
            ps.bias,
            ps.weightsL2Norm,
            static_cast<unsigned long>(ESP.getFreeHeap())
        );
    }
}

static void handleSerialLine(const char* line) {
    if (!line || !line[0]) {
        return;
    }
    if (line[1] == '\0') {
        dispatchCommand(line[0]);
        return;
    }

    // JSON commands: correction OR custom filler word actions
    if (line[0] == '{') {
        uint32_t posture = 0;
        if (parseJsonUintField(line, "posture", posture)) {
            if (posture <= 2) g_coachScore.setPosture(static_cast<CoachScore::Posture>(posture), millis());
            return;
        }
        uint32_t sessionActive = 0;
        if (parseJsonUintField(line, "coach_session", sessionActive)) {
            if (sessionActive <= 1) {
                g_coachingGate.updateSession(sessionActive == 1, millis());
                if (!coachingAllowed()) haptic.stop();
            }
            uint32_t ended = 0;
            if (parseJsonUintField(line, "coach_end", ended) && ended == 1) g_coachScore.end();
            return;
        }
        char cwAction[16] = {};
        if (parseJsonStringField(line, "cw_action", cwAction, sizeof(cwAction))) {
            if (strcmp(cwAction, "enroll") == 0) {
                char word[16] = {};
                if (parseJsonStringField(line, "word", word, sizeof(word))) {
                    personalAdapter.cancelCalibration();
                    if (!customFiller.startEnrollment(word)) {
                        Serial.printf(
                            "@JSON {\"type\":\"cw_failed\",\"word\":\"%s\",\"reason\":\"%s\"}\n",
                            word,
                            customFiller.enrollStatus().lastFailReason
                        );
                    }
                }
            } else if (strcmp(cwAction, "cancel") == 0) {
                customFiller.cancelEnrollment();
            } else if (strcmp(cwAction, "list") == 0) {
                announceCustomWords();
            } else if (strcmp(cwAction, "delete") == 0) {
                uint32_t slot = 99;
                if (parseJsonUintField(line, "slot", slot)) {
                    customFiller.deleteSlot(slot);
                    announceCustomWords();
                }
            } else if (strcmp(cwAction, "toggle") == 0) {
                uint32_t slot = 99;
                uint32_t enabled = 1;
                if (parseJsonUintField(line, "slot", slot) && parseJsonUintField(line, "enabled", enabled)) {
                    customFiller.setSlotEnabled(slot, enabled != 0);
                    announceCustomWords();
                }
            } else if (strcmp(cwAction, "fp") == 0) {
                uint32_t slot = 99;
                if (parseJsonUintField(line, "slot", slot)) {
                    customFiller.refineThreshold(slot, true);
                    announceCustomWords();
                }
            } else if (strcmp(cwAction, "missed") == 0) {
                uint32_t slot = 99;
                if (parseJsonUintField(line, "slot", slot)) {
                    customFiller.refineThreshold(slot, false);
                    announceCustomWords();
                }
            }
            return;
        }
        uint32_t eventId = 0;
        uint32_t correctClass = 255;
        if (parseJsonUintField(line, "event_id", eventId) &&
            parseJsonUintField(line, "correct_class", correctClass) &&
            correctClass < ModelRunner::kNumClasses) {
            handleCorrectionRequest(eventId, static_cast<uint8_t>(correctClass));
        }
        return;
    }

    // Plain text serial commands: "label <event_id> <class_idx>" or "correct <event_id> <class_idx>"
    unsigned long eventId = 0;
    unsigned int correctClass = 255;
    if ((sscanf(line, "correct %lu %u", &eventId, &correctClass) == 2 ||
         sscanf(line, "label %lu %u", &eventId, &correctClass) == 2) &&
        correctClass < ModelRunner::kNumClasses) {
        handleCorrectionRequest(static_cast<uint32_t>(eventId), static_cast<uint8_t>(correctClass));
        return;
    }

    if (strcmp(line, "events") == 0) {
        const CorrectionEvent* list[12];
        const size_t n = correctionHistory.recentEvents(list, 12);
        Serial.printf("Recent correctable events (%zu):\n", n);
        for (size_t i = 0; i < n; i++) {
            const CorrectionEvent* e = list[i];
            Serial.printf(
                "  #%lu | t=%.1fs | pred=%s | filler=%s | corrected=%s\n",
                static_cast<unsigned long>(e->eventId),
                static_cast<float>(e->audioEndMs) / 1000.0f,
                ModelRunner::kClassNames[e->predictedClass],
                e->isFillerCandidate ? "yes" : "no",
                e->corrected ? "yes" : "no"
            );
        }
    }
}

static void handleSerialCommands() {
    while (Serial.available() > 0) {
        const char ch = static_cast<char>(Serial.read());
        if (ch == '\r' || ch == '\n') {
            if (g_serialLineLen > 0) {
                g_serialLineBuf[g_serialLineLen] = '\0';
                handleSerialLine(g_serialLineBuf);
                g_serialLineLen = 0;
            }
            continue;
        }
        // Preserve immediate single-key shortcuts when buffer is empty and not starting a line command
        if (g_serialLineLen == 0 && ch != '{' && ch != 'c' && ch != 'e' && ch != 'l') {
            dispatchCommand(ch);
            continue;
        }
        if (g_serialLineLen == 0 && ch == 'c' && Serial.available() == 0) {
            dispatchCommand('c');
            continue;
        }
        if (g_serialLineLen + 1 < sizeof(g_serialLineBuf)) {
            g_serialLineBuf[g_serialLineLen++] = ch;
        } else {
            g_serialLineLen = 0;
        }
    }
}

static void inferenceTask(void* /*param*/) {
    float baseProbs[ModelRunner::kNumClasses];
    float finalProbs[ModelRunner::kNumClasses];
    float embedding[ModelRunner::kEmbeddingDim];

    uint32_t lastReportMs = millis();
    uint32_t lastFlushMs = millis();
    uint32_t lastTipUntilMs = 0;
    const char* activePaceTip = "OK";
    const float stepSec =
        static_cast<float>(kInferenceStepFrames * HOP_SIZE) / static_cast<float>(SAMPLE_RATE);

    while (true) {
        // Wake up when new audio window is ready OR every 15 ms to serve Wi-Fi/Serial smoothly.
        // All learning mutations (calibration, corrections, predictor updates) are serialized here on Core 0.
        const uint32_t notified = ulTaskNotifyTake(pdTRUE, pdMS_TO_TICKS(15));

        haptic.update();
        if (!coachingAllowed() && haptic.isPlaying()) haptic.stop();
        g_coachScore.tick(millis(), g_coachingGate.managed() && g_coachingGate.sessionActive(millis()),
                          g_hasSnap && millis() - g_lastScoreSampleMs <= 1000 && g_lastSnap.labelIdx != 0,
                          g_lastSnap.fluencyScore);

        handleSerialCommands();
        wifiDashboard.handleClient();

        const uint32_t nowMs = millis();
        if (nowMs - lastFlushMs >= kPeriodicFlushMs) {
            flushLearnedWeights(false);
            lastFlushMs = nowMs;
        }

        if (notified == 0) {
            continue;
        }

        if (g_audioGapOccurred) {
            g_audioGapOccurred = false;
            outcomeMatcher.recordAudioGap();
        }

        const uint32_t audioEndMs = g_snapshotAudioEndMs;
        const float loudness = g_liveLoudness;
        const float noiseFloor = g_noiseFloor;

        uint32_t elapsedMs = 0;
        float rawPreFiller = 0.0f;
        if (modelRunner.predict(inferenceInput, baseProbs, embedding, rawPreFiller, elapsedMs)) {
            if (personalAdapter.isCalibrating()) {
                personalAdapter.feedCalibrationStep(embedding, baseProbs);
                wifiDashboard.updateCalibration(personalAdapter.status(), g_activeProfile);
            } else if (customFiller.isEnrolling()) {
                if (customFiller.feedEnrollmentStep(inferenceInput, baseProbs[0] < 0.45f)) {
                    announceCustomWords();
                }
            } else {
                personalAdapter.adapt(baseProbs, embedding, finalProbs);

                // Predict speaking pace via Matthew's lightweight ML speech-rate model on voiced frames
                const bool isTalking = (finalProbs[0] < 0.45f);
                float paceSps = 0.0f;
                uint32_t rateElapsedMs = 0;
                bool rateOk = false;
                if (isTalking) {
                    rateOk = speechRateModelRunner.predict(inferenceInput, paceSps, rateElapsedMs);
                }

                const float personalRisk = modelRunner.hasPreFillerHead()
                                               ? personalPredictor.predict(embedding, rawPreFiller)
                                               : rawPreFiller;

                // Scan enrolled custom filler words (e.g. "ani", "matlab") on ALL voiced
                // windows BEFORE SpeechCoach so custom fillers override false CNN uh/um hits
                // (only when the CNN leans speech, so a real um is never relabelled as the custom word).
                const bool voicedWindow = (finalProbs[0] < 0.45f);
                CustomDetectResult cw = customFiller.detect(inferenceInput, voicedWindow);
                if (cw.detected && !SpeechCoach::customOverridesCnn(finalProbs)) cw.detected = false;

                g_lastSnap = speechCoach.update(
                    inferenceInput,
                    finalProbs,
                    personalRisk,
                    modelRunner.hasPreFillerHead(),
                    stepSec,
                    !coachingAllowed(),
                    cw.detected
                );
                g_hasSnap = true;
                g_lastScoreSampleMs = millis();

                // Record candidate events for post-session user correction
                uint32_t recordedEventId = 0;
                if (g_lastSnap.newFillerEvent) {
                    recordedEventId = correctionHistory.recordEvent(
                        audioEndMs,
                        embedding,
                        baseProbs,
                        g_lastSnap.labelIdx,
                        true,
                        g_activeProfile,
                        modelRunner.modelFingerprint()
                    );
                } else if (g_lastSnap.isVoiced &&
                           !g_lastSnap.ongoingFiller &&
                           (audioEndMs - g_lastSpeechSampleMs >= kSpeechSampleIntervalMs)) {
                    recordedEventId = correctionHistory.recordEvent(
                        audioEndMs,
                        embedding,
                        baseProbs,
                        g_lastSnap.labelIdx,
                        false,
                        g_activeProfile,
                        modelRunner.modelFingerprint()
                    );
                    g_lastSpeechSampleMs = audioEndMs;
                }

                // Delayed forecast-to-outcome pipeline (strictly causal)
                if (modelRunner.hasPreFillerHead()) {
                    outcomeMatcher.recordVoiceActivity(audioEndMs, g_lastSnap.isVoiced);

                    if (g_lastSnap.uncertainFillerFrame) {
                        outcomeMatcher.recordUncertainFrame(audioEndMs);
                    }

                    if (g_lastSnap.newFillerEvent || cw.detected) {
                        const uint32_t onsetMs =
                            (g_lastSnap.newFillerEvent && g_lastSnap.fillerStreak >= 2 && audioEndMs >= kInferenceStepMs)
                                ? (audioEndMs - kInferenceStepMs)
                                : audioEndMs;
                        const uint32_t fillerId = g_nextFillerEventId++;
                        if (g_nextFillerEventId == 0) g_nextFillerEventId = 1;
                        outcomeMatcher.recordFillerOnset(onsetMs, fillerId);
                    }

                    if (g_lastSnap.earlyWarning && coachingAllowed()) {
                        outcomeMatcher.recordIntervention();
                    }

                    outcomeMatcher.resolveExpired(
                        audioEndMs,
                        personalPredictor,
                        g_activeProfile,
                        modelRunner.modelFingerprint()
                    );

                    outcomeMatcher.enqueueForecast(
                        audioEndMs,
                        embedding,
                        rawPreFiller,
                        personalRisk,
                        g_lastSnap.ongoingFiller,
                        g_lastSnap.isVoiced,
                        g_activeProfile,
                        modelRunner.modelFingerprint()
                    );
                }

                // Feed per-profile CoachingEngine using ML speech-rate predictions when speaking
                if (rateOk && isTalking) {
                    if (coachingEngine.update(nowMs, paceSps, loudness)) {
                        Serial.printf(
                            "CoachingEngine [%s]: saved 60s ML pace baseline (%.2f syl/s, loudness %.1f)\n",
                            g_activeProfile,
                            coachingEngine.baseline().syllablesPerSecond,
                            coachingEngine.baseline().loudness
                        );
                    }
                    if (coachingAllowed()) {
                        const char* tip = coachingEngine.evaluatePaceTip(nowMs);
                        if (strcmp(tip, "OK") != 0) {
                            activePaceTip = tip;
                            lastTipUntilMs = nowMs + 3500;
                            if (nowMs - g_lastHapticMs >= kHapticCooldownMs) {
                                triggerHapticCue(HapticEffect::DoublePulse, true);
                            }
                        }
                    }
                }
                if (!coachingAllowed() || nowMs > lastTipUntilMs) {
                    activePaceTip = "OK";
                }

                PaceTelemetry pace{};
                pace.profileId = g_activeProfile;
                pace.livePaceSps = paceSps;
                pace.baselinePaceSps = coachingEngine.baseline().syllablesPerSecond;
                pace.hasBaseline = coachingEngine.hasBaseline();
                pace.calibratingPace = coachingEngine.calibrating();
                pace.paceCalPct = coachingEngine.calibrationProgressPct(nowMs);
                pace.paceTip = activePaceTip;
                pace.noiseFloor = noiseFloor;

                LearningTelemetry learning{};
                learning.observationMode = g_observationMode;
                learning.basePreFillerRisk = rawPreFiller;
                learning.personalPreFillerRisk = personalRisk;
                learning.predictor = personalPredictor.status();
                learning.outcomes = outcomeMatcher.stats();
                learning.modelFingerprint = modelRunner.modelFingerprint();

                const uint32_t totalInferenceMs = elapsedMs + rateElapsedMs;

                wifiDashboard.updateTelemetry(
                    g_lastSnap,
                    finalProbs,
                    personalAdapter.status(),
                    pace,
                    learning,
                    totalInferenceMs,
                    microphone.getOverflowCount(),
                    modelRunner.hasPreFillerHead()
                );

                const char* label = ModelRunner::kClassNames[g_lastSnap.labelIdx];
                const char* tag = "";
                if (cw.detected) {
                    tag = "  <-- CUSTOM FILLER";
                } else if (g_lastSnap.newFillerEvent) {
                    tag = (g_lastSnap.labelIdx == 2) ? "  <-- FILLER (UH)" : "  <-- FILLER (UM)";
                } else if (g_lastSnap.earlyWarning) {
                    tag = "  <-- EARLY WARNING (SLOW DOWN)";
                } else if (strcmp(activePaceTip, "OK") != 0) {
                    tag = (strcmp(activePaceTip, "TOO FAST") == 0)
                              ? "  <-- PACE: TOO FAST"
                              : "  <-- PACE: TOO SLOW";
                } else if (g_lastSnap.longPauseActive) {
                    tag = "  <-- LONG PAUSE";
                }

                if (Serial && Serial.availableForWrite() >= 180) {
                    Serial.printf(
                        "[%2lu+%2lu ms|%s|%s|%s] %-7s %4.0f%% | pace:%3.1f | risk:%3.0f%%(b:%2.0f%%) | fluency:%3.0f (%s)%s\n",
                        static_cast<unsigned long>(elapsedMs),
                        static_cast<unsigned long>(rateElapsedMs),
                        g_activeProfile,
                        personalAdapter.isCalibrated() ? "SGD " : "BASE",
                        g_observationMode ? "OBS" : "CUE",
                        label,
                        g_lastSnap.confidence * 100.0f,
                        paceSps,
                        g_lastSnap.hesitationRisk * 100.0f,
                        rawPreFiller * 100.0f,
                        g_lastSnap.fluencyScore,
                        g_lastSnap.deliveryTag,
                        tag
                    );
                    Serial.printf(
                        "@JSON {\"type\":\"step\",\"t_ms\":%lu,\"ms\":%lu,\"rate_ms\":%lu,\"profile\":\"%s\",\"adapted\":%s,"
                        "\"obs\":%s,\"event_id\":%lu,\"label\":\"%s\",\"probs\":[%.3f,%.3f,%.3f,%.3f],"
                        "\"risk\":%.3f,\"base_risk\":%.3f,\"pers_risk\":%.3f,"
                        "\"pace\":%.2f,\"base_pace\":%.2f,\"has_base\":%s,\"pace_cal\":%s,\"pace_pct\":%u,"
                        "\"pace_tip\":\"%s\",\"early_warn\":%s,"
                        "\"filler_event\":%s,\"custom_filler\":\"%s\",\"custom_slot\":%d,\"custom_conf\":%.3f,"
                        "\"long_pause\":%s,\"fluency\":%.1f,"
                        "\"express\":%.1f,\"fpm\":%.1f,\"uh\":%u,\"um\":%u,\"pauses\":%u,"
                        "\"warns\":%u,\"pred_upd\":%lu,\"corr\":%lu,\"style\":\"%s\","
                        "\"haptic_ready\":%s,\"haptic_mode\":\"%s\",\"haptic_cues\":%lu,"
                        "\"score\":%d,\"score_speech\":%d,\"score_body\":%d,\"score_final\":%s,\"posture_alert\":%s,"
                        "\"session_control\":1,\"session_active\":%s}\n",
                        static_cast<unsigned long>(audioEndMs),
                        static_cast<unsigned long>(totalInferenceMs),
                        static_cast<unsigned long>(rateElapsedMs),
                        g_activeProfile,
                        personalAdapter.isCalibrated() ? "true" : "false",
                        g_observationMode ? "true" : "false",
                        static_cast<unsigned long>(recordedEventId),
                        label,
                        finalProbs[0], finalProbs[1], finalProbs[2], finalProbs[3],
                        g_lastSnap.hesitationRisk,
                        rawPreFiller,
                        personalRisk,
                        paceSps,
                        pace.baselinePaceSps,
                        pace.hasBaseline ? "true" : "false",
                        pace.calibratingPace ? "true" : "false",
                        static_cast<unsigned>(pace.paceCalPct),
                        activePaceTip,
                        g_lastSnap.earlyWarning ? "true" : "false",
                        g_lastSnap.newFillerEvent ? "true" : "false",
                        cw.detected ? cw.word : "",
                        cw.detected ? static_cast<int>(cw.slot) : -1,
                        cw.detected ? cw.confidence : 0.0f,
                        g_lastSnap.longPauseActive ? "true" : "false",
                        g_lastSnap.fluencyScore,
                        g_lastSnap.expressivenessScore,
                        g_lastSnap.fillersPerMin,
                        static_cast<unsigned>(g_lastSnap.uhEvents60s),
                        static_cast<unsigned>(g_lastSnap.umEvents60s),
                        static_cast<unsigned>(g_lastSnap.awkwardPauses60s),
                        static_cast<unsigned>(g_lastSnap.earlyWarnings60s),
                        static_cast<unsigned long>(personalPredictor.updateCount()),
                        static_cast<unsigned long>(personalAdapter.correctionCount()),
                        g_lastSnap.deliveryTag,
                        haptic.isReady() ? "true" : "false",
                        hapticModeName(),
                        static_cast<unsigned long>(g_hapticCues),
                        g_coachScore.combined(), g_coachScore.speech(), g_coachScore.body(),
                        g_coachScore.final() ? "true" : "false",
                        g_coachScore.postureAlert(millis(), g_coachingGate.managed() && g_coachingGate.sessionActive(millis())) ? "true" : "false",
                        g_coachingGate.sessionActive(millis()) ? "true" : "false"
                    );
                }

                if (nowMs - lastReportMs >= 15000) {
                    if (Serial && Serial.availableForWrite() >= 120) {
                        speechCoach.printReport(g_lastSnap);
                        microphone.printOverflowStats();
                    }
                    lastReportMs = nowMs;
                }
            }
        }

        inferenceBusy = false;
    }
}

void setup() {
    Serial.begin(115200);
    delay(1500);
    Serial.println("\n=== Adaptive Speaking Coach (ESP32-S3 + DS-CNN + ML Speech Rate + Continual Self-Learning) ===");

    if (haptic.begin()) {
        Serial.printf("Haptic feedback ready (%s)\n", hapticModeName());
    } else {
        Serial.println("Haptic initialization failed");
    }

    featureExtractor.begin();
    speechMetrics.begin(millis());

    // Initialize models, profiles, and Wi-Fi BEFORE microphone so DMA never overflows
    if (!modelRunner.begin()) {
        Serial.println("Model initialization failed");
        while (true) {
            delay(1000);
        }
    }

    if (!speechRateModelRunner.begin()) {
        Serial.println("Speech rate model initialization failed");
        while (true) {
            delay(1000);
        }
    }

    coachingEngine.begin(g_activeProfile);
    personalAdapter.begin(g_activeProfile, modelRunner.modelFingerprint());
    personalPredictor.loadProfile(g_activeProfile, modelRunner.modelFingerprint());
    customFiller.begin(g_activeProfile);
    outcomeMatcher.reset();
    correctionHistory.resetAll();
    speechCoach.reset();
    wifiDashboard.begin(dispatchCommand, handleCorrectionRequest, &correctionHistory);
    announceCustomWords();

    const BaseType_t taskCreated = xTaskCreatePinnedToCore(
        inferenceTask,
        "InferenceTask",
        10240,
        nullptr,
        1,
        &inferenceTaskHandle,
        0
    );
    if (taskCreated != pdPASS) {
        Serial.println("Inference task allocation failed: insufficient heap.");
        while (true) {
            delay(1000);
        }
    }

    // Give the Core-1 audio capture loop higher priority than inference so DMA never overflows
    vTaskPrioritySet(nullptr, 3);

    if (!microphone.begin()) {
        Serial.println("Microphone initialization failed");
        while (true) {
            delay(1000);
        }
    }

    if (!microphone.registerOverflowCallback()) {
        Serial.println("Failed to register DMA overflow callback");
        while (true) {
            delay(1000);
        }
    }

    if (Serial && Serial.availableForWrite() >= 96) {
        Serial.println(
            "Listening live (OBSERVATION mode)! Commands: [1/2/3] profile | [c] calibrate | [k] cancel | "
            "[p] 60s pace | [o] observe/cue | [h/j] haptic | [f] save NVS | [m] memory | [r] reset | [s] report"
        );
    }
}

void loop() {
    size_t count = microphone.read(samples, kReadChunkSize);
    if (count == 0) {
        return;
    }

    // Advance sample-accurate audio timeline independent of inference/logging delays
    g_audioClockMs += static_cast<uint32_t>((count * 1000UL) / SAMPLE_RATE);

    static uint32_t lastOverflowCount = 0;
    const uint32_t overflowCount = microphone.getOverflowCount();
    if (overflowCount != lastOverflowCount) {
        featureExtractor.reset();
        chunksSinceInference = 0;
        g_audioGapOccurred = true;
        lastOverflowCount = overflowCount;
        return;
    }

    // Remove the XIAO PDM mic's constant DC offset before measuring room noise and loudness
    if (!dcOffsetInitialized) {
        float sum = 0.0f;
        for (size_t i = 0; i < count; i++) {
            sum += static_cast<float>(samples[i]);
        }
        dcOffsetEstimate = sum / static_cast<float>(count);
        dcOffsetInitialized = true;
    }
    for (size_t i = 0; i < count; i++) {
        const float s = static_cast<float>(samples[i]);
        dcOffsetEstimate = 0.999f * dcOffsetEstimate + 0.001f * s;
        float ac = s - dcOffsetEstimate;
        if (ac > 32767.0f) ac = 32767.0f;
        if (ac < -32768.0f) ac = -32768.0f;
        dcBlockedSamples[i] = static_cast<int16_t>(ac);
    }

    speechMetrics.update(dcBlockedSamples, count, millis());
    g_liveLoudness = speechMetrics.currentLevel();
    g_noiseFloor = speechMetrics.noiseFloor();

    featureExtractor.process(samples, count);

    if (featureExtractor.ready()) {
        chunksSinceInference++;
        if (chunksSinceInference >= kInferenceStepFrames && !inferenceBusy) {
            chunksSinceInference = 0;
            inferenceBusy = true;
            g_snapshotAudioEndMs = g_audioClockMs;
            featureExtractor.copyFeatures(&inferenceInput[0][0]);
            xTaskNotifyGive(inferenceTaskHandle);
        }
    }
}
