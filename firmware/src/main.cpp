#include <Arduino.h>
#include <cmath>
#include <cstring>
#include <esp_heap_caps.h>

#include "AudioConfig.h"
#include "CoachingEngine.h"
#include "FeatureExtractor.h"
#include "Microphone.h"
#include "ModelRunner.h"
#include "PersonalAdapter.h"
#include "SpeechCoach.h"
#include "SpeechMetrics.h"
#include "WifiDashboard.h"
#include "SpeechRateModelRunner.h"

Microphone microphone;
FeatureExtractor featureExtractor;
SpeechMetrics speechMetrics;
CoachingEngine coachingEngine;
ModelRunner modelRunner;
SpeechRateModelRunner speechRateModelRunner;
PersonalAdapter personalAdapter;
SpeechCoach speechCoach;
WifiDashboard wifiDashboard;

using AudioConfig::SAMPLE_RATE;
using AudioConfig::HOP_SIZE;
using AudioConfig::MFCC_COUNT;
using AudioConfig::FEATURE_FRAME_COUNT;

// Read in 20 ms chunks (HOP_SIZE = 320 samples) so the 90 ms I2S DMA buffer never fills up
constexpr size_t kReadChunkSize = HOP_SIZE;

// Run inference every 12 chunks (~240 ms) on Core 0 so Core 1 never drops audio DMA
constexpr size_t kInferenceStepFrames = 12;

int16_t samples[kReadChunkSize];
int16_t dcBlockedSamples[kReadChunkSize];
float inferenceInput[FEATURE_FRAME_COUNT][MFCC_COUNT];
volatile bool inferenceBusy = false;
TaskHandle_t inferenceTaskHandle = nullptr;
size_t chunksSinceInference = 0;
float dcOffsetEstimate = 0.0f;
bool dcOffsetInitialized = false;

// Shared lightweight acoustic snapshot written on Core 1 and read on Core 0
volatile float g_livePaceSps = 0.0f;
volatile float g_liveLoudness = 0.0f;
volatile float g_noiseFloor = 0.0f;
volatile bool g_metricsTalking = false;

static CoachSnapshot g_lastSnap{};
static bool g_hasSnap = false;
static const char* g_activeProfile = "user1";

// Run from the inference task via serial command 'm', including during capture.
// Internal heap excludes PSRAM so external memory cannot hide DMA/Wi-Fi pressure.
static void printMemoryStats() {
    constexpr uint32_t caps = MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT;
    Serial.printf(
        "RAM | internal free: %zu | minimum: %zu | largest block: %zu bytes\n",
        heap_caps_get_free_size(caps),
        heap_caps_get_minimum_free_size(caps),
        heap_caps_get_largest_free_block(caps)
    );
    Serial.printf(
        "RAM | arena: %zu / %zu | inference stack minimum free: %u bytes\n",
        modelRunner.arenaUsedBytes(),
        ModelRunner::kTensorArenaSize,
        static_cast<unsigned>(uxTaskGetStackHighWaterMark(nullptr))
    );

    Serial.printf(
        "Speech rate arena: %zu / %zu bytes\n",
        speechRateModelRunner.arenaUsedBytes(),
        SpeechRateModelRunner::kTensorArenaSize
    );
}

static void switchSpeakerProfile(const char* profileId) {
    g_activeProfile = profileId;
    coachingEngine.begin(profileId);
    personalAdapter.switchProfile(profileId);
    speechCoach.reset();
    Serial.printf(
        "Switched active speaker profile to '%s' (pace baseline: %s, SGD voice: %s)\n",
        profileId,
        coachingEngine.hasBaseline() ? "saved" : "not set",
        personalAdapter.isCalibrated() ? "saved" : "general"
    );
}

static void dispatchCommand(char cmd) {
    if (cmd == 'c' || cmd == 'C') {
        personalAdapter.startCalibration();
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
    } else if (cmd == 'x' || cmd == 'X') {
        speechCoach.reset();
        Serial.println("SpeechCoach: cleared 1-minute speaking stats.");
    } else if ((cmd == 's' || cmd == 'S') && g_hasSnap) {
        speechCoach.printReport(g_lastSnap);
    } else if (cmd == 'm' || cmd == 'M') {
        printMemoryStats();
    }
}

static void handleSerialCommands() {
    while (Serial.available() > 0) {
        dispatchCommand(static_cast<char>(Serial.read()));
    }
}

static void inferenceTask(void* /*param*/) {
    float baseProbs[ModelRunner::kNumClasses];
    float finalProbs[ModelRunner::kNumClasses];
    float embedding[ModelRunner::kEmbeddingDim];

    uint32_t lastReportMs = millis();
    uint32_t lastTipUntilMs = 0;

    const char* activePaceTip = "OK";
    const float stepSec = static_cast<float>(kInferenceStepFrames * HOP_SIZE) / static_cast<float>(SAMPLE_RATE);

    while (true) {
        // Wake up when new audio window is ready OR every 15 ms to serve Wi-Fi/Serial smoothly
        const uint32_t notified = ulTaskNotifyTake(pdTRUE, pdMS_TO_TICKS(15));
        handleSerialCommands();
        wifiDashboard.handleClient();

        if (notified == 0) {
            continue;
        }

        const uint32_t nowMs = millis();

        float paceSps = 0.0f;
        uint32_t rateElapsedMs = 0;

        const bool rateOk = speechRateModelRunner.predict(
            inferenceInput,
            paceSps,
            rateElapsedMs
        );
        const float loudness = g_liveLoudness;
        const float noiseFloor = g_noiseFloor;
        const bool isTalking = g_metricsTalking;

        uint32_t elapsedMs = 0;
        float rawPreFiller = 0.0f;
        if (modelRunner.predict(inferenceInput, baseProbs, embedding, rawPreFiller, elapsedMs)) {
            if (personalAdapter.isCalibrating()) {
                personalAdapter.feedCalibrationStep(embedding, baseProbs);
                wifiDashboard.updateCalibration(personalAdapter.status(), g_activeProfile);
            } else {
                personalAdapter.adapt(baseProbs, embedding, finalProbs);
                g_lastSnap = speechCoach.update(
                    inferenceInput,
                    finalProbs,
                    rawPreFiller,
                    modelRunner.hasPreFillerHead(),
                    stepSec
                );
                g_hasSnap = true;

                // Feed Mariska's per-profile CoachingEngine whenever the user is speaking
                if (rateOk && (isTalking || finalProbs[0] < 0.45f)) {
                    if (coachingEngine.update(nowMs, paceSps, loudness)) {
                        Serial.printf(
                            "CoachingEngine [%s]: saved 60s baseline (%.2f syl/s, loudness %.1f)\n",
                            g_activeProfile,
                            coachingEngine.baseline().syllablesPerSecond,
                            coachingEngine.baseline().loudness
                        );
                    }
                    const char* tip = coachingEngine.evaluatePaceTip(nowMs);
                    if (strcmp(tip, "OK") != 0) {
                        activePaceTip = tip;
                        lastTipUntilMs = nowMs + 3500;
                    }
                }
                if (nowMs > lastTipUntilMs) {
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

                wifiDashboard.updateTelemetry(
                    g_lastSnap,
                    finalProbs,
                    personalAdapter.status(),
                    pace,
                    elapsedMs,
                    microphone.getOverflowCount(),
                    modelRunner.hasPreFillerHead()
                );

                const char* label = ModelRunner::kClassNames[g_lastSnap.labelIdx];
                const char* tag = "";
                if (g_lastSnap.newFillerEvent) {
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
                        "[%2lu ms|%s|%s] %-7s %4.0f%% | pace:%3.1f | risk:%3.0f%% | fluency:%3.0f (%s)%s\n",
                        static_cast<unsigned long>(elapsedMs),
                        g_activeProfile,
                        personalAdapter.isCalibrated() ? "SGD " : "BASE",
                        label,
                        g_lastSnap.confidence * 100.0f,
                        paceSps,
                        g_lastSnap.hesitationRisk * 100.0f,
                        g_lastSnap.fluencyScore,
                        g_lastSnap.deliveryTag,
                        tag
                    );
                    Serial.printf(
                        "@JSON {\"type\":\"step\",\"ms\":%lu,\"profile\":\"%s\",\"adapted\":%s,"
                        "\"label\":\"%s\",\"probs\":[%.3f,%.3f,%.3f,%.3f],\"risk\":%.3f,"
                        "\"pace\":%.2f,\"pace_tip\":\"%s\",\"early_warn\":%s,"
                        "\"filler_event\":%s,\"long_pause\":%s,\"fluency\":%.1f,"
                        "\"express\":%.1f,\"fpm\":%.1f,\"uh\":%u,\"um\":%u,\"pauses\":%u,"
                        "\"warns\":%u,\"style\":\"%s\"}\n",
                        static_cast<unsigned long>(elapsedMs),
                        g_activeProfile,
                        personalAdapter.isCalibrated() ? "true" : "false",
                        label,
                        finalProbs[0], finalProbs[1], finalProbs[2], finalProbs[3],
                        g_lastSnap.hesitationRisk,
                        paceSps,
                        activePaceTip,
                        g_lastSnap.earlyWarning ? "true" : "false",
                        g_lastSnap.newFillerEvent ? "true" : "false",
                        g_lastSnap.longPauseActive ? "true" : "false",
                        g_lastSnap.fluencyScore,
                        g_lastSnap.expressivenessScore,
                        g_lastSnap.fillersPerMin,
                        static_cast<unsigned>(g_lastSnap.uhEvents60s),
                        static_cast<unsigned>(g_lastSnap.umEvents60s),
                        static_cast<unsigned>(g_lastSnap.awkwardPauses60s),
                        static_cast<unsigned>(g_lastSnap.earlyWarnings60s),
                        g_lastSnap.deliveryTag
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
    Serial.println("\n=== Adaptive Speaking Coach (ESP32-S3 + DS-CNN + Pace Profiles) ===");

    featureExtractor.begin();
    speechMetrics.begin(millis());

    // Initialize model, profiles, and Wi-Fi BEFORE microphone so DMA never overflows
    if (!modelRunner.begin()) {
        Serial.println("Model initialization failed");
        while (true) {
            delay(1000);
        }
    }

    if (!speechRateModelRunner.begin()){

        Serial.println("Speech rate model initialization failed");

        while(true){
            delay(1000);
        }
    }

    coachingEngine.begin(g_activeProfile);
    personalAdapter.begin(g_activeProfile);
    speechCoach.reset();
    wifiDashboard.begin(dispatchCommand);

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
        Serial.println("Listening live! Commands: [1/2/3] profile | [c] SGD voice | [p] 60s pace baseline | [r] reset | [s] report | [m] memory");
    }
}

void loop() {
    size_t count = microphone.read(samples, kReadChunkSize);
    if (count == 0) {
        return;
    }

    static uint32_t lastOverflowCount = 0;
    const uint32_t overflowCount = microphone.getOverflowCount();
    if (overflowCount != lastOverflowCount) {
        featureExtractor.reset();
        chunksSinceInference = 0;
        lastOverflowCount = overflowCount;
        return;
    }

    // Remove the XIAO PDM mic's constant DC offset before measuring room noise and syllable pace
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
    g_livePaceSps = speechMetrics.smoothedPace();
    g_liveLoudness = speechMetrics.currentLevel();
    g_noiseFloor = speechMetrics.noiseFloor();
    g_metricsTalking = speechMetrics.talking();

    featureExtractor.process(samples, count);

    if (featureExtractor.ready()) {
        chunksSinceInference++;
        if (chunksSinceInference >= kInferenceStepFrames && !inferenceBusy) {
            chunksSinceInference = 0;
            inferenceBusy = true;
            featureExtractor.copyFeatures(&inferenceInput[0][0]);
            xTaskNotifyGive(inferenceTaskHandle);
        }
    }
}
