#include <Arduino.h>
#include <cmath>
#include <cstring>

#include "AudioConfig.h"
#include "Microphone.h"
#include "ModelRunner.h"
#include "PersonalAdapter.h"
#include "SpeechCoach.h"
#include "WifiDashboard.h"
#include "utils.h"

Microphone microphone;
ModelRunner modelRunner;
PersonalAdapter personalAdapter;
SpeechCoach speechCoach;
WifiDashboard wifiDashboard;

// Constants defined in AudioConfig.h under namespace AudioConfig
using AudioConfig::SAMPLE_RATE;
using AudioConfig::CAPTURE_SIZE;
using AudioConfig::FRAME_SIZE;
using AudioConfig::HOP_SIZE;
using AudioConfig::FFT_SIZE;
using AudioConfig::SPECTRUM_SIZE;
using AudioConfig::MEL_FILTER_COUNT;
using AudioConfig::MFCC_COUNT;
using AudioConfig::FEATURE_FRAME_COUNT;

// Intermediate audio preprocessing buffers
int16_t samples[CAPTURE_SIZE];
float processedSamples[CAPTURE_SIZE + FRAME_SIZE - 1];
size_t retainedSamples = 0;
float previousSample = 0.0f;
float hammingWindow[FRAME_SIZE];
float windowedFrame[FFT_SIZE];
float fftImag[FFT_SIZE];
uint16_t reversedBits[FFT_SIZE];
float twiddleReal[FFT_SIZE / 2];
float twiddleImag[FFT_SIZE / 2];
float powerSpectrum[SPECTRUM_SIZE];
MelFilter melFilters[MEL_FILTER_COUNT];
float melWeights[SPECTRUM_SIZE * 2];
float melEnergies[MEL_FILTER_COUNT];
float dctLUT[MFCC_COUNT * MEL_FILTER_COUNT];
float mfcc[MFCC_COUNT];
float featureBuffer[FEATURE_FRAME_COUNT][MFCC_COUNT];  // ring buffer for 1s of audio

size_t featureWriteIndex = 0;
size_t featureCount = 0;
size_t framesSinceInference = 0;

// Read in 20 ms chunks (HOP_SIZE = 320 samples) so the 90 ms I2S DMA buffer never fills up
constexpr size_t kReadChunkSize = HOP_SIZE;

// Run inference every 12 MFCC frames (~240 ms) on Core 0 so Core 1 never drops audio DMA
constexpr size_t kInferenceStepFrames = 12;

float inferenceInput[FEATURE_FRAME_COUNT][MFCC_COUNT];
volatile bool inferenceBusy = false;
TaskHandle_t inferenceTaskHandle = nullptr;

static void appendFeatureVector(const float* features) {
    memcpy(featureBuffer[featureWriteIndex], features, MFCC_COUNT * sizeof(float));

    featureWriteIndex = (featureWriteIndex + 1) % FEATURE_FRAME_COUNT;

    if (featureCount < FEATURE_FRAME_COUNT) {
        featureCount++;
    }
}

// Unwrap the circular ring buffer into chronological order (oldest frame -> newest frame)
static void copyChronologicalFeatures(
    float dest[FEATURE_FRAME_COUNT][MFCC_COUNT]
) {
    for (size_t i = 0; i < FEATURE_FRAME_COUNT; i++) {
        const size_t srcRow = (featureWriteIndex + i) % FEATURE_FRAME_COUNT;
        memcpy(dest[i], featureBuffer[srcRow], MFCC_COUNT * sizeof(float));
    }
}

static CoachSnapshot g_lastSnap{};
static bool g_hasSnap = false;

static void dispatchCommand(char cmd) {
    if (cmd == 'c' || cmd == 'C') {
        personalAdapter.startCalibration();
        wifiDashboard.updateCalibration(personalAdapter.status());
    } else if (cmd == 'r' || cmd == 'R') {
        personalAdapter.resetCalibration();
    } else if (cmd == 'x' || cmd == 'X') {
        speechCoach.reset();
        Serial.println("SpeechCoach: cleared 1-minute speaking stats.");
    } else if ((cmd == 's' || cmd == 'S') && g_hasSnap) {
        speechCoach.printReport(g_lastSnap);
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
    const float stepSec =
        static_cast<float>(kInferenceStepFrames * HOP_SIZE) / static_cast<float>(SAMPLE_RATE);

    while (true) {
        // Wake up when new audio window is ready OR every 15 ms to serve Wi-Fi/Serial smoothly
        const uint32_t notified = ulTaskNotifyTake(pdTRUE, pdMS_TO_TICKS(15));
        handleSerialCommands();
        wifiDashboard.handleClient();

        if (notified == 0) {
            continue;
        }

        uint32_t elapsedMs = 0;
        float rawPreFiller = 0.0f;
        if (modelRunner.predict(inferenceInput, baseProbs, embedding, rawPreFiller, elapsedMs)) {
            if (personalAdapter.isCalibrating()) {
                personalAdapter.feedCalibrationStep(embedding, baseProbs);
                wifiDashboard.updateCalibration(personalAdapter.status());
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
                wifiDashboard.updateTelemetry(
                    g_lastSnap,
                    finalProbs,
                    personalAdapter.status(),
                    elapsedMs,
                    microphone.overflowCount(),
                    modelRunner.hasPreFillerHead()
                );

                const char* label = ModelRunner::kClassNames[g_lastSnap.labelIdx];
                const char* tag = "";
                if (g_lastSnap.newFillerEvent) {
                    tag = (g_lastSnap.labelIdx == 2) ? "  <-- FILLER (UH)" : "  <-- FILLER (UM)";
                } else if (g_lastSnap.earlyWarning) {
                    tag = "  <-- EARLY WARNING (SLOW DOWN)";
                } else if (g_lastSnap.longPauseActive) {
                    tag = "  <-- LONG PAUSE";
                }

                if (Serial && Serial.availableForWrite() >= 180) {
                    Serial.printf(
                        "[%2lu ms|%s] %-7s %4.0f%% | risk:%3.0f%% | fluency:%3.0f (%s)%s\n",
                        static_cast<unsigned long>(elapsedMs),
                        personalAdapter.isCalibrated() ? "SGD  " : "BASE ",
                        label,
                        g_lastSnap.confidence * 100.0f,
                        g_lastSnap.hesitationRisk * 100.0f,
                        g_lastSnap.fluencyScore,
                        g_lastSnap.deliveryTag,
                        tag
                    );
                    // Structured telemetry line for the optional USB laptop dashboard
                    Serial.printf(
                        "@JSON {\"type\":\"step\",\"ms\":%lu,\"adapted\":%s,\"label\":\"%s\","
                        "\"probs\":[%.3f,%.3f,%.3f,%.3f],\"risk\":%.3f,\"early_warn\":%s,"
                        "\"filler_event\":%s,\"long_pause\":%s,\"fluency\":%.1f,"
                        "\"express\":%.1f,\"fpm\":%.1f,\"uh\":%u,\"um\":%u,\"pauses\":%u,"
                        "\"warns\":%u,\"style\":\"%s\"}\n",
                        static_cast<unsigned long>(elapsedMs),
                        personalAdapter.isCalibrated() ? "true" : "false",
                        label,
                        finalProbs[0], finalProbs[1], finalProbs[2], finalProbs[3],
                        g_lastSnap.hesitationRisk,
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

                const uint32_t now = millis();
                if (now - lastReportMs >= 15000) {
                    if (Serial && Serial.availableForWrite() >= 120) {
                        speechCoach.printReport(g_lastSnap);
                        microphone.printOverflowStats();
                    }
                    lastReportMs = now;
                }
            }
        }

        inferenceBusy = false;
    }
}

void setup() {
    generateHammingWindow(hammingWindow, FRAME_SIZE);
    generateBitReversalLUT(reversedBits, FFT_SIZE);
    generateTwiddleLUT(twiddleReal, twiddleImag, FFT_SIZE);
    generateMelFilterBank(melFilters, melWeights);
    generateDctLUT(dctLUT);

    Serial.begin(115200);
    delay(1500);
    Serial.println("\n=== Adaptive Speaking Coach (ESP32-S3 + DS-CNN + 1-Min Coach) ===");

    // Initialize model & personal voice profile BEFORE microphone so DMA never overflows
    if (!modelRunner.begin()) {
        Serial.println("Model initialization failed");
        while (true) {
            delay(1000);
        }
    }

    personalAdapter.begin();
    speechCoach.reset();
    wifiDashboard.begin(dispatchCommand);

    xTaskCreatePinnedToCore(
        inferenceTask,
        "InferenceTask",
        10240,
        nullptr,
        1,
        &inferenceTaskHandle,
        0
    );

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
        Serial.println("Listening live! Commands: [c] adapt to your voice | [r] reset | [s] report | [x] clear stats");
    }
}

void loop() {
    size_t count = microphone.read(samples, kReadChunkSize);
    if (count == 0) {
        return;
    }

    preEmphasis(samples, processedSamples + retainedSamples, count, previousSample);

    size_t totalSamples = retainedSamples + count;
    size_t offset = 0;

    for (; offset + FRAME_SIZE <= totalSamples; offset += HOP_SIZE) {
        const float* frame = processedSamples + offset;

        applyWindow(frame, hammingWindow, windowedFrame, FRAME_SIZE);

        for (size_t i = FRAME_SIZE; i < FFT_SIZE; i++) {
            windowedFrame[i] = 0.0f;
        }
        for (size_t i = 0; i < FFT_SIZE; i++) {
            fftImag[i] = 0.0f;
        }

        bitReversePermutation(windowedFrame, fftImag, reversedBits, FFT_SIZE);
        fftButterflies(windowedFrame, fftImag, twiddleReal, twiddleImag, FFT_SIZE);
        computePowerSpectrum(windowedFrame, fftImag, powerSpectrum, SPECTRUM_SIZE);
        applyMelFilterBank(powerSpectrum, melFilters, melWeights, melEnergies);
        logCompress(melEnergies, MEL_FILTER_COUNT);
        computeMFCC(melEnergies, dctLUT, mfcc);

        appendFeatureVector(mfcc);
        framesSinceInference++;

        if (featureCount == FEATURE_FRAME_COUNT &&
            framesSinceInference >= kInferenceStepFrames &&
            !inferenceBusy) {
            framesSinceInference = 0;
            inferenceBusy = true;
            copyChronologicalFeatures(inferenceInput);
            xTaskNotifyGive(inferenceTaskHandle);
        }
    }

    retainedSamples = totalSamples - offset;
    memmove(processedSamples, processedSamples + offset, retainedSamples * sizeof(float));
}
