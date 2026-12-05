#include <Arduino.h>
#include <cmath>
#include <cstring>

#include "AudioConfig.h"
#include "Microphone.h"
#include "ModelRunner.h"
#include "utils.h"

Microphone microphone;
ModelRunner modelRunner;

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
constexpr float kFillerThreshold = 0.65f;
constexpr float kPauseAlertSeconds = 2.0f;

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

static void inferenceTask(void* /*param*/) {
    float probs[ModelRunner::kNumClasses];
    float silenceStreakSec = 0.0f;
    uint32_t lastStatsPrint = 0;
    const float stepSec =
        static_cast<float>(kInferenceStepFrames * HOP_SIZE) / static_cast<float>(SAMPLE_RATE);

    while (true) {
        ulTaskNotifyTake(pdTRUE, portMAX_DELAY);

        uint32_t elapsedMs = 0;
        if (modelRunner.predict(inferenceInput, probs, elapsedMs)) {
            size_t bestIdx = 0;
            for (size_t i = 1; i < ModelRunner::kNumClasses; i++) {
                if (probs[i] > probs[bestIdx]) {
                    bestIdx = i;
                }
            }

            const char* label = ModelRunner::kClassNames[bestIdx];
            const float conf = probs[bestIdx];

            if (bestIdx == 0 && conf >= kFillerThreshold) {
                silenceStreakSec =
                    (silenceStreakSec == 0.0f) ? 1.0f : (silenceStreakSec + stepSec);
            } else {
                silenceStreakSec = 0.0f;
            }

            const char* tag = "";
            if ((bestIdx == 2 || bestIdx == 3) && conf >= kFillerThreshold) {
                tag = (bestIdx == 2) ? "  <-- FILLER (UH)" : "  <-- FILLER (UM)";
            } else if (bestIdx == 0 && silenceStreakSec >= kPauseAlertSeconds) {
                tag = "  <-- LONG PAUSE";
            }

            if (Serial && Serial.availableForWrite() >= 96) {
                Serial.printf(
                    "[%3lu ms] %-7s %5.1f%% | sil:%3.0f%% spe:%3.0f%% uh:%3.0f%% um:%3.0f%%%s\n",
                    static_cast<unsigned long>(elapsedMs),
                    label,
                    conf * 100.0f,
                    probs[0] * 100.0f,
                    probs[1] * 100.0f,
                    probs[2] * 100.0f,
                    probs[3] * 100.0f,
                    tag
                );
            }
        }

        uint32_t now = millis();
        if (now - lastStatsPrint >= 10000) {
            if (Serial && Serial.availableForWrite() >= 96) {
                microphone.printOverflowStats();
            }
            lastStatsPrint = now;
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
    Serial.println("\n=== Filler Word Detector (ESP32-S3 + TFLite Micro) ===");

    // Initialize model BEFORE microphone so AllocateTensors does not trigger DMA overflow
    if (!modelRunner.begin()) {
        Serial.println("Model initialization failed");
        while (true) {
            delay(1000);
        }
    }

    xTaskCreatePinnedToCore(
        inferenceTask,
        "InferenceTask",
        8192,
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

    // Print startup message BEFORE starting audio reads? Keep non-blocking here.
    if (Serial && Serial.availableForWrite() >= 64) {
        Serial.println("Listening live... speak normally, pause, or say 'uh' / 'um'.");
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
