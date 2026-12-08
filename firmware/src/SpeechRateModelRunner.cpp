#include "SpeechRateModelRunner.h"
#include <Arduino.h>
#include <cmath>

#include <ESP_TF.h>
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/schema/schema_generated.h"

#include "speech_rate_model_data.h"

namespace {

alignas(16) uint8_t g_rateArena[SpeechRateModelRunner::kTensorArenaSize];
tflite::MicroMutableOpResolver<5> g_rateResolver;
tflite::MicroInterpreter* g_rateInterpreter = nullptr;
TfLiteTensor* g_rateInput = nullptr;
TfLiteTensor* g_rateOutput = nullptr;

static_assert(AudioConfig::FEATURE_FRAME_COUNT == 50, "Speech rate expects 50 frames");
static_assert(AudioConfig::MFCC_COUNT == 13, "Speech rate expects 13 MFCCs");
static_assert(sizeof(g_rate_mean) / sizeof(float) == AudioConfig::MFCC_COUNT, "Unexpected speech-rate mean vector length");
static_assert(sizeof(g_rate_std) / sizeof(float) == AudioConfig::MFCC_COUNT,"Unexpected speech-rate standard-deviation vector length");

}

bool SpeechRateModelRunner::begin(){
    if (initialized_) return true;

    const tflite::Model* model = tflite::GetModel(g_speech_rate_model_data);
    
    if (model->version() != TFLITE_SCHEMA_VERSION){
        Serial.println("Speech rate: incompatible TFLite schema");
        
        return false;
    }

    if (g_rateResolver.AddQuantize() != kTfLiteOk ||
        g_rateResolver.AddConv2D() != kTfLiteOk ||
        g_rateResolver.AddMean() != kTfLiteOk ||
        g_rateResolver.AddFullyConnected() != kTfLiteOk ||
        g_rateResolver.AddDequantize() != kTfLiteOk){

            Serial.println("Speech rate: operator registration failed");
            
            return false;
    }

    static tflite::MicroInterpreter interpreter(model, g_rateResolver, g_rateArena, kTensorArenaSize);

    g_rateInterpreter = &interpreter;

    if (g_rateInterpreter->AllocateTensors() != kTfLiteOk){
        Serial.println("Speech rate: AllocateTensors failed");

        return false;
    }

    g_rateInput = g_rateInterpreter->input(0);
    g_rateOutput = g_rateInterpreter->output(0);

    if (!g_rateInput || !g_rateInput->type != kTfLiteFloat32 ||
        g_rateInput->bytes != 50 * 13 * sizeof(float) ||
        !g_rateInput->dims || g_rateInput->dims->size != 4 ||
        g_rateInput->dims->data[0] != 1 ||
        g_rateInput->dims->data[1] != 50 ||
        g_rateInput->dims->data[2] != 1 ||
        g_rateInput->dims->data[3] != 13) {

            Serial.println("Speech rate: expected float32 input [1,50,1,13]");

            return false;
    }

    if (!g_rateOutput || g_rateOutput->type != kTfLiteFloat32 ||
        g_rateOutput->bytes != sizeof(float) ||
        !g_rateOutput->dims || g_rateOutput->dims->size != 2 ||
        g_rateOutput->dims->data[0] != 1 ||
        g_rateOutput->dims->data[1] != 1) {

            Serial.println("Speech rate: expected float32 output [1,1]");

            return false;
    }

    for (size_t c = 0; c < AudioConfig::MFCC_COUNT; ++c) {

        if (!std::isfinite(g_rate_mean[c]) || !std::isfinite(g_rate_std[c]) || g_rate_std[c] <= 0.0f) {
            
            Serial.println("Speech rate: invalid normalization constants");
            
            return false;
        }
    }

    arenaUsed_ = g_rateInterpreter->arena_used_bytes();
    initialized_ = true;

    Serial.printf("Speech rate ready | model: %zu bytes | arena: %zu / %zu bytes\n", g_speech_rate_model_data_len, arenaUsed_, kTensorArenaSize);
    
    return true;
    
}


bool SpeechRateModelRunner::predict(
    const float features[AudioConfig::FEATURE_FRAME_COUNT][AudioConfig::MFCC_COUNT],
    float& outPaceSps,
    uint32_t& elapsedMs
) {
    outPaceSps = 0.0f;
    elapsedMs = 0;
    if (!initialized_ || !features) return false;

    const uint32_t start = millis();
    // Match training: per-coefficient standardization and clipping.
    // Write directly into this model's input tensor; never modify KWS features.
    for (size_t t = 0; t < AudioConfig::FEATURE_FRAME_COUNT; ++t) {
        for (size_t c = 0; c < AudioConfig::MFCC_COUNT; ++c) {
            const float v = (features[t][c] - g_rate_mean[c]) / g_rate_std[c];
            if (!std::isfinite(v)) {
                Serial.println("Speech rate: non-finite feature");
                return false;
            }
            g_rateInput->data.f[t * AudioConfig::MFCC_COUNT + c] =
                std::fmax(-8.0f, std::fmin(8.0f, v));
        }
    }

    const TfLiteStatus status = g_rateInterpreter->Invoke();
    elapsedMs = millis() - start;
    if (status != kTfLiteOk) {
        Serial.println("Speech rate: Invoke failed");
        return false;
    }

    const float pace = g_rateOutput->data.f[0];
    if (!std::isfinite(pace)) {
        Serial.println("Speech rate: non-finite output");
        return false;
    }

    outPaceSps = std::fmax(0.0f, pace);
    
    return true;
}