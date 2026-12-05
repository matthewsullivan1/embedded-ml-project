#include "ModelRunner.h"

#include <Arduino.h>
#include <cstring>

#include <ESP_TF.h>
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/schema/schema_generated.h"

#include "model_data.h"

namespace {
alignas(16) uint8_t g_tensorArena[ModelRunner::kTensorArenaSize];
tflite::MicroMutableOpResolver<8> g_opResolver;
tflite::MicroInterpreter* g_interpreter = nullptr;
TfLiteTensor* g_inputTensor = nullptr;
TfLiteTensor* g_outputTensor = nullptr;
}  // namespace

bool ModelRunner::begin() {
    const tflite::Model* model = tflite::GetModel(g_model_data);
    if (model->version() != TFLITE_SCHEMA_VERSION) {
        Serial.printf(
            "Model schema version %lu != supported %d\n",
            static_cast<unsigned long>(model->version()),
            TFLITE_SCHEMA_VERSION
        );
        return false;
    }

    // Register the exact 8 ops inside model_data.h
    if (g_opResolver.AddQuantize() != kTfLiteOk ||
        g_opResolver.AddConv2D() != kTfLiteOk ||
        g_opResolver.AddDepthwiseConv2D() != kTfLiteOk ||
        g_opResolver.AddMaxPool2D() != kTfLiteOk ||
        g_opResolver.AddMean() != kTfLiteOk ||
        g_opResolver.AddFullyConnected() != kTfLiteOk ||
        g_opResolver.AddSoftmax() != kTfLiteOk ||
        g_opResolver.AddDequantize() != kTfLiteOk) {
        Serial.println("Failed to register TFLite Micro operators");
        return false;
    }

    static tflite::MicroInterpreter staticInterpreter(
        model,
        g_opResolver,
        g_tensorArena,
        kTensorArenaSize
    );
    g_interpreter = &staticInterpreter;

    if (g_interpreter->AllocateTensors() != kTfLiteOk) {
        Serial.println("TFLite AllocateTensors() failed");
        return false;
    }

    g_inputTensor = g_interpreter->input(0);
    g_outputTensor = g_interpreter->output(0);
    arenaUsed_ = g_interpreter->arena_used_bytes();

    const size_t expectedInputBytes =
        AudioConfig::FEATURE_FRAME_COUNT * AudioConfig::MFCC_COUNT * sizeof(float);
    if (g_inputTensor->type != kTfLiteFloat32 || g_inputTensor->bytes != expectedInputBytes) {
        Serial.printf(
            "Unexpected input tensor (type=%d, bytes=%zu, expected=%zu)\n",
            static_cast<int>(g_inputTensor->type),
            g_inputTensor->bytes,
            expectedInputBytes
        );
        return false;
    }

    if (g_outputTensor->type != kTfLiteFloat32 ||
        g_outputTensor->bytes != kNumClasses * sizeof(float)) {
        Serial.printf(
            "Unexpected output tensor (type=%d, bytes=%zu)\n",
            static_cast<int>(g_outputTensor->type),
            g_outputTensor->bytes
        );
        return false;
    }

    initialized_ = true;
    Serial.printf(
        "Model ready | size: %zu bytes | arena used: %zu / %zu bytes\n",
        g_model_data_len,
        arenaUsed_,
        kTensorArenaSize
    );
    return true;
}

bool ModelRunner::predict(
    const float features[AudioConfig::FEATURE_FRAME_COUNT][AudioConfig::MFCC_COUNT],
    float outProbs[kNumClasses],
    uint32_t& elapsedMs
) {
    if (!initialized_ || !g_interpreter || !g_inputTensor || !g_outputTensor) {
        return false;
    }

    const size_t inputBytes =
        AudioConfig::FEATURE_FRAME_COUNT * AudioConfig::MFCC_COUNT * sizeof(float);
    memcpy(g_inputTensor->data.f, features, inputBytes);

    const uint32_t startMs = millis();
    const TfLiteStatus status = g_interpreter->Invoke();
    elapsedMs = millis() - startMs;

    if (status != kTfLiteOk) {
        Serial.println("TFLite Invoke() failed");
        return false;
    }

    memcpy(outProbs, g_outputTensor->data.f, kNumClasses * sizeof(float));
    return true;
}

size_t ModelRunner::arenaUsedBytes() const {
    return arenaUsed_;
}
