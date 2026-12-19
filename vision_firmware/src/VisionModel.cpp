#include "VisionModel.h"
#include <Arduino.h>
#include <cmath>

#if __has_include("vision_model_data.h")
#include "vision_model_data.h"
#ifndef VISION_MODEL_PREPROCESSING
#define VISION_MODEL_PREPROCESSING "unversioned"
#endif
#include <ESP_TF.h>
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/schema/schema_generated.h"
#include <esp_heap_caps.h>

namespace {
tflite::MicroMutableOpResolver<8> resolver;
tflite::MicroInterpreter* interpreter = nullptr;
TfLiteTensor* input = nullptr;
TfLiteTensor* output = nullptr;
size_t classCount = 0;
const char* modelStatus = "model_error";
}

bool VisionModel::begin() {
    const auto* model = tflite::GetModel(g_vision_model_data);
    if (model->version() != TFLITE_SCHEMA_VERSION) {
        Serial.printf("VisionModel schema mismatch: %lu\n", static_cast<unsigned long>(model->version()));
        return false;
    }
    if (resolver.AddConv2D() != kTfLiteOk || resolver.AddDepthwiseConv2D() != kTfLiteOk ||
        resolver.AddMaxPool2D() != kTfLiteOk || resolver.AddMean() != kTfLiteOk ||
        resolver.AddFullyConnected() != kTfLiteOk || resolver.AddSoftmax() != kTfLiteOk ||
        resolver.AddReshape() != kTfLiteOk || resolver.AddQuantize() != kTfLiteOk) {
        Serial.println("VisionModel op resolver registration failed");
        return false;
    }
    constexpr size_t arenaSize = 256 * 1024;
    auto* arena = static_cast<uint8_t*>(heap_caps_malloc(arenaSize, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT));
    if (!arena) {
        Serial.println("VisionModel PSRAM arena allocation failed");
        return false;
    }
    static tflite::MicroInterpreter instance(model, resolver, arena, arenaSize);
    interpreter = &instance;
    if (interpreter->AllocateTensors() != kTfLiteOk) {
        Serial.println("VisionModel AllocateTensors failed");
        return false;
    }
    input = interpreter->input(0);
    output = interpreter->output(0);
    if (input->type != kTfLiteInt8 || input->dims->size != 4 || input->dims->data[0] != 1 ||
        input->dims->data[1] != kSize || input->dims->data[2] != kSize || input->dims->data[3] != 1 ||
        output->type != kTfLiteInt8 || !supportsClassCount(output->bytes) ||
        !std::isfinite(input->params.scale) || input->params.scale <= 0 ||
        !std::isfinite(output->params.scale) || output->params.scale <= 0) {
        Serial.println("VisionModel tensor shape/quantization validation failed");
        return false;
    }
    classCount = output->bytes;
    Serial.printf("VisionModel ready | classes=%zu | arena_used=%zu / %zu bytes\n",
                  classCount, interpreter->arena_used_bytes(), arenaSize);
    modelStatus = "ready";
    return true;
}

const char* VisionModel::status() { return modelStatus; }
const char* VisionModel::preprocessing() { return VISION_MODEL_PREPROCESSING; }

bool VisionModel::predict(const uint8_t* pixels, size_t count, int& label, float& confidence) {
    if (!interpreter || modelStatus[0] != 'r' || count != kSize * kSize) return false;
    for (size_t i = 0; i < count; ++i) {
        int value = static_cast<int>(std::round((pixels[i] / 255.0f) / input->params.scale)) + input->params.zero_point;
        input->data.int8[i] = static_cast<int8_t>(value < -128 ? -128 : (value > 127 ? 127 : value));
    }
    if (interpreter->Invoke() != kTfLiteOk) { modelStatus = "model_error"; return false; }
    label = 3;
    confidence = 0;
    for (size_t i = 0; i < classCount; ++i) {
        float probability = (output->data.int8[i] - output->params.zero_point) * output->params.scale;
        if (!std::isfinite(probability)) return false;
        if (probability > confidence) { label = static_cast<int>(i); confidence = probability; }
    }
    confidence = fminf(1.0f, fmaxf(0.0f, confidence));
    return true;
}
#else
bool VisionModel::begin() { return false; }
const char* VisionModel::status() { return "model_missing"; }
const char* VisionModel::preprocessing() { return "missing"; }
bool VisionModel::predict(const uint8_t*, size_t, int&, float&) { return false; }
#endif
