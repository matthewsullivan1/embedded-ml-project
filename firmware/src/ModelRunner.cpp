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
tflite::MicroMutableOpResolver<9> g_opResolver;
tflite::MicroInterpreter* g_interpreter = nullptr;
TfLiteTensor* g_inputTensor = nullptr;
TfLiteTensor* g_probsTensor = nullptr;
TfLiteTensor* g_preFillerTensor = nullptr;
TfLiteTensor* g_embeddingTensor = nullptr;

uint32_t computeModelFingerprint(const unsigned char* data, size_t len) {
    uint32_t hash = 2166136261u;
    for (size_t i = 0; i < len; i++) {
        hash ^= static_cast<uint32_t>(data[i]);
        hash *= 16777619u;
    }
    hash ^= static_cast<uint32_t>(len);
    hash *= 16777619u;
    hash ^= static_cast<uint32_t>((ModelRunner::kNumClasses << 16) | ModelRunner::kEmbeddingDim);
    hash *= 16777619u;
    return (hash == 0u) ? 1u : hash;
}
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

    if (g_opResolver.AddQuantize() != kTfLiteOk ||
        g_opResolver.AddConv2D() != kTfLiteOk ||
        g_opResolver.AddDepthwiseConv2D() != kTfLiteOk ||
        g_opResolver.AddMaxPool2D() != kTfLiteOk ||
        g_opResolver.AddMean() != kTfLiteOk ||
        g_opResolver.AddFullyConnected() != kTfLiteOk ||
        g_opResolver.AddSoftmax() != kTfLiteOk ||
        g_opResolver.AddLogistic() != kTfLiteOk ||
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

    // Match outputs by byte size so flatbuffer ordering does not matter
    g_probsTensor = nullptr;
    g_preFillerTensor = nullptr;
    g_embeddingTensor = nullptr;
    const size_t numOutputs = g_interpreter->outputs_size();
    for (size_t i = 0; i < numOutputs; i++) {
        TfLiteTensor* t = g_interpreter->output(i);
        if (t->type == kTfLiteFloat32 && t->bytes == kNumClasses * sizeof(float)) {
            g_probsTensor = t;
        } else if (t->type == kTfLiteFloat32 && t->bytes == sizeof(float)) {
            g_preFillerTensor = t;
        } else if (t->type == kTfLiteFloat32 && t->bytes == kEmbeddingDim * sizeof(float)) {
            g_embeddingTensor = t;
        }
    }

    if (!g_probsTensor || !g_embeddingTensor) {
        Serial.printf(
            "Missing expected outputs (found %zu outputs, probs=%s, emb=%s)\n",
            numOutputs,
            g_probsTensor ? "ok" : "missing",
            g_embeddingTensor ? "ok" : "missing"
        );
        return false;
    }

    hasPreFillerHead_ = (g_preFillerTensor != nullptr);
    modelFingerprint_ = computeModelFingerprint(g_model_data, g_model_data_len);
    arenaUsed_ = g_interpreter->arena_used_bytes();
    initialized_ = true;
    
    Serial.printf(
        "Model ready | size: %zu bytes | fp: 0x%08lx | arena used: %zu / %zu bytes | outputs: probs(4) + %semb(64)\n",
        g_model_data_len,
        static_cast<unsigned long>(modelFingerprint_),
        arenaUsed_,
        kTensorArenaSize,
        hasPreFillerHead_ ? "pre_filler(1) + " : ""
    );


    return true;
}

bool ModelRunner::predict(
    const float features[AudioConfig::FEATURE_FRAME_COUNT][AudioConfig::MFCC_COUNT],
    float outProbs[kNumClasses],
    float outEmbedding[kEmbeddingDim],
    float& outPreFillerRisk,
    uint32_t& elapsedMs
) {
    if (!initialized_ || !g_interpreter || !g_inputTensor || !g_probsTensor || !g_embeddingTensor) {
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

    memcpy(outProbs, g_probsTensor->data.f, kNumClasses * sizeof(float));
    memcpy(outEmbedding, g_embeddingTensor->data.f, kEmbeddingDim * sizeof(float));
    outPreFillerRisk = g_preFillerTensor ? g_preFillerTensor->data.f[0] : 0.0f;
    return true;
}

size_t ModelRunner::arenaUsedBytes() const {
    return arenaUsed_;
}
