#include <Arduino.h>
#include <esp_camera.h>
#include <esp_heap_caps.h>
#include <esp_system.h>
#include <img_converters.h>
#include <mbedtls/base64.h>
#include "PostureAlert.h"
#include "VisionModel.h"

namespace {
constexpr int kPreviewSize = 240;
constexpr size_t kBase64Cap = 48 * 1024;

bool cameraReady = false;
char bootId[17];
uint32_t sequence = 0;
uint32_t lastFrame = 0;
bool captureRequested = false;
bool streamVideo = true;
uint8_t gray96[VisionModel::kSize * VisionModel::kSize];
uint8_t* b64Buf = nullptr;

// XIAO ESP32-S3 user LED, active-low.
constexpr int kLedPin = 21;
PostureAlert postureAlert;

// Own task so the blink stays steady while a frame is captured/encoded/streamed.
// shortcut: PostureAlert fields are shared without a lock; a torn read can only skew one blink.
void postureLightTask(void*) {
    for (;;) {
        digitalWrite(kLedPin, postureAlert.ledOn(millis()) ? LOW : HIGH);
        vTaskDelay(pdMS_TO_TICKS(20));
    }
}

inline uint8_t rgb565ToGray(const uint8_t* px) {
    const uint16_t v = (static_cast<uint16_t>(px[0]) << 8) | px[1];
    const uint32_t r = ((v >> 11) & 0x1Fu) * 255u / 31u;
    const uint32_t g = ((v >> 5) & 0x3Fu) * 255u / 63u;
    const uint32_t b = (v & 0x1Fu) * 255u / 31u;
    return static_cast<uint8_t>((77u * r + 150u * g + 29u * b) >> 8);
}

void downsampleRgb565ToGray96(const uint8_t* rgb, int width, int height, uint8_t* dst) {
    const int stride = width * 2;
    for (int y = 0; y < VisionModel::kSize; ++y) {
        const int sy = (y * height) / VisionModel::kSize;
        const int sy2 = (sy + 1 < height) ? sy + 1 : sy;
        const uint8_t* row0 = rgb + sy * stride;
        const uint8_t* row1 = rgb + sy2 * stride;
        for (int x = 0; x < VisionModel::kSize; ++x) {
            const int sx = (x * width) / VisionModel::kSize;
            const int sx2 = (sx + 1 < width) ? sx + 1 : sx;
            const uint32_t sum =
                static_cast<uint32_t>(rgb565ToGray(row0 + sx * 2)) +
                static_cast<uint32_t>(rgb565ToGray(row0 + sx2 * 2)) +
                static_cast<uint32_t>(rgb565ToGray(row1 + sx * 2)) +
                static_cast<uint32_t>(rgb565ToGray(row1 + sx2 * 2));
            dst[y * VisionModel::kSize + x] = static_cast<uint8_t>(sum >> 2);
        }
    }
}

bool startCamera() {
    camera_config_t config = {};
    config.ledc_channel = LEDC_CHANNEL_0;
    config.ledc_timer = LEDC_TIMER_0;
    // Seeed XIAO ESP32-S3 Sense expansion-board camera wiring.
    config.pin_d0 = 15; config.pin_d1 = 17; config.pin_d2 = 18; config.pin_d3 = 16;
    config.pin_d4 = 14; config.pin_d5 = 12; config.pin_d6 = 11; config.pin_d7 = 48;
    config.pin_xclk = 10; config.pin_pclk = 13;
    config.pin_vsync = 38; config.pin_href = 47;
    config.pin_sccb_sda = 40; config.pin_sccb_scl = 39;
    config.pin_pwdn = -1; config.pin_reset = -1;
    config.xclk_freq_hz = 20000000;
    config.pixel_format = PIXFORMAT_RGB565;
    config.frame_size = FRAMESIZE_240X240;
    config.fb_location = CAMERA_FB_IN_PSRAM;
    config.fb_count = 1;
    config.grab_mode = CAMERA_GRAB_WHEN_EMPTY;
    return psramFound() && esp_camera_init(&config) == ESP_OK;
}

void report(const char* status, uint32_t captured, uint32_t age, uint32_t inference,
            int label = 3, float confidence = 0) {
    Serial.printf("@JSON {\"type\":\"vision\",\"schema\":1,\"source\":\"vision\","
                  "\"boot_id\":\"%s\",\"seq\":%lu,\"capture_ms\":%lu,\"capture_age_ms\":%lu,"
                  "\"inference_ms\":%lu,\"status\":\"%s\",\"state\":\"%s\",\"confidence\":%.4f,"
                  "\"preprocessing\":\"rgb565240-gray96-v1\",\"model_preprocessing\":\"%s\"}\n",
                  bootId, static_cast<unsigned long>(sequence++), static_cast<unsigned long>(captured),
                  static_cast<unsigned long>(age), static_cast<unsigned long>(inference), status,
                  VisionModel::kLabels[label], confidence, VisionModel::preprocessing());
}

void streamJpegPreview(const camera_fb_t* frame) {
    if (!streamVideo || !b64Buf || !Serial) return;
    uint8_t* jpgBuf = nullptr;
    size_t jpgLen = 0;
    if (!frame2jpg(const_cast<camera_fb_t*>(frame), 58, &jpgBuf, &jpgLen) || !jpgBuf || jpgLen == 0) {
        if (jpgBuf) free(jpgBuf);
        return;
    }
    size_t outLen = 0;
    if (mbedtls_base64_encode(b64Buf, kBase64Cap - 1, &outLen, jpgBuf, jpgLen) == 0 && outLen > 0) {
        b64Buf[outLen] = '\0';
        Serial.write("@JPG64 ", 7);
        Serial.write(b64Buf, outLen);
        Serial.write('\n');
    }
    free(jpgBuf);
}
}  // namespace

void setup() {
    Serial.begin(115200);
    snprintf(bootId, sizeof(bootId), "%08lx%08lx", static_cast<unsigned long>(esp_random()),
             static_cast<unsigned long>(esp_random()));
    b64Buf = static_cast<uint8_t*>(heap_caps_malloc(kBase64Cap, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT));
    cameraReady = startCamera();
    VisionModel::begin();
    pinMode(kLedPin, OUTPUT);
    digitalWrite(kLedPin, HIGH);
    xTaskCreate(postureLightTask, "posture_led", 2048, nullptr, 1, nullptr);
}

void loop() {
    while (Serial.available()) {
        int ch = Serial.read();
        if (ch == 'j') captureRequested = true;
        else if (ch == 'v') streamVideo = !streamVideo;
        else if (ch == 'p') postureAlert.update(true, millis());   // posture off: keep blinking
        else if (ch == 'q') postureAlert.update(false, millis());  // posture fixed: stop
    }
    if (!captureRequested && millis() - lastFrame < 140) { delay(2); return; }
    lastFrame = millis();
    if (!cameraReady) {
        report("camera_error", millis(), 0, 0);
        captureRequested = false;
        return;
    }
    // Discard a potentially queued old frame, then acquire a fresh one.
    camera_fb_t* old = esp_camera_fb_get();
    if (old) esp_camera_fb_return(old);
    camera_fb_t* frame = esp_camera_fb_get();
    const uint32_t captured = millis();
    if (!frame || frame->format != PIXFORMAT_RGB565 || frame->width != kPreviewSize ||
        frame->height != kPreviewSize || frame->len != static_cast<size_t>(kPreviewSize * kPreviewSize * 2)) {
        if (frame) esp_camera_fb_return(frame);
        report("camera_error", captured, 0, 0);
        captureRequested = false;
        return;
    }
    downsampleRgb565ToGray96(frame->buf, frame->width, frame->height, gray96);
    if (captureRequested) {
        // Dedicated capture client owns this port; stop Live Studio before collection.
        Serial.printf("@FRAME %u %u %u\n", static_cast<unsigned>(sizeof(gray96)),
                      VisionModel::kSize, VisionModel::kSize);
        Serial.write(gray96, sizeof(gray96));
        Serial.write('\n');
        captureRequested = false;
    } else {
        int label = 3;
        float confidence = 0;
        const uint32_t start = millis();
        bool ok = VisionModel::predict(gray96, sizeof(gray96), label, confidence);
        uint32_t inference = millis() - start;
        streamJpegPreview(frame);
        report(ok ? "ready" : VisionModel::status(), captured, millis() - captured, inference,
               ok ? label : 3, ok ? confidence : 0);
    }
    esp_camera_fb_return(frame);
}
