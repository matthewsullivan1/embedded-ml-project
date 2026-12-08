#include <Arduino.h>
#include <esp_camera.h>
#include <esp_system.h>
#include "VisionModel.h"

namespace {
bool cameraReady = false;
char bootId[17];
uint32_t sequence = 0;
uint32_t lastFrame = 0;
bool captureRequested = false;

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
    config.pixel_format = PIXFORMAT_GRAYSCALE;
    config.frame_size = FRAMESIZE_96X96;
    config.fb_location = CAMERA_FB_IN_PSRAM;
    config.fb_count = 1;
    config.grab_mode = CAMERA_GRAB_WHEN_EMPTY;
    return psramFound() && esp_camera_init(&config) == ESP_OK;
}

void report(const char* status, uint32_t captured, uint32_t age, uint32_t inference,
            int label = 3, float confidence = 0) {
    Serial.printf("@JSON {\"type\":\"vision\",\"schema\":1,\"source\":\"vision\","
                  "\"boot_id\":\"%s\",\"seq\":%lu,\"capture_ms\":%lu,\"capture_age_ms\":%lu,"
                  "\"inference_ms\":%lu,\"status\":\"%s\",\"state\":\"%s\",\"confidence\":%.4f}\n",
                  bootId, static_cast<unsigned long>(sequence++), static_cast<unsigned long>(captured),
                  static_cast<unsigned long>(age), static_cast<unsigned long>(inference), status,
                  VisionModel::kLabels[label], confidence);
}
}

void setup() {
    Serial.begin(115200);
    snprintf(bootId, sizeof(bootId), "%08lx%08lx", static_cast<unsigned long>(esp_random()),
             static_cast<unsigned long>(esp_random()));
    cameraReady = startCamera();
    VisionModel::begin();
}

void loop() {
    while (Serial.available()) {
        if (Serial.read() == 'j') captureRequested = true;
    }
    if (!captureRequested && millis() - lastFrame < 250) { delay(2); return; }
    lastFrame = millis();
    if (!cameraReady) {
        report("camera_error", millis(), 0, 0);
        captureRequested = false;
        return;
    }
    // Discard a potentially queued old frame, then acquire a new one.
    camera_fb_t* old = esp_camera_fb_get();
    if (old) esp_camera_fb_return(old);
    camera_fb_t* frame = esp_camera_fb_get();
    const uint32_t captured = millis();
    if (!frame || frame->format != PIXFORMAT_GRAYSCALE || frame->width != VisionModel::kSize ||
        frame->height != VisionModel::kSize || frame->len != VisionModel::kSize * VisionModel::kSize) {
        if (frame) esp_camera_fb_return(frame);
        report("camera_error", captured, 0, 0);
        captureRequested = false;
        return;
    }
    if (captureRequested) {
        // Dedicated capture client owns this port; stop Live Studio before collection.
        Serial.printf("@FRAME %u %u %u\n", static_cast<unsigned>(frame->len), frame->width, frame->height);
        Serial.write(frame->buf, frame->len);
        Serial.write('\n');
        captureRequested = false;
    } else {
        int label = 3;
        float confidence = 0;
        const uint32_t start = millis();
        bool ok = VisionModel::predict(frame->buf, frame->len, label, confidence);
        uint32_t inference = millis() - start;
        report(ok ? "ready" : VisionModel::status(), captured, millis() - captured, inference,
               ok ? label : 3, ok ? confidence : 0);
    }
    esp_camera_fb_return(frame);
}
