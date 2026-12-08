#include "HapticFeedback.h"
#include "HapticConfig.h"

#include <Arduino.h>

using HapticConfig::PULSE_MS;
using HapticConfig::GAP_MS;

// eventually this will need to initialize an i2c instance and configure 
// the DRV2605L
bool HapticFeedback::begin() {
    pinMode(HapticConfig::LED_PIN, OUTPUT);
    digitalWrite(HapticConfig::LED_PIN, HIGH);

    initialized_ = true;
    playing_ = false;

    return true;
}

bool HapticFeedback::playEffect(HapticEffect effect) {

    if (!initialized_) {
        return false;
    }

    update();

    if (playing_) {
        return false;
    }

    currentEffect_ = effect;
    startTime_ = millis();
    playing_ = true;

    digitalWrite(HapticConfig::LED_PIN, LOW);

    return true;
}

void HapticFeedback::update() {

    if (!playing_) {
        return;
    }

    const uint32_t elapsed = millis() - startTime_;

    switch (currentEffect_) {
        case HapticEffect::SinglePulse:
            if (elapsed >= PULSE_MS) {
                stop();
            }
            break;

        case HapticEffect::DoublePulse:
            if (elapsed < PULSE_MS) {
                digitalWrite(HapticConfig::LED_PIN, LOW);
            } else if (elapsed < PULSE_MS + GAP_MS) {
                digitalWrite(HapticConfig::LED_PIN, HIGH);
            } else if (elapsed < 2 * PULSE_MS + GAP_MS) {
                digitalWrite(HapticConfig::LED_PIN, LOW);
            } else {
                stop();
            }
            break;
    }
}

void HapticFeedback::stop() {
    if (!initialized_) {
        return;
    }

    digitalWrite(HapticConfig::LED_PIN, HIGH);
    playing_ = false;
}

bool HapticFeedback::isPlaying() const {
    return playing_;
}
