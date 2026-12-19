#include "HapticFeedback.h"
#include "HapticConfig.h"

#include <Arduino.h>
#include <Wire.h>

using HapticConfig::PULSE_MS;
using HapticConfig::GAP_MS;


namespace {

    // DRV2605L register addresses
    constexpr uint8_t REG_STATUS   = 0x00;
    constexpr uint8_t REG_MODE     = 0x01;
    constexpr uint8_t REG_LIBRARY  = 0x03;
    constexpr uint8_t REG_WAVESEQ1 = 0x04;
    constexpr uint8_t REG_WAVESEQ2 = 0x05;
    constexpr uint8_t REG_WAVESEQ3 = 0x06;
    constexpr uint8_t REG_GO       = 0x0C;
    constexpr uint8_t REG_OD_CLAMP = 0x17;
    constexpr uint8_t REG_FEEDBACK = 0x1A;
    constexpr uint8_t REG_CONTROL3 = 0x1D;


    // https://learn.adafruit.com/llm-agent-embodiment-kit/drv2605
    // link contains a list of various different effect IDs
    constexpr uint8_t EFFECT_SINGLE = 1;
    constexpr uint8_t EFFECT_DOUBLE = 10;
    constexpr uint8_t EFFECT_POP = 14;  // "Strong Buzz - 100%", played twice back to back

    // ERM open-loop voltage conversion
    constexpr uint32_t CLAMP_VALUE = HapticConfig::MOTOR_RATED_MV * 1000UL / 21590UL;

    static_assert(CLAMP_VALUE > 0 && CLAMP_VALUE <= 255, "invalid motor voltage configuration");


    bool writeRegister(uint8_t reg, uint8_t value) {

        // DRIVER_ADDRESS indicates DRV2605L
        Wire.beginTransmission(HapticConfig::DRIVER_ADDRESS);

        // Queue register address, value to write 
        Wire.write(reg);
        Wire.write(value);

        // Transmit queue to write value->reg
        return Wire.endTransmission() == 0;
    }


    bool readRegister(uint8_t reg, uint8_t& value) {

        // Queue target register address
        Wire.beginTransmission(HapticConfig::DRIVER_ADDRESS);
        Wire.write(reg);

        if (Wire.endTransmission(false) != 0) {
            return false;
        }

        // Read one byte & verify that one byte was read
        if (Wire.requestFrom(HapticConfig::DRIVER_ADDRESS, size_t{1}) != 1) {
            return false;
        }

        // Write value back to caller
        value = static_cast<uint8_t>(Wire.read());

        return true;
    }

}

bool HapticFeedback::begin() {
    initialized_ = false;
    playing_ = false;

    if constexpr (HapticConfig::USE_LED_STUB) {

        pinMode(HapticConfig::LED_PIN, OUTPUT);
        digitalWrite(HapticConfig::LED_PIN, HIGH);

        initialized_ = true;

    } else {

        if (!Wire.begin(HapticConfig::SDA_PIN, HapticConfig::SCL_PIN, HapticConfig::I2C_FREQUENCY)) {
            return false;
        }

        Wire.setTimeOut(10);

        delay(1);

        uint8_t status = 0;
        uint8_t feedback = 0;
        uint8_t control3 = 0;

        // status register bits 7:5 contain device ID 111 ? 
        // TI doc says it may be 101 
        if (!readRegister(REG_STATUS, status) || (status & 0xE0) != 0xE0) {
            return false;
        }

        // Write 0x00 to mode register to select trigger mode
        if (!writeRegister(REG_MODE, 0x00)) {
            return false;
        }

        delay(1);

        // Stop any previous effect
        if (!writeRegister(REG_GO, 0x00)) {
            return false;
        }

        // Read feedback configuration, clear bit 7 to select ERM actuator
        if (!readRegister(REG_FEEDBACK, feedback) || !writeRegister(REG_FEEDBACK, feedback & 0x7F)) {
            return false;
        }

        // Set 5 bits of control to enable ERM open-loop operation
        if (!readRegister(REG_CONTROL3, control3) || !writeRegister(REG_CONTROL3, control3 | 0x20)) {
            return false;
        }

        // Configure motor voltage
        if (!writeRegister(REG_OD_CLAMP, static_cast<uint8_t>(CLAMP_VALUE))) {
            return false;
        }

        // Select ERM waveform library
        initialized_ = writeRegister(REG_LIBRARY, HapticConfig::ERM_LIBRARY);
    }

    return initialized_;
}

bool HapticFeedback::playEffect(HapticEffect effect) {
    if (!initialized_) {
        return false;
    }

    update();

    if (!initialized_ || playing_) {
        return false;
    }

    uint8_t waveform;

    switch (effect) {
        case HapticEffect::SinglePulse:
            waveform = EFFECT_SINGLE;
            break;

        case HapticEffect::DoublePulse:
            waveform = EFFECT_DOUBLE;
            break;

        case HapticEffect::PopBuzz:
            waveform = EFFECT_POP;
            break;

        default:
            return false;
    }

    currentEffect_ = effect;

    if constexpr (HapticConfig::USE_LED_STUB) {

        startTime_ = millis();
        digitalWrite(HapticConfig::LED_PIN, LOW);

        playing_ = true;

        return true;

    } else {

        // Select waveform
        if (!writeRegister(REG_WAVESEQ1, waveform)) {
            return false;
        }

        // Pop repeats the strong buzz once (longest, strongest cue); others end after one waveform
        const bool pop = effect == HapticEffect::PopBuzz;
        if (!writeRegister(REG_WAVESEQ2, pop ? waveform : 0x00) ||
            !writeRegister(REG_WAVESEQ3, 0x00)) {
            return false;
        }

        // Start playback
        const bool started = writeRegister(REG_GO, 0x01);

        // Check playback on the next update, even if
        // the start transaction reported an error.
        playing_ = true;

        return started;
    }
}

void HapticFeedback::update() {
    if (!initialized_ || !playing_) {
        return;
    }

    if constexpr (HapticConfig::USE_LED_STUB) {

        const uint32_t elapsed = millis() - startTime_;

        using HapticConfig::PULSE_MS;
        using HapticConfig::GAP_MS;

        switch (currentEffect_) {

            case HapticEffect::SinglePulse:
                if (elapsed >= PULSE_MS) {
                    stop();
                }
                break;

            case HapticEffect::PopBuzz:
                if (elapsed >= HapticConfig::POP_MS) {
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

    } else {

        uint8_t go = 0;

        if (readRegister(REG_GO, go)) {
            playing_ = (go & 0x01) != 0;
        } else {
            // Disable feedback after a communication failure
            // rather than repeatedly blocking the inference task.
            initialized_ = false;
            playing_ = false;
            Serial.println("Haptic I2C communication failed");
        }
    }
}

void HapticFeedback::stop() {
    if (!initialized_) {
        return;
    }

    if constexpr (HapticConfig::USE_LED_STUB) {

        digitalWrite(HapticConfig::LED_PIN, HIGH);

    } else {

        if (!writeRegister(REG_GO, 0x00)) {
            initialized_ = false;
            playing_ = false;
            return;
        }
    }

    playing_ = false;
}

bool HapticFeedback::isPlaying() const {
    return playing_;
}

bool HapticFeedback::isReady() const {
    return initialized_;
}
