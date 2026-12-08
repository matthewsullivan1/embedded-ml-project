#pragma once

#include <cstdint>

namespace HapticConfig {
    
    // Temporarily stubbed with LED pin 
    inline constexpr int LED_PIN = 21;

    inline constexpr uint32_t PULSE_MS = 200;
    inline constexpr uint32_t GAP_MS = 150;

    // pins for DRV2605L controller
    inline constexpr int SDA_PIN = 5;
    inline constexpr int SCL_PIN = 6;

    inline constexpr uint8_t DRIVER_ADDRESS = 0x5A;
    inline constexpr uint32_t I2C_FREQUENCY = 100000;
}