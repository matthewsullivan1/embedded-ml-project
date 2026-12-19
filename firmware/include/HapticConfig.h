#pragma once

#include <cstdint>

namespace HapticConfig {
    
    inline constexpr bool USE_LED_STUB = false;  // DRV2605L wired: SDA=5, SCL=6
    inline constexpr uint16_t MOTOR_RATED_MV = 3000;
    inline constexpr uint8_t ERM_LIBRARY = 1;

    // Temporarily stubbed with LED pin 
    inline constexpr int LED_PIN = 21;

    inline constexpr uint32_t PULSE_MS = 200;
    inline constexpr uint32_t GAP_MS = 150;
    inline constexpr uint32_t POP_MS = 800;  // LED stub: long solid "buzz" for the bubble pop

    // pins for DRV2605L controller
    inline constexpr int SDA_PIN = 5;
    inline constexpr int SCL_PIN = 6;

    inline constexpr uint8_t DRIVER_ADDRESS = 0x5A;
    inline constexpr uint32_t I2C_FREQUENCY = 100000;
}