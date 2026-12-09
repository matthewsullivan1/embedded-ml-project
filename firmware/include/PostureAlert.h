#pragma once
#include <stdint.h>

// Dashboard-driven posture light. The host refreshes it while posture is off;
// if refreshes stop (laptop gone, server crash) the blinking ends by itself.
class PostureAlert {
public:
    static constexpr uint32_t kLeaseMs = 1500;
    static constexpr uint32_t kBlinkMs = 250;
    void update(bool on, uint32_t now) {
        if (on && !active(now)) since_ = now;  // Restart phase so the first beat is lit.
        on_ = on;
        refreshedAt_ = now;
    }
    bool ledOn(uint32_t now) const {
        return active(now) && (uint32_t(now - since_) / kBlinkMs) % 2 == 0;
    }
private:
    bool active(uint32_t now) const { return on_ && uint32_t(now - refreshedAt_) < kLeaseMs; }
    bool on_ = false;
    uint32_t since_ = 0;
    uint32_t refreshedAt_ = 0;
};
