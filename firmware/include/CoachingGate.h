#pragma once
#include <stdint.h>

// A connected dashboard owns coaching until reboot. Loss of its lease mutes cues.
// Without a dashboard, the existing standalone observation/coaching switch works.
class CoachingGate {
public:
    static constexpr uint32_t kLeaseMs = 3000;
    void updateSession(bool active, uint32_t now) {
        managed_ = true;
        active_ = active;
        refreshedAt_ = now;
    }
    bool sessionActive(uint32_t now) const {
        return !managed_ || (active_ && uint32_t(now - refreshedAt_) < kLeaseMs);
    }
    bool allows(uint32_t now, bool observation) const {
        return !observation && sessionActive(now);
    }
    bool managed() const { return managed_; }
private:
    bool managed_ = false;
    bool active_ = false;
    uint32_t refreshedAt_ = 0;
};
