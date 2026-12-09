#include "../include/PostureAlert.h"
#include <cassert>

int main() {
    PostureAlert alert;
    assert(!alert.ledOn(0));                 // Off until the dashboard asks.
    alert.update(true, 1000);
    assert(alert.ledOn(1000));               // First beat lit immediately.
    assert(!alert.ledOn(1000 + PostureAlert::kBlinkMs));
    assert(alert.ledOn(1000 + 2 * PostureAlert::kBlinkMs));
    assert(!alert.ledOn(1000 + PostureAlert::kLeaseMs));  // Host gone: stop by itself.
    alert.update(true, 5000);
    alert.update(true, 5300);                // Refresh keeps the blink phase.
    assert(alert.ledOn(5500));
    assert(!alert.ledOn(5250 + 500));
    alert.update(false, 5600);
    assert(!alert.ledOn(5600));              // Fixed posture: off at once.
    alert.update(true, 0xffffff00u);         // millis() wrap.
    assert(alert.ledOn(0xffffff00u + 2 * PostureAlert::kBlinkMs));
}
