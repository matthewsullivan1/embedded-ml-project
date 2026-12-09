#include "CoachingGate.h"
#include <cassert>

int main() {
    CoachingGate gate;
    assert(!gate.allows(0, true));
    assert(gate.allows(0, false)); // Standalone mode before a dashboard connects.
    gate.updateSession(false, 10);
    assert(!gate.allows(10, false));
    gate.updateSession(true, 100);
    assert(gate.allows(3099, false));
    assert(!gate.allows(3100, false));
    assert(!gate.allows(200, true));
    gate.updateSession(true, 4000);
    gate.updateSession(false, 4001);
    assert(!gate.allows(4001, false));
    gate.updateSession(true, 0xffffff00u);
    assert(gate.allows(200, false));
    assert(!gate.allows(3000, false));
}
