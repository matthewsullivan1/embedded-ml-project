#include "CoachScore.h"
#include <cassert>

using P = CoachScore::Posture;

// Feed the scorer every 100 ms from t0 to t1 (inclusive).
static void run(CoachScore& s, uint32_t t0, uint32_t t1, bool active, bool voice, float fluency, P posture) {
    for (uint32_t t = t0; t <= t1; t += 100) {
        s.setPosture(posture, t);
        s.tick(t, active, voice, fluency);
    }
}

int main() {
    // Body = % of speaking time in good position; speech = time-weighted fluency.
    CoachScore s;
    run(s, 0, 2000, true, true, 80.0f, P::Good);
    assert(s.speech() == -1 && s.body() == -1 && s.combined() == -1);  // < 3 s measured
    run(s, 2100, 4000, true, true, 80.0f, P::Good);
    run(s, 4100, 8000, true, true, 60.0f, P::Bad);
    assert(s.body() >= 48 && s.body() <= 52);
    assert(s.speech() >= 68 && s.speech() <= 72);
    assert(s.combined() >= 58 && s.combined() <= 62);

    // Silence (beyond the 1.5 s hold) and unknown posture are not counted.
    CoachScore q;
    run(q, 0, 4000, true, true, 90.0f, P::Good);
    run(q, 4100, 5500, true, false, 90.0f, P::Good);     // short pause: still speaking
    run(q, 5600, 15000, true, false, 10.0f, P::Bad);     // real silence: ignored
    run(q, 15100, 20000, true, true, 90.0f, P::Unknown); // camera can't tell: body skips it
    assert(q.body() == 100 && q.speech() == 90);

    // Posture expires if the laptop stops refreshing it.
    CoachScore e;
    e.setPosture(P::Bad, 0);
    for (uint32_t t = 0; t <= 6000; t += 100) e.tick(t, true, true, 90.0f);
    assert(e.body() == 0 || e.body() == -1);
    assert(e.postureAlert(6000, true) == false);  // stale: never blink

    // Pause keeps the score, End freezes it as final, next start resets.
    CoachScore f;
    run(f, 0, 6000, true, true, 90.0f, P::Good);
    run(f, 6100, 9000, false, true, 10.0f, P::Bad);      // paused: not counted
    assert(f.speech() == 90 && f.body() == 100 && !f.final());
    f.end();
    run(f, 9100, 9500, false, true, 10.0f, P::Bad);
    assert(f.final() && f.combined() == 95);
    run(f, 9600, 10000, true, true, 50.0f, P::Good);
    assert(!f.final() && f.speech() == -1);

    // Posture light: speaking + cues allowed + bad for >= 1 s; off as soon as fixed.
    CoachScore a;
    a.setPosture(P::Bad, 0);
    a.tick(0, true, true, 90.0f);
    assert(!a.postureAlert(0, true));
    a.setPosture(P::Bad, 1000);
    a.tick(1000, true, true, 90.0f);
    assert(a.postureAlert(1000, true));
    assert(!a.postureAlert(1000, false));  // observe mode / no session: no light
    a.setPosture(P::Good, 1100);
    assert(!a.postureAlert(1100, true));
    a.setPosture(P::Bad, 1200);
    assert(!a.postureAlert(1200, true));   // onset restarts after a fix
    a.setPosture(P::Bad, 2300);
    assert(a.postureAlert(2300, true));
    a.tick(5000, true, false, 90.0f);
    a.setPosture(P::Bad, 5000);
    assert(!a.postureAlert(5000, true));   // not speaking for > 1.5 s

    // millis() wrap keeps working.
    CoachScore w;
    run(w, 0xFFFFF000u, 0xFFFFFF00u, true, true, 70.0f, P::Good);
    run(w, 0, 3000, true, true, 70.0f, P::Good);
    assert(w.speech() == 70 && w.body() == 100);
}
