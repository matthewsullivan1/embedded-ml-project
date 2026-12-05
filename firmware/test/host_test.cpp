#include <cassert>
#include <cstdint>
#include <limits>

#include "SpeechMetrics.h"
#include "CoachingEngine.h"

static void fill(int16_t* samples, size_t count, int16_t value) {
    for (size_t i = 0; i < count; ++i) samples[i] = value;
}

int main() {
    int16_t samples[1600];
    SpeechMetrics metrics;
    metrics.begin(0);
    fill(samples, 1600, 10);
    metrics.update(samples, 1600, 0);
    metrics.update(samples, 1600, 1100);
    assert(!metrics.calibrating());
    assert(metrics.noiseFloor() == 10.0f);

    fill(samples, 1600, 1000);
    metrics.update(samples, 1600, 1200);
    assert(metrics.talking());
    metrics.update(samples, 1600, 1800);
    fill(samples, 1600, 10);
    metrics.update(samples, 1600, 1900);
    fill(samples, 1600, 1000);
    metrics.update(samples, 1600, 2700);
    assert(metrics.lastHesitationMs() == 800);

    SpeechMetrics delayed;
    delayed.begin(0);
    fill(samples, 1600, 10);
    delayed.update(samples, 1600, 1100);
    assert(delayed.calibrating());
    assert(delayed.noiseFloor() == 0.0f);
    delayed.update(samples, 1600, 2100);
    assert(!delayed.calibrating());
    assert(delayed.noiseFloor() == 10.0f);
    assert(!delayed.talking());

    SpeechMetrics boundary;
    boundary.begin(0);
    boundary.update(samples, 1600, 1000);
    assert(!boundary.calibrating());
    assert(boundary.noiseFloor() == 10.0f);

    CoachingEngine fast;
    assert(fast.begin("fast"));
    assert(fast.startCalibration(0));
    for (uint32_t second = 1; second <= 60; ++second) {
        fast.update(second * 1000, 5.0f, 100.0f);
    }
    assert(fast.baseline().syllablesPerSecond == 5.0f);
    assert(fast.canCoach(12000));
    fast.markCoached(12000);
    assert(!fast.canCoach(23999));
    assert(fast.canCoach(24000));
    fast.end();
    CoachingEngine fastLoaded;
    assert(fastLoaded.begin("fast"));
    assert(fastLoaded.baseline().syllablesPerSecond == 5.0f);

    CoachingEngine invalid;
    assert(!invalid.begin("teammate_marissa"));
    assert(!fastLoaded.update(25000, std::numeric_limits<float>::quiet_NaN(), 1.0f));

    CoachingEngine slow;
    assert(slow.begin("slow"));
    assert(slow.startCalibration(0));
    for (uint32_t second = 1; second <= 60; ++second) {
        slow.update(second * 1000, 2.0f, 60.0f);
    }
    assert(slow.baseline().syllablesPerSecond == 2.0f);
    assert(fastLoaded.baseline().syllablesPerSecond != slow.baseline().syllablesPerSecond);
    assert(slow.rollingPaceSum() <= 60.0f);

    CoachingEngine rolling;
    assert(rolling.begin("rolling"));
    rolling.startCalibration(0);
    rolling.update(1000, 1.0f, 10.0f);
    rolling.update(31000, 9.0f, 90.0f);
    assert(rolling.rollingPaceSum() == 9.0f);

    CoachingEngine overlapping;
    assert(overlapping.begin("overlap"));
    assert(overlapping.startCalibration(0));
    overlapping.update(2000, 2.0f, 20.0f);
    overlapping.update(31000, 3.0f, 30.0f);
    assert(overlapping.rollingPaceSum() == 5.0f);
    assert(overlapping.rollingLoudnessSum() == 50.0f);

    CoachingEngine unopened;
    assert(!unopened.startCalibration(0));
    assert(!unopened.update(60000, 1.0f, 10.0f));
    assert(unopened.begin("reused"));
    assert(unopened.startCalibration(0));
    unopened.update(1000, 1.0f, 10.0f);
    unopened.markCoached(1000);
    unopened.end();
    assert(unopened.begin("newprofile"));
    assert(!unopened.calibrating());
    assert(unopened.rollingPaceSum() == 0.0f);
    assert(unopened.canCoach(12000));

    CoachingEngine failedSave;
    assert(failedSave.begin("failed"));
    assert(failedSave.startCalibration(0));
    Preferences::failWrites(true);
    assert(!failedSave.update(60000, 4.0f, 40.0f));
    assert(failedSave.calibrating());
    assert(failedSave.baseline().samples == 0);
    Preferences::failWrites(false);
    assert(failedSave.update(60001, 4.0f, 40.0f));
    assert(failedSave.baseline().samples == 2);
    return 0;
}
