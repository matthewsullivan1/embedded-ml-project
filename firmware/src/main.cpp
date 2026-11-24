#include <Arduino.h>
#include <cmath>

#include "AudioInput.h"
#include "AudioConfig.h"

AudioInput microphone;

// Set to 320 samples, w/ freq of 16khz, so this corresponds to 20ms of audio
int16_t samples[AudioConfig::BlockSamples];

void setup() {
    Serial.begin(115200);

    if (!microphone.begin()) {
        Serial.println("Microphone initialization failed");

        while (true) {
            delay(1000);
        }
    }

    Serial.println("Microphone initialized");
}

void loop() {
    // Read 20ms of PCM audio -- at most 320 samples
    // Reuse the memory 
    size_t count = microphone.read(
        samples,
        AudioConfig::BlockSamples
    );

    if (count == 0) {
        return;
    }

    // Compute RMS amplitude
    double sumSquares = 0.0;

    for (size_t i = 0; i < count; i++) {
        double sample = static_cast<double>(samples[i]);
        sumSquares += sample * sample;
    }

    double rms = sqrt(sumSquares / count);

    // Print approximately every 200 ms
    static uint32_t lastPrint = 0;

    if (millis() - lastPrint >= 200) {
        Serial.printf("RMS: %.2f\n", rms);
        lastPrint = millis();
    }
}