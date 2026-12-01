#include <Arduino.h>
#include <cmath>

#include "Microphone.h"
#include "AudioConfig.h"
#include "utils.h"

Microphone microphone;

// Constants defined in AudioConfig.h under namespace AudioConfig
using AudioConfig::SAMPLE_RATE;
using AudioConfig::CAPTURE_SIZE;
using AudioConfig::FRAME_SIZE;
using AudioConfig::HOP_SIZE;

/*
Pre-processing 

- pre emphasis to amplify hi freq 
- framing 
- windowing
- fourier transform
- mel filter banks 
- mean normalized MFCC
*/



// Pre emphasis 
// samples[n] = samples[n] - alpha * samples[n-1]

// Set to 320 samples, w/ freq of 16khz, so this corresponds to 20ms of audio
int16_t samples[CAPTURE_SIZE];
float processedSamples[CAPTURE_SIZE];
float previousSample = 0.0f;

void setup() {
    Serial.begin(115200);
    delay(5000);

    if (!microphone.begin()) {
        Serial.println("Microphone initialization failed");

        while (true) {
            delay(1000);
        }
    }
    Serial.println("Microphone initialized");

    if (!microphone.registerOverflowCallback()){
      Serial.println("Failed to register DMA overflow callback");
    }

    microphone.getDmaInfo();
}

void loop() {
  static uint32_t lastRmsPrint = 0;
  static uint32_t lastOverflowPrint = 0;

    size_t count = microphone.read(samples, CAPTURE_SIZE);

    if (count == 0) {
      return;
    }

    // Preprocess audio
    if (count == CAPTURE_SIZE){
      preEmphasis(samples, processedSamples, count, previousSample);
    }

    // Compute RMS amplitude
    double sumSquares = 0.0;

    for (size_t i = 0; i < count; i++) {
        double sample = static_cast<double>(processedSamples[i]);
        sumSquares += sample * sample;
    }

    double rms = sqrt(sumSquares / count);

    uint32_t now = millis();

    // Print RMS amplitude every 200ms
    if (now - lastRmsPrint >= 200) {
        Serial.printf("RMS: %.2f\t%d\n", rms, count);
        lastRmsPrint = now;
    }

    // Print DMA overflow statistics every 5 seconds
    if (now - lastOverflowPrint >= 5000) {
        microphone.printOverflowStats();
        lastOverflowPrint = now;
    }
}