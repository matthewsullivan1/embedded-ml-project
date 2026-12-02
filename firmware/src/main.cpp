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

int16_t samples[CAPTURE_SIZE];        // Raw PCM audio samples stored here

float processedSamples[CAPTURE_SIZE]; // Normalized + preemphasis
float previousSample = 0.0f;          // Updates to most recent previous sample

float frame[FRAME_SIZE];              // Frame of captured samples



void setup() {
    Serial.begin(115200);

    if (!microphone.begin()) {
        Serial.println("Microphone initialization failed");

        while (true) {
            delay(1000);
        }
    }

    // Note that any blocking operation after this point may cause DMA overflow to be reported, even if 
    // the operation was before the main audio collection loop started

    // debug
    // microphone.getDmaInfo();

    if (!microphone.registerOverflowCallback()){
      Serial.println("Failed to register DMA overflow callback");
          while (true) {
            delay(1000);
          }
    }
}


void loop() {
  static uint32_t lastRmsPrint = 0;
  static uint32_t lastOverflowPrint = 0;

  // The microphone DMA buffer is 2880 bytes, which is about 90ms of audio. CAPTURE_SIZE is 
  size_t count = microphone.read(samples, CAPTURE_SIZE);

  if (count == 0) {
    return;
  }

  // Under normal circumstances microphone.read() will block sequential instructions from executing if
  // CAPTURE_SIZE bytes are not ready to be read from the DMA buffer. So we should always expect count
  // (bytes read from microphone.read()) to be equal to CAPTURE_SIZE. This branch indicates some error 
  // occured in microphone.read() and caused it to return early 

  if (count != CAPTURE_SIZE){
    esp_err_t err = microphone.getLastError();

    Serial.printf("Partial read: %zu / %zu\n", count, CAPTURE_SIZE);
    Serial.printf("I2S error: %s (0x%x)\n", esp_err_to_name(err), (unsigned)err);
  }

  // Normalize amplitude values & perform pre emphasis to amplify higher frequencies
  preEmphasis(samples, processedSamples, count, previousSample);
  
  // We now operate over frames of 480 entries of processedSamples[] at a time, and move + 320 entries after each iteration
  for (size_t offset = 0; offset + FRAME_SIZE <= count; offset += HOP_SIZE){

    // Pointer to beginning of frame
    const float* frame = processedSamples + offset; 

    // Remaining pre processing pipeline happens here

  }


  uint32_t now = millis();

  // Print DMA overflow statistics every 5 seconds
  // Note that we may want to reset processedSamples and previousSample state if DMA overflow occurs, since 
  // it indicates a discontinuity in the captured audio
  if (now - lastOverflowPrint >= 5000) {
    microphone.printOverflowStats();
    lastOverflowPrint = now;
  }
}