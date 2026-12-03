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


int16_t samples[CAPTURE_SIZE];        // Raw PCM audio samples from microphone.read()

float processedSamples[CAPTURE_SIZE]; // Normalized + preemphasized PCM data
float previousSample = 0.0f;          // Updates to most recent previous sample

float frame[FRAME_SIZE];              // Subset/frame of captured samples
float hammingWindow[FRAME_SIZE];	  // Hamming window coefficients
float windowedFrame[FRAME_SIZE]; 	  // hamming window application result. Needs its own array since the frames overlap, so we can't write over the frame data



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

	// populate hamming window array
	generateHammingWindow(hammingWindow, FRAME_SIZE);
}


void loop() {

	static uint32_t lastOverflowPrint = 0;  // Counter 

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

	// We now operate over frames of 480 entries of processedSamples[] at a time, and move forward by 320 entries to create overlapping frames
	for (size_t offset = 0; offset + FRAME_SIZE <= count; offset += HOP_SIZE){

		// Pointer to beginning of frame
		const float* frame = processedSamples + offset; 

		// Apply hamming window
		applyWindow(frame, hammingWindow, windowedFrame, FRAME_SIZE);

		// FFT:
		// Pad windowedFrame to 512 bytes 
		// apply Cooley–Tukey FFT algorithm

		// Mel Filter Banks

		// Mean Normalized MFCC

		// Write back results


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