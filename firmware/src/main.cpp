#include <Arduino.h>
#include <cmath>
#include <cstring>


#include "Microphone.h"
#include "AudioConfig.h"
#include "utils.h"

Microphone microphone;

// Constants defined in AudioConfig.h under namespace AudioConfig
using AudioConfig::SAMPLE_RATE;
using AudioConfig::CAPTURE_SIZE;
using AudioConfig::FRAME_SIZE;
using AudioConfig::HOP_SIZE;
using AudioConfig::FFT_SIZE;
using AudioConfig::SPECTRUM_SIZE;
using AudioConfig::MEL_FILTER_COUNT;
using AudioConfig::MFCC_COUNT;
using AudioConfig::FEATURE_FRAME_COUNT;


// Collection of arrays to store intermediate results
// Could possibly optimize some out with in place operations
// However this only uses 15% of the total ram
int16_t samples[CAPTURE_SIZE];        // Raw PCM audio samples from microphone.read()
float processedSamples[CAPTURE_SIZE + FRAME_SIZE - 1]; // Normalized + preemphasized PCM data
size_t retainedSamples = 0;
float previousSample = 0.0f;          // Updates to most recent previous sample
float hammingWindow[FRAME_SIZE];	  // Hamming window coefficients
float windowedFrame[FFT_SIZE]; 	  	  // stores hamming window application + real component of FFT
float fftImag[FFT_SIZE];			  // stores imaginary component of FFT
uint16_t reversedBits[FFT_SIZE];	  // reversed bit values of each indice of FFT_SIZE
float twiddleReal[FFT_SIZE / 2];	  // LUT for real twiddle factors
float twiddleImag[FFT_SIZE / 2];	  // LUT for imaginary twiddle factors
float powerSpectrum[SPECTRUM_SIZE];   // intermediate array for power spectrum bins
MelFilter melFilters[MEL_FILTER_COUNT];
float melWeights[SPECTRUM_SIZE * 2];
float melEnergies[MEL_FILTER_COUNT];
float dctLUT[MFCC_COUNT * MEL_FILTER_COUNT];
float mfcc[MFCC_COUNT];
float featureBuffer[FEATURE_FRAME_COUNT][MFCC_COUNT]; // ring buffer for 1s of continuous audio

size_t featureWriteIndex = 0;
size_t featureCount = 0;

void setup() {

	generateHammingWindow(hammingWindow, FRAME_SIZE);
	generateBitReversalLUT(reversedBits, FFT_SIZE);
	generateTwiddleLUT(twiddleReal, twiddleImag, FFT_SIZE);
	generateMelFilterBank(melFilters, melWeights);
	generateDctLUT(dctLUT);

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

static void appendFeatureVector(const float* features) {

    memcpy(featureBuffer[featureWriteIndex], features, MFCC_COUNT * sizeof(float));

    featureWriteIndex = (featureWriteIndex + 1) % FEATURE_FRAME_COUNT;

    if (featureCount < FEATURE_FRAME_COUNT) {
        featureCount++;
    }
}

static void printFeatureStats() {

    if (featureCount < FEATURE_FRAME_COUNT) {
        Serial.printf("Filling feature buffer: %zu / %zu\n",
                      featureCount, FEATURE_FRAME_COUNT);
        return;
    }

    size_t invalidCount = 0;

    float minC0 = INFINITY;
    float maxC0 = -INFINITY;

    for (size_t i = 0; i < FEATURE_FRAME_COUNT; i++) {

        for (size_t j = 0; j < MFCC_COUNT; j++) {

            if (!std::isfinite(featureBuffer[i][j])) {
                invalidCount++;
            }
        }

        minC0 = fminf(minC0, featureBuffer[i][0]);
        maxC0 = fmaxf(maxC0, featureBuffer[i][0]);
    }

    Serial.printf(
        "Features: %zu x %zu | Write index: %zu | "
        "Invalid: %zu | C0 range: [%.2f, %.2f]\n",
        featureCount,
        MFCC_COUNT,
        featureWriteIndex,
        invalidCount,
        minC0,
        maxC0
    );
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
	preEmphasis(samples, processedSamples + retainedSamples, count, previousSample);
	
	size_t totalSamples = retainedSamples + count; 
	size_t offset = 0;


	// We now operate over frames of 480 entries of processedSamples[] at a time, and move forward by 320 entries to create overlapping frames
	for (; offset + FRAME_SIZE <= totalSamples; offset += HOP_SIZE){

		// Pointer to beginning of frame
		const float* frame = processedSamples + offset; 

		// Apply hamming window
		applyWindow(frame, hammingWindow, windowedFrame, FRAME_SIZE);

		// Zero pad up to FFT_SIZE
		for (size_t i = FRAME_SIZE; i < FFT_SIZE; i++){
			windowedFrame[i] = 0.0f;
		}

		// Initialize imaginary components
		for (size_t i = 0; i < FFT_SIZE; i++){
			fftImag[i] = 0.0f;
		}

		bitReversePermutation(windowedFrame, fftImag, reversedBits, FFT_SIZE);
		fftButterflies(windowedFrame, fftImag, twiddleReal, twiddleImag, FFT_SIZE);
    	computePowerSpectrum(windowedFrame, fftImag, powerSpectrum, SPECTRUM_SIZE);
		applyMelFilterBank(powerSpectrum, melFilters, melWeights, melEnergies);
		logCompress(melEnergies, MEL_FILTER_COUNT);
		computeMFCC(melEnergies, dctLUT, mfcc);

		appendFeatureVector(mfcc);
	}

	retainedSamples = totalSamples - offset;
	memmove(processedSamples, processedSamples + offset, retainedSamples * sizeof(float));


	uint32_t now = millis();

	// Print DMA overflow statistics every 5 seconds
	// Note that we may want to reset processedSamples and previousSample state if DMA overflow occurs, since 
	// it indicates a discontinuity in the captured audio
	if (now - lastOverflowPrint >= 500) {
		microphone.printOverflowStats();

		printFeatureStats();

		lastOverflowPrint = now;
	}
}