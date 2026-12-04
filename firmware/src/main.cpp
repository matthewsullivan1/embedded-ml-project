#include <Arduino.h>
#include <cmath>
#include <cstring>


#include "Microphone.h"
#include "AudioConfig.h"
#include "utils.h"
#include "FeatureExtractor.h"
#include "MelFilter.h"

Microphone microphone;
FeatureExtractor featureExtractor;

using AudioConfig::CAPTURE_SIZE;


// Collection of arrays to store intermediate results
// Could possibly optimize some out with in place operations
// However this only uses 15% of the total ram
int16_t samples[CAPTURE_SIZE];        // Raw PCM audio samples from microphone.read()

void setup() {
	
    Serial.begin(115200);

	featureExtractor.begin();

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

	static uint32_t lastStatPrint = 0;

	size_t count = microphone.read(samples, CAPTURE_SIZE);
	
	static uint32_t lastOverflowCount = 0;
	uint32_t overflowCount = microphone.getOverflowCount();

	if (overflowCount != lastOverflowCount) {

		featureExtractor.reset();
		lastOverflowCount = overflowCount;

		return;
	}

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

	featureExtractor.process(samples, count);

	uint32_t now = millis();

	// Print DMA overflow statistics every 5 seconds
	// Note that we may want to reset processedSamples and previousSample state if DMA overflow occurs, since 
	// it indicates a discontinuity in the captured audio
	if (now - lastStatPrint >= 500) {

		microphone.printOverflowStats();

		featureExtractor.printFeatureStats();

		lastStatPrint = now;
	}
}