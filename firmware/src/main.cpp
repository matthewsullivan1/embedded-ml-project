#include <Arduino.h>
#include <cmath>
#include <cstring>


#include "Microphone.h"
#include "AudioConfig.h"
#include "utils.h"
#include "FeatureExtractor.h"
#include "MelFilter.h"
#include "SessionMetrics.h"
#include "SpeakerProfile.h"
#include "FeedbackPolicy.h"

Microphone microphone;
FeatureExtractor featureExtractor;

// One manually selected, RAM-only speaker profile for this prototype.
SpeakerProfile speakerProfile;
SessionMetrics practiceSession;
FeedbackPolicy feedbackPolicy;
bool sessionActive = false;
uint32_t sessionStartedMs = 0;

void handleCommand(const char* command) {
    if (strcmp(command, "start") == 0) {
        if (sessionActive) {
            Serial.println("Practice already active; timer unchanged.");
            return;
        }
        sessionStartedMs = millis();
        practiceSession.begin(false); // No filler model connected yet.
        sessionActive = true;
        Serial.println("Practice started. Filler detector unavailable.");
    } else if (strcmp(command, "stop") == 0) {
        if (!sessionActive) {
            Serial.println("No active practice session.");
            return;
        }
        const uint32_t elapsedMs = millis() - sessionStartedMs;
        const SessionSummary summary = practiceSession.finish(elapsedMs);
        sessionActive = false;

        // Compare against history BEFORE changing it.
        const Feedback feedback = feedbackPolicy.evaluate(speakerProfile, summary);
        const bool updated = speakerProfile.update(summary);
        Serial.printf("Practice stopped. Duration: %.1f seconds.\n", elapsedMs / 1000.0);
        if (feedback.status == FeedbackStatus::Unavailable) {
            Serial.println("Filler feedback unavailable (missing detector, audio gap, or session too short).");
        } else if (feedback.status == FeedbackStatus::Calibrating) {
            Serial.printf("Calibration session recorded: %u/%u.\n",
                          static_cast<unsigned>(speakerProfile.acceptedSessions),
                          static_cast<unsigned>(SpeakerProfile::CalibrationSessions));
        } else {
            Serial.printf("Fillers/min: %.1f; difference from baseline: %+.1f.\n",
                          feedback.sessionFillersPerMinute, feedback.differenceFromBaseline);
        }
        Serial.println(updated ? "Profile updated in RAM." : "Profile unchanged.");
    } else {
        Serial.println("Commands: start, stop (press Enter to send).");
    }
}

void pollSerialCommands() {
    static char command[32];
    static size_t length = 0;
    static bool tooLong = false;

    // Bound work per audio-loop iteration. Never wait for a newline.
    for (unsigned budget = 0; budget < 32 && Serial.available() > 0; ++budget) {
        const int incoming = Serial.read();
        if (incoming < 0) break;
        const char ch = static_cast<char>(incoming);
        if (ch == '\n' || ch == '\r') {
            if (tooLong) {
                Serial.println("Command too long. Use start or stop.");
            } else if (length > 0) {
                command[length] = '\0';
                handleCommand(command);
            }
            length = 0;
            tooLong = false;
        } else if (!tooLong) {
            if (length < sizeof(command) - 1) {
                command[length++] = ch;
            } else {
                tooLong = true; // Discard the WHOLE line, including its suffix.
            }
        }
    }
}

using AudioConfig::CAPTURE_SIZE;


// Collection of arrays to store intermediate results
// Could possibly optimize some out with in place operations
// However this only uses 15% of the total ram
int16_t samples[CAPTURE_SIZE];        // Raw PCM audio samples from microphone.read()

void setup() {
	
    Serial.begin(115200);
    speakerProfile.speakerId = 1;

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

        if (sessionActive) practiceSession.markAudioGap();
        pollSerialCommands();

		return;
	}

	if (count == 0) {

        if (sessionActive) practiceSession.markAudioGap();
        pollSerialCommands();
		return;
	}

	// Under normal circumstances microphone.read() will block sequential instructions from executing if
	// CAPTURE_SIZE bytes are not ready to be read from the DMA buffer. So we should always expect count
	// (bytes read from microphone.read()) to be equal to CAPTURE_SIZE. This branch indicates some error 
	// occured in microphone.read() and caused it to return early 

	if (count != CAPTURE_SIZE){

        if (sessionActive) practiceSession.markAudioGap();
		esp_err_t err = microphone.getLastError();

		Serial.printf("Partial read: %zu / %zu\n", count, CAPTURE_SIZE);
		Serial.printf("I2S error: %s (0x%x)\n", esp_err_to_name(err), (unsigned)err);
	}

    // Check capture errors first so a stop command cannot accept a damaged session.
    pollSerialCommands();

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
