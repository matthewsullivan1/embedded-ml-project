#pragma once

#include <cstdint>

#include "ModelRunner.h"
#include "PersonalAdapter.h"
#include "SpeechCoach.h"

struct PaceTelemetry {
    const char* profileId;
    float livePaceSps;
    float baselinePaceSps;
    bool hasBaseline;
    bool calibratingPace;
    uint8_t paceCalPct;
    const char* paceTip;  // "OK", "TOO FAST", "TOO SLOW"
    float noiseFloor;
};

// Standalone Wi-Fi SoftAP + HTTP web dashboard hosted directly on the ESP32-S3.
// Any phone or laptop can join SSID "ESP32-SpeakingCoach" and open http://192.168.4.1
// with zero USB cable or companion PC script required.
class WifiDashboard {
public:
    static constexpr const char* kApSsid = "ESP32-SpeakingCoach";
    static constexpr const char* kApPass = "coach1234";

    using CommandHandler = void (*)(char cmd);

    bool begin(CommandHandler onCommand);

    // Update the latest telemetry snapshot (called on Core 0 after each inference)
    void updateTelemetry(
        const CoachSnapshot& snap,
        const float probs[ModelRunner::kNumClasses],
        const AdapterStatus& adapterStatus,
        const PaceTelemetry& pace,
        uint32_t inferenceMs,
        uint32_t dmaOverflows,
        bool hasPreFillerHead
    );

    // Update calibration progress while PersonalAdapter is capturing samples
    void updateCalibration(const AdapterStatus& adapterStatus, const char* profileId);

    // Service synchronous HTTP requests on Core 0; slow clients can delay inference.
    void handleClient();

private:
    bool started_ = false;
    CommandHandler onCommand_ = nullptr;
    char statusJson_[1024] = "{\"ready\":false}";

    void handleRoot();
    void handleStatus();
    void handleCmd();
};
