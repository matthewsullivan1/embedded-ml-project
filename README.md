# embedded-ml-project

See the [firmware and dashboard guide](firmware/README.md) for current startup
instructions, interface source files, RAM optimization notes, and host checks.

# firmware/
Root directory for PlatformIO project. Contains platformio.ini & source code for collecting and preprocessing audio samples.

## src/

### main.cpp
Defines `setup()` and `loop()`. Setup initializes the model, profiles, Wi-Fi dashboard, inference task, and microphone. Core 1 reads `HOP_SIZE` (320) PCM samples per iteration and extracts features. Core 0 performs inference and serves HTTP/serial commands. See the firmware guide for the complete data flow.

### Microphone.cpp
Implementations for `Microphone` class.

### utils.cpp
Implementations for audio preprocessing utility functions defined in utils.h.

## include/

### AudioConfig.h
Defines constants for `AudioConfig` namespace used for audio sample collection & preprocessing.

### Microphone.h
Defines public and private members for `Microphone` class.

### utils.h
Declarations for audio preprocessing utility functions.
