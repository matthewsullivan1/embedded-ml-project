# embedded-ml-project

# firmware/
Root directory for Platformio project. Contains platformio.ini & source code for collecting and preprocessing audio samples

## src/

### main.cpp
Defines `setup()` and `loop()`. Setup is executed on boot, loop is executed repeatedly after. Setup initializes the `Microphone` instance with `microphone.begin()` (where `microphone` is an instance of `Microphone`), and registers a DMA overflow callback. On each iteration of loop, we read `CAPTURE_SIZE` raw PCM audio samples into the `samples` array, where each entry is a 16 bit signed integer. Note that `CAPTURE_SIZE` is defined in the `AudioConfig` namespace. `microphone.read()` transfers the audio data via DMA which incurs a near zero CPU overhead. 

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