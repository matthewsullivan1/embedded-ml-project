# embedded-ml-project

# firmware/
Root directory for Platformio project. Contains platformio.ini & source code for collecting and preprocessing audio samples

## src/

### main.cpp
Defines setup() and loop(). Setup() is executed on boot, loop() is the main loop that is executed after setup() returns. Samples is a global array of a size defined by the parameters inside the AudioConfig namespace, defined in AudioConfig.h. It is for the initial raw PCM audio collected by calling microphone.read(). 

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