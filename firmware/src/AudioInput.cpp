#include "AudioInput.h"
#include "AudioConfig.h"

bool AudioInput::begin() {
    i2s_.setPinsPdmRx(
        AudioConfig::ClockPin,
        AudioConfig::DataPin
    );

    return i2s_.begin(
        I2S_MODE_PDM_RX,
        AudioConfig::SampleRate,
        I2S_DATA_BIT_WIDTH_16BIT,
        I2S_SLOT_MODE_MONO
    );
}

size_t AudioInput::read(int16_t* destination, size_t count) {
    if (!destination || count == 0) {
        return 0;
    }

    size_t bytesRead = i2s_.readBytes(
        reinterpret_cast<char*>(destination),
        count * sizeof(int16_t)
    );

    return bytesRead / sizeof(int16_t);
}