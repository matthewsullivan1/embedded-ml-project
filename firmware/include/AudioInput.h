#pragma once

#include <cstddef>
#include <cstdint>
#include <ESP_I2S.h>

class AudioInput {
public:
    bool begin();
    size_t read(int16_t* destination, size_t count);

private:
    I2SClass i2s_;
};