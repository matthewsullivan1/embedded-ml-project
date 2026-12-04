#pragma once

#include <cstddef>
#include <cstdint>
#include <ESP_I2S.h>

class Microphone {
public:
    bool begin();
    size_t read(int16_t* destination, size_t count);
    
    void getDmaInfo();
    bool registerOverflowCallback();
    void printOverflowStats();
    uint32_t getOverflowCount();

    esp_err_t getLastError();

    


private:
    I2SClass i2s_;

    uint32_t overflowCount_ = 0;
    uint32_t droppedBytes_ = 0;

    portMUX_TYPE overflowMux_ = portMUX_INITIALIZER_UNLOCKED;

    static bool IRAM_ATTR onOverflow(
        i2s_chan_handle_t handle,
        i2s_event_data_t* event,
        void* userContext
    );
};