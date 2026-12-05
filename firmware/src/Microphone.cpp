#include "Microphone.h"
#include "AudioConfig.h"
#include <driver/i2s_common.h>

bool Microphone::begin() {
    i2s_.setPinsPdmRx(
        AudioConfig::ClockPin,
        AudioConfig::DataPin
    );

    return i2s_.begin(
        I2S_MODE_PDM_RX,
        AudioConfig::SAMPLE_RATE,
        I2S_DATA_BIT_WIDTH_16BIT,
        I2S_SLOT_MODE_MONO
    );
}

size_t Microphone::read(int16_t* destination, size_t count) {
    if (!destination || count == 0) {
        return 0;
    }

    size_t bytesRead = i2s_.readBytes(
        reinterpret_cast<char*>(destination),
        count * sizeof(int16_t)
    );

    return bytesRead / sizeof(int16_t);
}


void Microphone::getDmaInfo(){
    i2s_chan_info_t info{};

    esp_err_t res = i2s_channel_get_info(i2s_.rxChan(), &info);

    if (res == ESP_OK) {
        Serial.printf("Total DMA buffer size: %u bytes\n", (unsigned)info.total_dma_buf_size);
    } else {
        Serial.println("Failed to retrieve I2S channel information");
    }
}

bool IRAM_ATTR Microphone::onOverflow(i2s_chan_handle_t handle, i2s_event_data_t* event, void* userContext){

    auto* mic = static_cast<Microphone*>(userContext);

    portENTER_CRITICAL_ISR(&mic->overflowMux_);

    mic->overflowCount_++;
    mic->droppedBytes_ += event->size;

    portEXIT_CRITICAL_ISR(&mic->overflowMux_);

    return false;
}

bool Microphone::registerOverflowCallback(){
    
    auto channel = i2s_.rxChan();

    if(i2s_channel_disable(channel) != ESP_OK){
        return false;
    }

    i2s_event_callbacks_t callbacks{};
    callbacks.on_recv_q_ovf = onOverflow;

    esp_err_t res = i2s_channel_register_event_callback(
        channel, 
        &callbacks, 
        this
    );

    esp_err_t enableRes = i2s_channel_enable(channel);

    return res == ESP_OK && enableRes == ESP_OK;
}

void Microphone::printOverflowStats(){
    
    portENTER_CRITICAL(&overflowMux_);

    uint32_t overflows = overflowCount_;
    uint32_t bytes = droppedBytes_;

    portEXIT_CRITICAL(&overflowMux_);

    Serial.printf(
        "DMA overflows: %u | Dropped samples: %u | Lost audio: %.2f ms\n",
        (unsigned)overflows,
        (unsigned)(bytes / sizeof(int16_t)),
        bytes / 32.0f
    );


}

uint32_t Microphone::overflowCount() {
    portENTER_CRITICAL(&overflowMux_);
    uint32_t overflows = overflowCount_;
    portEXIT_CRITICAL(&overflowMux_);
    return overflows;
}

esp_err_t Microphone::getLastError(){
    return static_cast<esp_err_t>(i2s_.lastError());
}