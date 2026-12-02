#include "utils.h"
#include "AudioConfig.h"

#include <cmath>

/*
Pre-processing 

- pre emphasis to amplify hi freq 
- framing 
- windowing
- fourier transform
- mel filter banks 
- mean normalized MFCC
*/

using AudioConfig::ALPHA;
using AudioConfig::PI_F;


// Normalize PCM audio values from samples over [-1,1], perform pre-emphasis, write to float array 
void preEmphasis(const int16_t* samples, float* output, size_t len, float& previousSample){

    // len should always be AudioConfig::CAPTURE_SIZE

    for(size_t i = 1; i < len; i++){
        float current = samples[i] / 32768.0f;

        output[i] = current - ALPHA * previousSample;
    }
}

void generateHammingWindow(float* window, size_t count){

    for (size_t i = 0; i < count; i++){
        window[i] = .54f - .46f * cosf(2.0f * PI_F * i / (count - 1));
    }
}

void applyWindow(const float* frame, const float* window, float* out, size_t count){
    
    for (size_t i = 0; i < count; i++){
        out[i] = frame[i] * window[i];
    }
}