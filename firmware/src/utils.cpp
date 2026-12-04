#include "utils.h"
#include "AudioConfig.h"

#include <cmath>
#include <iostream>
#include <utility>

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

    for(size_t i = 0; i < len; i++){
        float current = samples[i] / 32768.0f;

        output[i] = current - ALPHA * previousSample;
        previousSample = current; 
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

void fft(float* real, float* imag, size_t count){

}

uint16_t reverseBits(uint16_t i) {

    i = ((i >> 1) & 0x5555u) | ((i & 0x5555u) << 1);    //  Swap adjacent bits :       0123 4567 89ab cdef -> 1032 5476 98ba dcef
    i = ((i >> 2) & 0x3333u) | ((i & 0x3333u) << 2);    //  Swap adjacent bit pairs:   1032 5476 98ba dcef -> 3210 7654 ba98 fedc
    i = ((i >> 4) & 0x0F0Fu) | ((i & 0x0F0Fu) << 4);    //  Swap adjacent nibbles:     3210 7654 ba98 fedc -> 7654 3210 fedc ba98
    i = (i >> 8) | (i << 8);                            //  Swap adjacent bytes:       7654 3210 fedc ba98 -> fedc ba98 7654 3210

    // Shift to discard bits we dont need
    return i >> AudioConfig::FFT_REVERSE_SHIFT;
}

void generateBitReversalLUT(uint16_t* indices, size_t count){

    for(size_t i = 0; i < count; i++){
        indices[i] = reverseBits(static_cast<uint16_t>(i));
    }
}

void bitReversePermutation(float* real, float* imag, const uint16_t* indices, size_t count){
    for(size_t i = 0; i < count; i++){
        
        uint16_t j = indices[i];

        if (j > i){
            std::swap(real[i], real[j]);
            std::swap(imag[i], imag[j]);
        }
    }
}

void generateTwiddleLUT(float* real, float* imag, size_t count) {

    for(size_t k = 0; k < count / 2; k++){
        
        float angle = -2.0f * AudioConfig::PI_F * k / count;

        real[k] = cosf(angle);
        imag[k] = sinf(angle);
    }
}


void fftButterflies(float* real, float* imag, const float* twiddleReal, const float* twiddleImag, size_t count) {

    for (size_t m = 2; m <= count; m *= 2) {

        size_t half = m / 2;
        size_t stride = count / m;

        for (size_t start = 0; start < count; start += m) {

            for (size_t k = 0; k < half; k++) {

                size_t i = start + k;
                size_t j = i + half;

                size_t twiddleIndex = k * stride;

                float wr = twiddleReal[twiddleIndex];
                float wi = twiddleImag[twiddleIndex];

                float tr = wr * real[j] - wi * imag[j];
                float ti = wr * imag[j] + wi * real[j];

                float ar = real[i];
                float ai = imag[i];

                real[i] = ar + tr;
                imag[i] = ai + ti;

                real[j] = ar - tr;
                imag[j] = ai - ti;
            }
        }
    }
}

void computePowerSpectrum(const float* real, const float* imag, float* output, size_t count) {

    for (size_t k = 0; k < count; k++) {
        output[k] = real[k] * real[k] + imag[k] * imag[k];
    }
}


float hzToMel(float frequency) {
    return 2595.0f * log10f(1.0f + frequency / 700.0f);
}

float melToHz(float mel) {
    return 700.0f * (powf(10.0f, mel / 2595.0f) - 1.0f);
}

void generateMelFilterBank(MelFilter* filters, float* weights) {

    float melMin = hzToMel(AudioConfig::MEL_MIN_FREQ);
    float melMax = hzToMel(AudioConfig::MEL_MAX_FREQ);

    float melStep = (melMax - melMin) / (AudioConfig::MEL_FILTER_COUNT + 1);

    float frequencies[AudioConfig::MEL_FILTER_COUNT + 2];

    for (size_t i = 0; i < AudioConfig::MEL_FILTER_COUNT + 2; i++) {

        frequencies[i] = melToHz(melMin + i * melStep);
    }

    size_t weightIndex = 0;

    for (size_t m = 0; m < AudioConfig::MEL_FILTER_COUNT; m++) {

        float left   = frequencies[m];
        float center = frequencies[m + 1];
        float right  = frequencies[m + 2];

        filters[m].weightOffset = weightIndex;
        filters[m].binCount = 0;
        filters[m].startBin = 0;

        for (size_t k = 0; k < AudioConfig::SPECTRUM_SIZE; k++) {

            float frequency =
                static_cast<float>(k) * AudioConfig::SAMPLE_RATE / AudioConfig::FFT_SIZE;

            if (frequency <= left || frequency >= right) {
                continue;
            }

            float weight;

            if (frequency <= center) {
                weight = (frequency - left) / (center - left);
            } else {
                weight = (right - frequency) / (right - center);
            }

            // Record the first frequency bin covered by this filter
            if (filters[m].binCount == 0) {
                filters[m].startBin = k;
            }

            weights[weightIndex++] = weight;

            filters[m].binCount++;
        }
    }
}

void applyMelFilterBank(const float* powerSpectrum, const MelFilter* filters, const float* weights, float* output) {

    for (size_t m = 0; m < AudioConfig::MEL_FILTER_COUNT; m++) {

        const MelFilter& filter = filters[m];

        float energy = 0.0f;

        for (size_t k = 0; k < filter.binCount; k++) {
            energy += powerSpectrum[filter.startBin + k] * weights[filter.weightOffset + k];
        }

        output[m] = energy;
    }
}

void logCompress(float* energies, size_t count) {

    for (size_t i = 0; i < count; i++) {
        energies[i] = logf(fmaxf(energies[i], 1e-10f));
    }
}

void generateDctLUT(float* lut) {

    for (size_t n = 0; n < AudioConfig::MFCC_COUNT; n++) {

        for (size_t m = 0; m < AudioConfig::MEL_FILTER_COUNT; m++) {

            float angle = PI_F * n * (m + 0.5f) / AudioConfig::MEL_FILTER_COUNT;

            lut[n * AudioConfig::MEL_FILTER_COUNT + m] = cosf(angle);
        }
    }
}

void computeMFCC(const float* logMelEnergies, const float* dctLUT, float* output) {

    for (size_t n = 0; n < AudioConfig::MFCC_COUNT; n++) {

        float sum = 0.0f;

        for (size_t m = 0; m < AudioConfig::MEL_FILTER_COUNT; m++) {

            sum += logMelEnergies[m] * dctLUT[n * AudioConfig::MEL_FILTER_COUNT + m];
        }

        output[n] = sum;
    }
}

