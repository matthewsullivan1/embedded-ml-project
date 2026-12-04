#pragma once


#include <cstdint>
#include <cstddef>

struct MelFilter {
    size_t startBin;
    size_t binCount;
    size_t weightOffset;
};

void preEmphasis(const int16_t* samples, float* output, size_t len, float& previousSample);

void generateHammingWindow(float* window, size_t count);

void applyWindow(const float* frame, const float* window, float* out, size_t count);

void fft(float* real, float* imag, size_t count);

uint16_t reverseBits(uint16_t i);

void generateBitReversalLUT(uint16_t* indices, size_t count);

void bitReversePermutation(float* real, float* imag, const uint16_t* indices, size_t count);

void generateTwiddleLUT(float* real, float* imag, size_t count);

void fftButterflies(float* real, float* imag, const float* twiddleReal, const float* twiddleImag, size_t count);

void computePowerSpectrum(const float* real, const float* imag, float* output, size_t count);

float hzToMel(float frequency);

float melToHz(float mel);

void generateMelFilterBank(MelFilter* filters, float* weights);

void applyMelFilterBank(const float* powerSpectrum, const MelFilter* filters, const float* weights, float* output);

void logCompress(float* energies, size_t count);

void generateDctLUT(float* lut);

void computeMFCC(const float* logMelEnergies, const float* dctLUT, float* output);