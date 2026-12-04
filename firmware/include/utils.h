#pragma once

#include <cstdint>
#include <cstddef>

#include "MelFilter.h"

void preEmphasis(const int16_t* samples, float* output, size_t len, float& previousSample);
void applyWindow(const float* frame, const float* window, float* out, size_t count);
void fft(float* real, float* imag, size_t count);
void bitReversePermutation(float* real, float* imag, const uint16_t* indices, size_t count);
void fftButterflies(float* real, float* imag, const float* twiddleReal, const float* twiddleImag, size_t count);
void computePowerSpectrum(const float* real, const float* imag, float* output, size_t count);
void applyMelFilterBank(const float* powerSpectrum, const MelFilter* filters, const float* weights, float* output);
void logCompress(float* energies, size_t count);
void computeMFCC(const float* logMelEnergies, const float* dctLUT, float* output);

// Stateless
void generateDctLUT(float* lut);
void generateMelFilterBank(MelFilter* filters, float* weights);
void generateTwiddleLUT(float* real, float* imag, size_t count);
uint16_t reverseBits(uint16_t i);
void generateBitReversalLUT(uint16_t* indices, size_t count);
void generateHammingWindow(float* window, size_t count);
float hzToMel(float frequency);
float melToHz(float mel);