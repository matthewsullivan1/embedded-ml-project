#pragma once


#include <cstdint>
#include <cstddef>


void preEmphasis(const int16_t* samples, float* output, size_t len, float& previousSample);

void generateHammingWindow(float* window, size_t count);

void applyWindow(const float* frame, const float* window, float* out, size_t count);