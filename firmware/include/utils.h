#pragma once


#include <cstdint>
#include <cstddef>


void preEmphasis(const int16_t* samples, float* output, size_t len, float& previousSample);