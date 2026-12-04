#pragma once

#include <cstddef>

struct MelFilter {
    size_t startBin;
    size_t binCount;
    size_t weightOffset;
};