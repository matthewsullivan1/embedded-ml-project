#pragma once

#include <cmath>
#include <cstddef>

// Logging only: host tests exercise the real DSP and coaching implementations.
struct HostSerial {
    template <typename... Args> void printf(const char*, Args...) const {}
    void println(const char*) const {}
};
inline HostSerial Serial;
