#pragma once

#include <cmath>
#include <cstdarg>
#include <cstddef>
#include <cstdint>

namespace HostTestStub {
inline uint32_t g_mockMillis = 0;
inline void setMillis(uint32_t ms) { g_mockMillis = ms; }
inline void advanceMillis(uint32_t delta) { g_mockMillis += delta; }
}  // namespace HostTestStub

inline uint32_t millis() { return HostTestStub::g_mockMillis; }

class MockSerial {
public:
    explicit operator bool() const { return false; }
    int availableForWrite() const { return 256; }
    int printf(const char*, ...) const { return 0; }
    int print(const char*) const { return 0; }
    int println(const char* = "") const { return 0; }
};

inline MockSerial Serial;
