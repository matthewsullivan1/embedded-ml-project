#pragma once
#include <cstddef>
#include <cstdint>

namespace VisionModel {
constexpr int kSize = 96;
constexpr int kMaxClasses = 5;
// Must match the training/export script. Unknown is an explicitly trained class.
// A 4-class model (original, no looking_down) uses the first four labels unchanged.
constexpr const char* kLabels[] = {"front_facing", "arms_crossed", "turned_away", "unknown", "looking_down"};
constexpr bool supportsClassCount(size_t n) { return n == 4 || n == kMaxClasses; }
bool begin();
const char* status();
const char* preprocessing();
bool predict(const uint8_t* pixels, size_t count, int& label, float& confidence);
}
