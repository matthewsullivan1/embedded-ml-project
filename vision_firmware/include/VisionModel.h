#pragma once
#include <cstddef>
#include <cstdint>

namespace VisionModel {
constexpr int kSize = 96;
constexpr int kClasses = 4;
// Must match the training/export script. Unknown is an explicitly trained class.
constexpr const char* kLabels[] = {"front_facing", "arms_crossed", "turned_away", "unknown"};
bool begin();
const char* status();
const char* preprocessing();
bool predict(const uint8_t* pixels, size_t count, int& label, float& confidence);
}
