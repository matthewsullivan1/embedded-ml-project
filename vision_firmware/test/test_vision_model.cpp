#include "../include/VisionModel.h"
#include <cassert>
#include <cstring>

int main() {
    // The original 4-class model and the new 5-class looking_down model both load.
    assert(VisionModel::supportsClassCount(4));
    assert(VisionModel::supportsClassCount(5));
    assert(!VisionModel::supportsClassCount(3));
    assert(!VisionModel::supportsClassCount(6));
    // A 4-class model's outputs map onto the first four labels unchanged.
    const char* original[] = {"front_facing", "arms_crossed", "turned_away", "unknown"};
    for (int i = 0; i < 4; ++i) assert(std::strcmp(VisionModel::kLabels[i], original[i]) == 0);
    assert(std::strcmp(VisionModel::kLabels[4], "looking_down") == 0);
}
