#pragma once

#include <vector>

#include "fridge/core/types.hpp"

namespace fridge {

struct HandDetectResult {
    std::vector<HandDetection> high;
    std::vector<HandDetection> low;
    float max_score = 0.f;
    float ch_major_max = 0.f;
    float box_major_max = 0.f;
    float tensor_max = 0.f;
};

}  // namespace fridge
