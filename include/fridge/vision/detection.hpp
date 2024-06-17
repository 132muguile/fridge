#pragma once

#include <vector>

#include "fridge/core/types.hpp"

namespace fridge {

struct Detection {
    int class_id = -1;
    float score = 0.f;
    float x1 = 0.f;
    float y1 = 0.f;
    float x2 = 0.f;
    float y2 = 0.f;
};

inline Rect2f detectionRect(const Detection& d) {
    return {d.x1, d.y1, d.x2, d.y2};
}

HandDetection toHandDetection(const Detection& d);

}  // namespace fridge
