#pragma once

#include <vector>

#include "fridge/runtime/tensor_desc.hpp"

namespace fridge {

struct LetterboxMeta {
    bool enabled = false;
    float scale = 1.f;
    int pad_x = 0;
    int pad_y = 0;
    int source_w = 0;
    int source_h = 0;
};

struct InferOutput {
    std::vector<float> tensor;
    InputShape input{};
    YoloV8OutputDesc yolo{};
    LetterboxMeta letterbox{};
};

}  // namespace fridge
