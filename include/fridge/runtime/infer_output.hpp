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
    /** Legacy float32 view; empty when raw FP16/INT8 path is used. */
    std::vector<float> tensor;
    /** Raw RKNN output bytes (FP16 / INT8 / UINT8). */
    std::vector<uint8_t> raw;
    OutputTensorDesc output_desc{};
    InputShape input{};
    YoloV8OutputDesc yolo{};
    LetterboxMeta letterbox{};
};

}  // namespace fridge
