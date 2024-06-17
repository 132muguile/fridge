#pragma once

#include <cstdint>
#include <vector>

#include "fridge/runtime/infer_output.hpp"

namespace fridge {

struct RknnPreprocessResult {
    std::vector<uint8_t> nhwc;
    int width = 0;
    int height = 0;
    int channels = 3;
};

}  // namespace fridge
