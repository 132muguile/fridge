#pragma once

#include <cstdint>

namespace fridge {

struct InputShape {
    int width = 0;
    int height = 0;
    int channels = 3;
};

struct YoloV8OutputDesc {
    int num_boxes = 0;
    int num_classes = 0;
    // 由 rknn_output_layout 配置设置；勿根据 RKNN dims 推断
    bool box_major_layout = false;
};

enum class TensorElemType : uint8_t {
    Float32 = 0,
    Float16,
    Int8,
    Uint8,
};

struct OutputTensorDesc {
    TensorElemType elem_type = TensorElemType::Float32;
    bool is_quant = false;
    float scale = 1.f;
    int32_t zp = 0;
    size_t elem_count = 0;
    size_t byte_size = 0;
};

}  // namespace fridge
