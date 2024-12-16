#pragma once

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

}  // namespace fridge
