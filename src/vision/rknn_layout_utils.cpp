#include "fridge/vision/rknn_layout_utils.hpp"

namespace fridge {

bool resolveRknnBoxMajorLayout(const std::string& mode, bool model_box_major, bool& box_major_out,
                               const char* detector_tag, RknnModelLayoutFallback fallback) {
    if (mode == "box-major" || mode == "box_major") {
        box_major_out = true;
        return true;
    }
    if (mode == "ch-major" || mode == "ch_major") {
        box_major_out = false;
        return true;
    }
    if (mode == "model" || mode.empty()) {
        if (fallback == RknnModelLayoutFallback::BoxMajor) {
            std::cerr << "[" << detector_tag
                      << "] rknn_output_layout=model is deprecated; use box-major or ch-major "
                         "(hand_rk3566_fp16 prefers box-major)\n";
            box_major_out = true;
        } else {
            box_major_out = model_box_major;
        }
        return true;
    }
    std::cerr << "[" << detector_tag << "] unknown rknn_output_layout=" << mode
              << " use box-major or ch-major\n";
    return false;
}

void applyRknnOutputLayout(InferOutput& output, const std::string& layout_mode,
                           bool model_box_major, const char* detector_tag,
                           RknnModelLayoutFallback fallback) {
    bool box_major = output.yolo.box_major_layout;
    if (resolveRknnBoxMajorLayout(layout_mode, model_box_major, box_major, detector_tag,
                                  fallback)) {
        output.yolo.box_major_layout = box_major;
    }
}

}  // namespace fridge
