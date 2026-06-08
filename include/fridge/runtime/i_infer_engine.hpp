#pragma once

#include <opencv2/core.hpp>

#include "fridge/runtime/infer_output.hpp"

namespace fridge {

class IInferEngine {
public:
    virtual ~IInferEngine() = default;
    virtual bool init() = 0;
    virtual bool run(const cv::Mat& bgr, InferOutput& output) = 0;
    virtual InputShape inputShape() const = 0;
    /** YOLO class count from RKNN output dims; 0 if unknown. */
    virtual int yoloNumClasses() const { return 0; }
};

}  // namespace fridge
