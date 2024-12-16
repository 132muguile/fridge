#pragma once

#include <opencv2/core.hpp>

#include "fridge/core/types.hpp"

namespace fridge {

class IFrameSource {
public:
    virtual ~IFrameSource() = default;
    virtual bool open() = 0;
    virtual bool grab(cv::Mat& frame, FrameMeta& meta) = 0;
    virtual void close() = 0;
};

}  // namespace fridge
