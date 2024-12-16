#pragma once

#include <opencv2/core.hpp>
#include <opencv2/videoio.hpp>

#include "fridge/core/config.hpp"

namespace fridge {

class HostStreamPublisher {
public:
    bool open(const AppConfig& cfg);
    bool push(const cv::Mat& bgr);
    void close();
    bool isOpen() const { return opened_; }

private:
    std::string buildPipeline(const AppConfig& cfg) const;

    cv::VideoWriter writer_;
    cv::Size stream_size_;
    bool opened_ = false;
};

}  // namespace fridge
