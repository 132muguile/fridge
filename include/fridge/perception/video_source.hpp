#pragma once

#include <memory>
#include <string>

#include <opencv2/videoio.hpp>

#include "fridge/perception/iframe_source.hpp"

namespace fridge {

class VideoSource : public IFrameSource {
public:
    explicit VideoSource(std::string path);

    bool open() override;
    bool grab(cv::Mat& frame, FrameMeta& meta) override;
    void close() override;

private:
    std::string path_;
    std::unique_ptr<cv::VideoCapture> cap_;
    int64_t frame_id_ = 0;
};

}  // namespace fridge
