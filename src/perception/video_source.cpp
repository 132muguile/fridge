#include "fridge/perception/video_source.hpp"

#include <chrono>

#include <opencv2/videoio.hpp>

namespace fridge {

VideoSource::VideoSource(std::string path) : path_(std::move(path)) {}

bool VideoSource::open() {
    cap_ = std::make_unique<cv::VideoCapture>(path_);
    return cap_ && cap_->isOpened();
}

bool VideoSource::grab(cv::Mat& frame, FrameMeta& meta) {
    if (!cap_ || !cap_->read(frame) || frame.empty()) {
        return false;
    }
    const auto now = std::chrono::steady_clock::now().time_since_epoch();
    meta.frame_id = frame_id_++;
    meta.timestamp_ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(now).count();
    meta.width = frame.cols;
    meta.height = frame.rows;
    return true;
}

void VideoSource::close() {
    if (cap_) {
        cap_->release();
        cap_.reset();
    }
}

}  // namespace fridge
