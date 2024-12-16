#pragma once

#include <cstdio>
#include <memory>
#include <string>
#include <sys/types.h>

#include <opencv2/core.hpp>
#include <opencv2/videoio.hpp>

#include "fridge/core/config.hpp"
#include "fridge/perception/iframe_source.hpp"

namespace fridge {

class CameraSource : public IFrameSource {
public:
    explicit CameraSource(const AppConfig& cfg);

    bool open() override;
    bool grab(cv::Mat& frame, FrameMeta& meta) override;
    void close() override;

    int resolvedIndex() const { return resolved_index_; }
    std::string devicePath() const { return device_path_; }

private:
    bool openFfmpeg();
    bool openOpencv();
    std::string v4lDevicePath() const;
    static int resolveCameraIndex(const std::string& device, int fallback_index);

    AppConfig cfg_;
    std::string device_path_;
    int resolved_index_ = 11;
    bool use_ffmpeg_ = false;
    FILE* ffmpeg_pipe_ = nullptr;
    pid_t ffmpeg_pid_ = -1;
    int capture_w_ = 0;
    int capture_h_ = 0;
    size_t frame_bytes_ = 0;
    std::unique_ptr<cv::VideoCapture> cap_;
    int64_t frame_id_ = 0;
};

}  // namespace fridge
