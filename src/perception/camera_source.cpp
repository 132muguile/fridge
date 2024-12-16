#include "fridge/perception/camera_source.hpp"

#include <chrono>
#include <iostream>
#include <regex>
#include <sstream>
#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>

namespace fridge {

CameraSource::CameraSource(const AppConfig& cfg) : cfg_(cfg) {
    device_path_ = cfg_.camera_device.empty() ? "/dev/video-camera0" : cfg_.camera_device;
    resolved_index_ = resolveCameraIndex(device_path_, cfg_.camera_index);
}

int CameraSource::resolveCameraIndex(const std::string& device, int fallback_index) {
    if (device.empty()) {
        return fallback_index;
    }
    if (device[0] >= '0' && device[0] <= '9' && device.find('/') == std::string::npos) {
        try {
            return std::stoi(device);
        } catch (...) {
            return fallback_index;
        }
    }
    static const std::regex kVideoNum(R"(video(\d+)$)");
    std::smatch match;
    if (std::regex_search(device, match, kVideoNum)) {
        try {
            return std::stoi(match[1].str());
        } catch (...) {
            return fallback_index;
        }
    }
    if (device.find("video-camera0") != std::string::npos) {
        return 11;
    }
    return fallback_index;
}

std::string CameraSource::v4lDevicePath() const {
    if (device_path_.find("/dev/") == 0) {
        char link_target[64] = {};
        const ssize_t n = readlink(device_path_.c_str(), link_target, sizeof(link_target) - 1);
        if (n > 0) {
            link_target[n] = '\0';
            return std::string("/dev/") + link_target;
        }
        return device_path_;
    }
    return "/dev/video" + std::to_string(resolved_index_);
}

bool CameraSource::openFfmpeg() {
    const int w = cfg_.capture_width > 0 ? cfg_.capture_width : 1920;
    const int h = cfg_.capture_height > 0 ? cfg_.capture_height : 1080;
    const int fps = cfg_.capture_fps > 0 ? cfg_.capture_fps : 30;
    frame_bytes_ = static_cast<size_t>(w) * static_cast<size_t>(h) * 3;

    int pipe_fds[2] = {-1, -1};
    if (pipe(pipe_fds) != 0) {
        return false;
    }
    const std::string video_size = std::to_string(w) + "x" + std::to_string(h);
    const std::string fr = std::to_string(fps);
    const std::string dev = v4lDevicePath();

    ffmpeg_pid_ = fork();
    if (ffmpeg_pid_ < 0) {
        ::close(pipe_fds[0]);
        ::close(pipe_fds[1]);
        return false;
    }
    if (ffmpeg_pid_ == 0) {
        ::dup2(pipe_fds[1], STDOUT_FILENO);
        ::close(pipe_fds[0]);
        ::close(pipe_fds[1]);
        execlp("ffmpeg", "ffmpeg", "-loglevel", "error", "-nostdin", "-f", "v4l2",
               "-input_format", "nv12", "-video_size", video_size.c_str(), "-framerate",
               fr.c_str(), "-i", dev.c_str(), "-f", "rawvideo", "-pix_fmt", "bgr24", "-an", "-",
               static_cast<char*>(nullptr));
        _exit(127);
    }

    ::close(pipe_fds[1]);
    ffmpeg_pipe_ = fdopen(pipe_fds[0], "r");
    if (!ffmpeg_pipe_) {
        ::close(pipe_fds[0]);
        ::kill(ffmpeg_pid_, SIGTERM);
        int status = 0;
        (void)::waitpid(ffmpeg_pid_, &status, 0);
        ffmpeg_pid_ = -1;
        return false;
    }

    cv::Mat probe;
    FrameMeta meta;
    if (!grab(probe, meta)) {
        close();
        return false;
    }
    capture_w_ = w;
    capture_h_ = h;
    use_ffmpeg_ = true;
    std::cout << "[CameraSource] IMX415 via ffmpeg " << v4lDevicePath() << "\n";
    return true;
}

bool CameraSource::openOpencv() {
    const std::string dev = v4lDevicePath();
    cap_ = std::make_unique<cv::VideoCapture>(dev, cv::CAP_V4L2);
    if (!cap_ || !cap_->isOpened()) {
        cap_ = std::make_unique<cv::VideoCapture>(resolved_index_);
    }
    if (!cap_ || !cap_->isOpened()) {
        return false;
    }
    if (cfg_.capture_width > 0) {
        cap_->set(cv::CAP_PROP_FRAME_WIDTH, cfg_.capture_width);
    }
    if (cfg_.capture_height > 0) {
        cap_->set(cv::CAP_PROP_FRAME_HEIGHT, cfg_.capture_height);
    }
    if (cfg_.capture_fps > 0) {
        cap_->set(cv::CAP_PROP_FPS, cfg_.capture_fps);
    }
    cap_->set(cv::CAP_PROP_BUFFERSIZE, 2);
    capture_w_ = static_cast<int>(cap_->get(cv::CAP_PROP_FRAME_WIDTH));
    capture_h_ = static_cast<int>(cap_->get(cv::CAP_PROP_FRAME_HEIGHT));
    use_ffmpeg_ = false;
    std::cout << "[CameraSource] IMX415 via OpenCV " << dev << " " << capture_w_ << "x"
              << capture_h_ << "\n";
    return true;
}

bool CameraSource::open() {
    if (openOpencv()) {
        return true;
    }
    std::cerr << "[CameraSource] OpenCV failed, try ffmpeg fallback\n";
    if (openFfmpeg()) {
        return true;
    }
    std::cerr << "[CameraSource] open failed. fuser " << v4lDevicePath() << "\n";
    return false;
}

bool CameraSource::grab(cv::Mat& frame, FrameMeta& meta) {
    if (use_ffmpeg_) {
        if (!ffmpeg_pipe_) {
            return false;
        }
        frame.create(capture_h_, capture_w_, CV_8UC3);
        if (fread(frame.data, 1, frame_bytes_, ffmpeg_pipe_) != frame_bytes_) {
            return false;
        }
    } else if (!cap_ || !cap_->read(frame) || frame.empty()) {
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

void CameraSource::close() {
    if (ffmpeg_pipe_) {
        fclose(ffmpeg_pipe_);
        ffmpeg_pipe_ = nullptr;
    }
    if (ffmpeg_pid_ > 0) {
        ::kill(ffmpeg_pid_, SIGTERM);
        int status = 0;
        (void)::waitpid(ffmpeg_pid_, &status, 0);
        ffmpeg_pid_ = -1;
    }
    if (cap_) {
        cap_->release();
        cap_.reset();
    }
}

}  // namespace fridge
