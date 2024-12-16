#include "fridge/perception/host_stream_publisher.hpp"

#include <iostream>
#include <sstream>

#include <opencv2/imgproc.hpp>

namespace fridge {

std::string HostStreamPublisher::buildPipeline(const AppConfig& cfg) const {
    const int bitrate = cfg.stream_bitrate_kbps * 1000;
    std::ostringstream pipe;
    pipe << "appsrc is-live=true do-timestamp=true format=time "
         << "! video/x-raw,format=BGR,width=" << cfg.stream_width
         << ",height=" << cfg.stream_height << ",framerate=" << cfg.stream_fps << "/1 "
         << "! videoconvert "
         << "! video/x-raw,format=NV12 ";

    if (cfg.stream_encoder == "mpp") {
        pipe << "! mpph264enc gop=30 rc-mode=cbr bps=" << bitrate << " bps-max=" << bitrate
             << " ";
    } else {
        pipe << "! x264enc tune=zerolatency speed-preset=ultrafast bitrate=" << cfg.stream_bitrate_kbps
             << " key-int-max=30 ";
    }

    pipe << "! h264parse config-interval=1 "
         << "! rtph264pay pt=96 config-interval=1 "
         << "! udpsink host=" << cfg.stream_host << " port=" << cfg.stream_port
         << " sync=false async=false";
    return pipe.str();
}

bool HostStreamPublisher::open(const AppConfig& cfg) {
    if (cfg.stream_host.empty() || cfg.stream_port <= 0) {
        std::cerr << "[HostStream] invalid host/port\n";
        return false;
    }

    stream_size_ = cv::Size(cfg.stream_width, cfg.stream_height);
    const std::string pipeline = buildPipeline(cfg);

    opened_ = writer_.open(pipeline, cv::CAP_GSTREAMER, 0, static_cast<double>(cfg.stream_fps),
                           stream_size_, true);
    if (!opened_) {
        std::cerr << "[HostStream] GStreamer open failed, pipeline:\n" << pipeline << std::endl;
        return false;
    }

    std::cout << "[HostStream] UDP H.264 -> " << cfg.stream_host << ":" << cfg.stream_port
              << " " << cfg.stream_width << "x" << cfg.stream_height << "@" << cfg.stream_fps
              << "fps encoder=" << cfg.stream_encoder << std::endl;
    return true;
}

bool HostStreamPublisher::push(const cv::Mat& bgr) {
    if (!opened_ || bgr.empty()) {
        return false;
    }

    cv::Mat frame;
    if (bgr.cols != stream_size_.width || bgr.rows != stream_size_.height) {
        cv::resize(bgr, frame, stream_size_, 0, 0, cv::INTER_AREA);
    } else {
        frame = bgr;
    }

    if (!frame.isContinuous()) {
        frame = frame.clone();
    }

    writer_.write(frame);
    return true;
}

void HostStreamPublisher::close() {
    if (opened_) {
        writer_.release();
        opened_ = false;
    }
}

}  // namespace fridge
