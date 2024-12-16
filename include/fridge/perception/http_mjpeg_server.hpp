#pragma once

#include <atomic>
#include <chrono>
#include <mutex>
#include <opencv2/core.hpp>
#include <string>
#include <thread>
#include <vector>

namespace fridge {

class HttpMjpegServer {
public:
    bool start(const std::string& bind_host, int port, int fps = 15, int jpeg_quality = 75);
    void stop();
    void publishFrame(const cv::Mat& bgr);
    bool isRunning() const { return running_; }

private:
    void serveLoop();
    void encodeLoop();
    void serveClient(int client_fd);

    std::string bind_host_ = "127.0.0.1";
    int port_ = 8080;
    int fps_ = 15;
    int jpeg_quality_ = 75;
    int server_fd_ = -1;
    std::thread thread_;
    std::thread encoder_thread_;
    std::mutex clients_mutex_;
    std::vector<std::thread> client_threads_;
    std::atomic<bool> running_{false};
    std::mutex frame_mutex_;
    cv::Mat latest_bgr_;
    std::mutex jpeg_mutex_;
    std::vector<uchar> jpeg_buf_;
};

}  // namespace fridge
