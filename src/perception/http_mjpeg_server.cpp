#include "fridge/perception/http_mjpeg_server.hpp"

#include <arpa/inet.h>
#include <ifaddrs.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <unistd.h>

#include <chrono>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

#include "fridge/perception/jpeg_encode.hpp"

namespace fridge {
namespace {

bool sendAll(int fd, const char* data, size_t len) {
    size_t sent = 0;
    while (sent < len) {
        const ssize_t n = ::send(fd, data + sent, len - sent, MSG_NOSIGNAL);
        if (n <= 0) {
            return false;
        }
        sent += static_cast<size_t>(n);
    }
    return true;
}

std::string localLanIPv4() {
    struct ifaddrs* ifaddr = nullptr;
    if (getifaddrs(&ifaddr) != 0 || !ifaddr) {
        return "127.0.0.1";
    }
    std::string fallback;
    for (auto* ifa = ifaddr; ifa != nullptr; ifa = ifa->ifa_next) {
        if (!ifa->ifa_addr || ifa->ifa_addr->sa_family != AF_INET) {
            continue;
        }
        const auto* sin = reinterpret_cast<sockaddr_in*>(ifa->ifa_addr);
        char buf[INET_ADDRSTRLEN] = {};
        if (!inet_ntop(AF_INET, &sin->sin_addr, buf, sizeof(buf))) {
            continue;
        }
        const std::string ip = buf;
        if (ip == "127.0.0.1") {
            continue;
        }
        if (ip.compare(0, 8, "192.168.") == 0 || ip.compare(0, 3, "10.") == 0) {
            freeifaddrs(ifaddr);
            return ip;
        }
        if (fallback.empty()) {
            fallback = ip;
        }
    }
    freeifaddrs(ifaddr);
    return fallback.empty() ? std::string("127.0.0.1") : fallback;
}

bool requestWantsHtml(const char* req) {
    if (!req || req[0] == '\0') {
        return true;
    }
    if (std::strstr(req, "/stream") != nullptr || std::strstr(req, "/mjpeg") != nullptr) {
        return false;
    }
    if (std::strstr(req, "text/html") != nullptr) {
        return true;
    }
    const char* line_end = std::strstr(req, "\r\n");
    if (!line_end) {
        return true;
    }
    std::string first(req, line_end - req);
    return first.find("GET / ") != std::string::npos || first.find("GET / HTTP") != std::string::npos;
}

}  // namespace

bool HttpMjpegServer::start(const std::string& bind_host, int port, int fps, int jpeg_quality) {
    if (running_) {
        return true;
    }
    bind_host_ = bind_host.empty() ? "127.0.0.1" : bind_host;
    port_ = port;
    fps_ = std::max(1, std::min(60, fps));
    jpeg_quality_ = std::max(30, std::min(95, jpeg_quality));
    running_ = true;
    encoder_thread_ = std::thread(&HttpMjpegServer::encodeLoop, this);
    thread_ = std::thread(&HttpMjpegServer::serveLoop, this);

    const std::string ip = (bind_host_ == "0.0.0.0") ? localLanIPv4() : bind_host_;
    std::cout << "[HttpMjpeg] browser: http://" << ip << ":" << port_ << "/\n";
    std::cout << "[HttpMjpeg] stream:  http://" << ip << ":" << port_ << "/stream\n";
    return true;
}

void HttpMjpegServer::stop() {
    running_ = false;
    if (server_fd_ >= 0) {
        ::shutdown(server_fd_, SHUT_RDWR);
    }
    if (encoder_thread_.joinable()) {
        encoder_thread_.join();
    }
    if (thread_.joinable()) {
        thread_.join();
    }
    std::lock_guard<std::mutex> lock(clients_mutex_);
    for (auto& t : client_threads_) {
        if (t.joinable()) {
            t.join();
        }
    }
    client_threads_.clear();
}

void HttpMjpegServer::publishFrame(const cv::Mat& bgr) {
    if (!running_ || bgr.empty()) {
        return;
    }
    std::lock_guard<std::mutex> lock(frame_mutex_);
    latest_bgr_ = bgr.clone();
}

void HttpMjpegServer::encodeLoop() {
    const auto period = std::chrono::microseconds(1000000 / fps_);
    while (running_) {
        const auto tick_start = std::chrono::steady_clock::now();

        cv::Mat frame;
        {
            std::lock_guard<std::mutex> lock(frame_mutex_);
            if (!latest_bgr_.empty()) {
                frame = latest_bgr_;
            }
        }

        if (!frame.empty()) {
            std::vector<uchar> encoded;
            if (encodeJpegBgr(frame, encoded, jpeg_quality_)) {
                std::lock_guard<std::mutex> lock(jpeg_mutex_);
                jpeg_buf_ = std::move(encoded);
            }
        }

        const auto elapsed = std::chrono::steady_clock::now() - tick_start;
        const auto sleep_for = period - elapsed;
        if (sleep_for.count() > 0) {
            std::this_thread::sleep_for(sleep_for);
        }
    }
}

void HttpMjpegServer::serveLoop() {
    server_fd_ = ::socket(AF_INET, SOCK_STREAM, 0);
    if (server_fd_ < 0) {
        std::cerr << "[HttpMjpeg] socket failed\n";
        running_ = false;
        return;
    }

    int opt = 1;
    setsockopt(server_fd_, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    if (bind_host_ == "0.0.0.0") {
        addr.sin_addr.s_addr = INADDR_ANY;
    } else if (::inet_pton(AF_INET, bind_host_.c_str(), &addr.sin_addr) != 1) {
        std::cerr << "[HttpMjpeg] invalid bind host: " << bind_host_ << "\n";
        ::close(server_fd_);
        server_fd_ = -1;
        running_ = false;
        return;
    }
    addr.sin_port = htons(static_cast<uint16_t>(port_));

    if (bind(server_fd_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
        std::cerr << "[HttpMjpeg] bind failed port=" << port_ << "\n";
        ::close(server_fd_);
        server_fd_ = -1;
        running_ = false;
        return;
    }

    listen(server_fd_, 8);

    while (running_) {
        fd_set fds;
        FD_ZERO(&fds);
        FD_SET(server_fd_, &fds);
        timeval tv{0, 200000};
        if (select(server_fd_ + 1, &fds, nullptr, nullptr, &tv) <= 0) {
            continue;
        }

        const int client = accept(server_fd_, nullptr, nullptr);
        if (client < 0) {
            continue;
        }
        {
            std::lock_guard<std::mutex> lock(clients_mutex_);
            client_threads_.emplace_back(&HttpMjpegServer::serveClient, this, client);
        }
    }

    ::close(server_fd_);
    server_fd_ = -1;
}

void HttpMjpegServer::serveClient(int client) {
    int flag = 1;
    setsockopt(client, IPPROTO_TCP, TCP_NODELAY, &flag, sizeof(flag));
    timeval snd_timeout{1, 0};
    setsockopt(client, SOL_SOCKET, SO_SNDTIMEO, &snd_timeout, sizeof(snd_timeout));

    char req[1024] = {};
    const ssize_t rn = recv(client, req, sizeof(req) - 1, 0);
    if (rn > 0) {
        req[rn] = '\0';
    }

    if (requestWantsHtml(req)) {
        const std::string body =
            "<!DOCTYPE html><html><head><meta charset=utf-8>"
            "<title>Fridge Stream</title>"
            "<style>body{margin:0;background:#111;color:#eee;text-align:center}"
            "img{max-width:100%;height:auto}</style></head><body>"
            "<h3>IMX415 + Hand Detect</h3>"
            "<img src=\"/stream\" alt=\"stream\">"
            "<p>If blank, open <a href=\"/stream\">/stream</a> in Firefox</p>"
            "</body></html>";
        const std::string resp =
            "HTTP/1.1 200 OK\r\n"
            "Content-Type: text/html; charset=utf-8\r\n"
            "Content-Length: " +
            std::to_string(body.size()) +
            "\r\n"
            "Connection: close\r\n\r\n" +
            body;
        sendAll(client, resp.c_str(), resp.size());
        ::close(client);
        return;
    }

    const std::string header =
        "HTTP/1.1 200 OK\r\n"
        "Cache-Control: no-cache, no-store, must-revalidate\r\n"
        "Pragma: no-cache\r\n"
        "Connection: keep-alive\r\n"
        "Content-Type: multipart/x-mixed-replace; boundary=frame\r\n\r\n";

    if (!sendAll(client, header.c_str(), header.size())) {
        ::close(client);
        return;
    }

    const int send_interval_us = 1000000 / fps_;
    std::vector<uchar> jpeg;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
    while (jpeg.empty() && std::chrono::steady_clock::now() < deadline) {
        {
            std::lock_guard<std::mutex> lock(jpeg_mutex_);
            jpeg = jpeg_buf_;
        }
        if (jpeg.empty()) {
            usleep(5000);
        }
    }
    if (jpeg.empty()) {
        std::cerr << "[HttpMjpeg] no JPEG yet — check camera and that program is running\n";
    }

    while (running_) {
        {
            std::lock_guard<std::mutex> lock(jpeg_mutex_);
            jpeg = jpeg_buf_;
        }
        if (jpeg.empty()) {
            usleep(10000);
            continue;
        }

        const std::string part_header =
            "--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " +
            std::to_string(jpeg.size()) + "\r\n\r\n";

        if (!sendAll(client, part_header.c_str(), part_header.size()) ||
            !sendAll(client, reinterpret_cast<const char*>(jpeg.data()), jpeg.size()) ||
            !sendAll(client, "\r\n", 2)) {
            break;
        }
        usleep(static_cast<useconds_t>(send_interval_us));
    }

    ::close(client);
}

}  // namespace fridge
