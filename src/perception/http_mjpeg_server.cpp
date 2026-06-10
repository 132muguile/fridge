#include "fridge/perception/http_mjpeg_server.hpp"

#include <arpa/inet.h>
#include <ifaddrs.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <unistd.h>

#include <chrono>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <sys/stat.h>
#include <vector>

#include <opencv2/imgproc.hpp>

#include "fridge/core/detect_quality.hpp"
#include "fridge/application/session_replay.hpp"
#include "fridge/perception/jpeg_encode.hpp"

#include "fridge/core/thread_utils.hpp"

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

std::string jsonEscape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (char c : s) {
        switch (c) {
            case '"':
                out += "\\\"";
                break;
            case '\\':
                out += "\\\\";
                break;
            case '\n':
                out += "\\n";
                break;
            case '\r':
                out += "\\r";
                break;
            default:
                out += c;
                break;
        }
    }
    return out;
}

std::string requestPath(const char* req) {
    if (!req) {
        return "/";
    }
    const char* line_end = std::strstr(req, "\r\n");
    const std::string first(line_end ? req : req, line_end ? line_end - req : std::strlen(req));
    const auto sp = first.find(' ');
    if (sp == std::string::npos) {
        return "/";
    }
    const auto path_start = sp + 1;
    const auto path_end = first.find(' ', path_start);
    if (path_end == std::string::npos) {
        return first.substr(path_start);
    }
    return first.substr(path_start, path_end - path_start);
}

bool requestAcceptsHtml(const char* req) {
    if (!req) {
        return false;
    }
    for (const char* p = req; p && *p;) {
        const char* line_end = std::strstr(p, "\r\n");
        if (line_end == p) {
            break;
        }
        const std::string line(line_end ? p : req, line_end ? line_end - p : std::strlen(p));
        if (line.size() >= 7 &&
            (line.rfind("Accept:", 0) == 0 || line.rfind("accept:", 0) == 0)) {
            return line.find("text/html") != std::string::npos;
        }
        if (!line_end) {
            break;
        }
        p = line_end + 2;
    }
    return false;
}

void splitPathAndQuery(const std::string& in, std::string& path, std::string& query) {
    const auto q = in.find('?');
    if (q == std::string::npos) {
        path = in;
        query.clear();
        return;
    }
    path = in.substr(0, q);
    query = in.substr(q + 1);
}

std::string queryParam(const std::string& query, const std::string& key) {
    if (query.empty() || key.empty()) {
        return {};
    }
    const std::string needle = key + "=";
    size_t pos = 0;
    while (pos < query.size()) {
        const size_t amp = query.find('&', pos);
        const std::string pair = query.substr(pos, amp == std::string::npos ? std::string::npos : amp - pos);
        if (pair.rfind(needle, 0) == 0) {
            return pair.substr(needle.size());
        }
        if (amp == std::string::npos) {
            break;
        }
        pos = amp + 1;
    }
    return {};
}

bool requestIsPost(const char* req) {
    return req && std::strncmp(req, "POST ", 5) == 0;
}

bool sendHttpRedirect(int client, const std::string& location) {
    std::ostringstream resp;
    resp << "HTTP/1.1 302 Found\r\n"
         << "Location: " << location << "\r\n"
         << "Cache-Control: no-cache\r\n"
         << "Content-Length: 0\r\n"
         << "Connection: close\r\n\r\n";
    const std::string s = resp.str();
    return sendAll(client, s.c_str(), s.size());
}

bool fileExists(const std::string& path) {
    struct stat st {};
    return !path.empty() && stat(path.c_str(), &st) == 0 && S_ISREG(st.st_mode);
}

std::string readTextFile(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        return {};
    }
    std::ostringstream os;
    os << in.rdbuf();
    return os.str();
}

bool loadPpmBgr(const std::string& path, cv::Mat& bgr_out) {
    bgr_out.release();
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        return false;
    }
    std::string magic;
    f >> magic;
    if (magic != "P6") {
        return false;
    }
    int width = 0;
    int height = 0;
    int maxval = 0;
    f >> width >> height >> maxval;
    f.get();
    if (width <= 0 || height <= 0 || maxval != 255) {
        return false;
    }
    cv::Mat rgb(height, width, CV_8UC3);
    f.read(reinterpret_cast<char*>(rgb.data),
           static_cast<std::streamsize>(width * height * 3));
    if (!f) {
        return false;
    }
    cv::cvtColor(rgb, bgr_out, cv::COLOR_RGB2BGR);
    return !bgr_out.empty();
}

const char* mimeForPath(const std::string& path) {
    if (path.size() >= 5 && path.compare(path.size() - 5, 5, ".html") == 0) {
        return "text/html; charset=utf-8";
    }
    if (path.size() >= 4 && path.compare(path.size() - 4, 4, ".css") == 0) {
        return "text/css; charset=utf-8";
    }
    if (path.size() >= 3 && path.compare(path.size() - 3, 3, ".js") == 0) {
        return "application/javascript; charset=utf-8";
    }
    return "application/octet-stream";
}

std::string safeFrontendPath(const std::string& root, const std::string& url_path) {
    if (root.empty() || url_path.empty() || url_path.find("..") != std::string::npos) {
        return {};
    }
    std::string rel = url_path;
    if (!rel.empty() && rel[0] == '/') {
        rel.erase(rel.begin());
    }
    if (rel.empty()) {
        rel = "index.html";
    }
    if (rel.back() == '/') {
        rel += "index.html";
    }
    return root + "/" + rel;
}

}  // namespace

void HttpMjpegServer::setWebStatus(const HttpMjpegWebStatus& status) {
    std::lock_guard<std::mutex> lock(status_mutex_);
    web_status_ = status;
}

std::string HttpMjpegServer::requestQualityPresetChange(const std::string& preset_id) {
    if (!findDetectQualityPreset(preset_id)) {
        return "{\"ok\":false,\"error\":\"unknown_preset\"}";
    }
    {
        std::lock_guard<std::mutex> lock(quality_mutex_);
        pending_quality_preset_ = preset_id;
    }
    const DetectQualityPresetDef* p = findDetectQualityPreset(preset_id);
    std::ostringstream os;
    os << "{\"ok\":true,\"preset\":\"" << jsonEscape(preset_id) << "\""
       << ",\"detect_max_width\":" << p->detect_max_width
       << ",\"item_detect_max_width\":" << p->item_detect_max_width
       << ",\"label\":\"" << jsonEscape(p->label) << "\"}";
    return os.str();
}

std::optional<std::string> HttpMjpegServer::consumePendingQualityPreset() {
    std::lock_guard<std::mutex> lock(quality_mutex_);
    if (!pending_quality_preset_) {
        return std::nullopt;
    }
    std::string out = *pending_quality_preset_;
    pending_quality_preset_.reset();
    return out;
}

std::string HttpMjpegServer::requestReviewAction(int entry_id, const std::string& action) {
    if (entry_id < 0 || action.empty()) {
        return "{\"ok\":false,\"error\":\"bad_request\"}";
    }
    if (action != "confirm" && action != "reject" && action != "put_in" &&
        action != "take_out" && action != "put" && action != "take" &&
        action != "baseline_init" && action != "baseline_initialized" && action != "no_change") {
        return "{\"ok\":false,\"error\":\"unknown_action\"}";
    }
    PendingReviewAction req;
    req.entry_id = entry_id;
    req.action = action;
    {
        std::lock_guard<std::mutex> lock(review_mutex_);
        pending_review_action_ = req;
    }
    std::ostringstream os;
    os << "{\"ok\":true,\"id\":" << entry_id << ",\"action\":\"" << jsonEscape(action) << "\"}";
    return os.str();
}

std::optional<HttpMjpegServer::PendingReviewAction>
HttpMjpegServer::consumePendingReviewAction() {
    std::lock_guard<std::mutex> lock(review_mutex_);
    if (!pending_review_action_) {
        return std::nullopt;
    }
    PendingReviewAction out = *pending_review_action_;
    pending_review_action_.reset();
    return out;
}

void HttpMjpegServer::pushEventJson(const std::string& json_object) {
    if (json_object.empty()) {
        return;
    }
    const auto now = std::chrono::system_clock::now();
    const int64_t wall_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                now.time_since_epoch())
                                .count();
    std::string stored = json_object;
    if (stored.find("\"wall_ts\"") == std::string::npos && !stored.empty() &&
        stored.back() == '}') {
        stored.pop_back();
        stored += ",\"wall_ts\":" + std::to_string(wall_ms) + "}";
    }
    std::lock_guard<std::mutex> lock(events_mutex_);
    event_log_.push_back(std::move(stored));
    while (event_log_.size() > kMaxEventLog) {
        event_log_.pop_front();
    }
}

std::string HttpMjpegServer::statusJson() const {
    HttpMjpegWebStatus s;
    {
        std::lock_guard<std::mutex> lock(status_mutex_);
        s = web_status_;
    }
    std::ostringstream os;
    os << "{\"fsm\":\"" << jsonEscape(s.fsm) << "\""
       << ",\"door\":\"" << jsonEscape(s.door) << "\""
       << ",\"infer_paused\":" << (s.infer_paused ? "true" : "false")
       << ",\"hand_infer_active\":" << (s.hand_infer_active ? "true" : "false")
       << ",\"item_infer_active\":" << (s.item_infer_active ? "true" : "false")
       << ",\"item_count\":" << s.item_count << ",\"item_max_score\":" << s.item_max_score
       << ",\"item_infer_count\":" << s.item_infer_count
       << ",\"item_ready\":" << (s.item_ready ? "true" : "false")
       << ",\"session_phase\":\""
       << jsonEscape(s.session_phase) << "\""
       << ",\"last_event\":\"" << jsonEscape(s.last_event) << "\""
       << ",\"gesture\":\"" << jsonEscape(s.gesture) << "\""
       << ",\"track_count\":" << s.track_count << ",\"dwell_frames\":" << s.dwell_frames
       << ",\"motion\":" << s.motion_score << ",\"pending_review\":" << s.pending_review
       << ",\"review_queue_count\":" << s.review_queue_count
       << ",\"detect_quality_preset\":\"" << jsonEscape(s.detect_quality_preset) << "\""
       << ",\"detect_max_width\":" << s.detect_max_width
       << ",\"item_detect_max_width\":" << s.item_detect_max_width
       << ",\"inventory\":" << (s.inventory_json.empty() ? "[]" : s.inventory_json)
       << ",\"recent_confirmed\":"
       << (s.recent_confirmed_json.empty() ? "[]" : s.recent_confirmed_json)
       << ",\"review_queue\":"
       << (s.review_queue_json.empty() ? "[]" : s.review_queue_json)
       << ",\"session_id\":" << s.session_id
       << ",\"scan_snapshots\":{"
       << "\"pair_complete\":" << (s.scan_after_available && s.scan_before_available ? "true" : "false")
       << ",\"before_available\":" << (s.scan_before_available ? "true" : "false")
       << ",\"after_available\":" << (s.scan_after_available ? "true" : "false");
    if (s.session_id > 0 && s.scan_before_available) {
        os << ",\"before_url\":\"/api/replay/" << s.session_id << "/before\"";
    }
    if (s.session_id > 0 && s.scan_after_available) {
        os << ",\"after_url\":\"/api/replay/" << s.session_id << "/after\"";
    }
    os << "}}";
    return os.str();
}

std::string HttpMjpegServer::qualityApiJson() const {
    HttpMjpegWebStatus s;
    {
        std::lock_guard<std::mutex> lock(status_mutex_);
        s = web_status_;
    }
    std::ostringstream os;
    os << "{\"current\":\"" << jsonEscape(s.detect_quality_preset) << "\""
       << ",\"detect_max_width\":" << s.detect_max_width
       << ",\"item_detect_max_width\":" << s.item_detect_max_width << ",\"presets\":[";
    bool first = true;
    for (const auto& p : detectQualityPresets()) {
        if (!first) {
            os << ',';
        }
        first = false;
        os << "{\"id\":\"" << jsonEscape(p.id) << "\",\"label\":\"" << jsonEscape(p.label)
           << "\",\"detect_max_width\":" << p.detect_max_width
           << ",\"item_detect_max_width\":" << p.item_detect_max_width << "}";
    }
    os << "]}";
    return os.str();
}

std::string HttpMjpegServer::eventsJson() const {
    std::lock_guard<std::mutex> lock(events_mutex_);
    std::ostringstream os;
    os << "[";
    bool first = true;
    for (const auto& e : event_log_) {
        if (!first) {
            os << ",";
        }
        first = false;
        os << e;
    }
    os << "]";
    return os.str();
}

bool HttpMjpegServer::sendHttpResponse(int client, int code, const char* content_type,
                                      const std::string& body, bool keep_alive) {
    const char* status = (code == 200) ? "OK" : "Not Found";
    std::ostringstream resp;
    resp << "HTTP/1.1 " << code << " " << status << "\r\n"
         << "Content-Type: " << content_type << "\r\n"
         << "Cache-Control: no-cache\r\n"
         << "Access-Control-Allow-Origin: *\r\n"
         << "Content-Length: " << body.size() << "\r\n"
         << "Connection: " << (keep_alive ? "keep-alive" : "close") << "\r\n\r\n"
         << body;
    const std::string s = resp.str();
    return sendAll(client, s.c_str(), s.size());
}

void HttpMjpegServer::setFrontendRoot(std::string path) {
    if (!path.empty() && path.back() == '/') {
        path.pop_back();
    }
    frontend_root_ = std::move(path);
}

void HttpMjpegServer::setSessionReplayDir(std::string path) {
    if (!path.empty() && path.back() == '/') {
        path.pop_back();
    }
    session_replay_dir_ = std::move(path);
}

void HttpMjpegServer::setReviewQueuePath(std::string path) { review_queue_path_ = std::move(path); }

bool HttpMjpegServer::sendHttpBinary(int client, int code, const char* content_type,
                                     const std::vector<uchar>& body) {
    const char* status = (code == 200) ? "OK" : "Not Found";
    std::ostringstream resp;
    resp << "HTTP/1.1 " << code << " " << status << "\r\n"
         << "Content-Type: " << content_type << "\r\n"
         << "Cache-Control: no-cache\r\n"
         << "Access-Control-Allow-Origin: *\r\n"
         << "Content-Length: " << body.size() << "\r\n"
         << "Connection: close\r\n\r\n";
    const std::string header = resp.str();
    if (!sendAll(client, header.c_str(), header.size())) {
        return false;
    }
    return body.empty() || sendAll(client, reinterpret_cast<const char*>(body.data()), body.size());
}

std::string HttpMjpegServer::inventoryJson() const {
    HttpMjpegWebStatus s;
    {
        std::lock_guard<std::mutex> lock(status_mutex_);
        s = web_status_;
    }
    return s.inventory_json.empty() ? "[]" : s.inventory_json;
}

std::string HttpMjpegServer::reviewQueueDetailJson(int entry_id) const {
    if (entry_id < 0 || review_queue_path_.empty()) {
        return "{\"ok\":false,\"error\":\"not_found\"}";
    }
    std::ifstream in(review_queue_path_);
    if (!in) {
        return "{\"ok\":false,\"error\":\"queue_unavailable\"}";
    }
    std::string line;
    int cur = 0;
    while (std::getline(in, line)) {
        if (line.empty()) {
            continue;
        }
        if (cur == entry_id) {
            int session_id = 0;
            const auto pos = line.find("\"session_id\":");
            if (pos != std::string::npos) {
                try {
                    session_id = std::stoi(line.substr(pos + 13));
                } catch (...) {
                    session_id = 0;
                }
            }
            const std::string before_path = session_replay_dir_ + "/session_" +
                                            std::to_string(session_id) + "/before.ppm";
            const std::string after_path = session_replay_dir_ + "/session_" +
                                           std::to_string(session_id) + "/after.ppm";
            const std::string entry_before =
                SessionReplayWriter::reviewEntryBeforePath(session_replay_dir_, session_id,
                                                           entry_id);
            const std::string entry_after =
                SessionReplayWriter::reviewEntryAfterPath(session_replay_dir_, session_id, entry_id);
            const std::string before_use = fileExists(entry_before) ? entry_before : before_path;
            const std::string after_use = fileExists(entry_after) ? entry_after : after_path;
            std::ostringstream os;
            os << "{\"ok\":true,\"id\":" << entry_id << ",\"session_id\":" << session_id
               << ",\"record\":" << line << ",\"images\":{\"before_available\":"
               << (fileExists(before_use) ? "true" : "false") << ",\"after_available\":"
               << (fileExists(after_use) ? "true" : "false");
            if (fileExists(before_use)) {
                os << ",\"before_url\":\"/api/review_queue/" << entry_id << "/before\"";
            }
            if (fileExists(after_use)) {
                os << ",\"after_url\":\"/api/review_queue/" << entry_id << "/after\"";
            }
            os << "}}";
            return os.str();
        }
        ++cur;
    }
    return "{\"ok\":false,\"error\":\"not_found\"}";
}

bool HttpMjpegServer::tryServeReplayImage(int client, int session_id, const std::string& frame) {
    if (session_id <= 0 || session_replay_dir_.empty()) {
        return false;
    }
    if (frame != "before" && frame != "after") {
        return false;
    }
    const std::string path = session_replay_dir_ + "/session_" + std::to_string(session_id) + "/" +
                             frame + ".ppm";
    cv::Mat bgr;
    if (!loadPpmBgr(path, bgr)) {
        return false;
    }
    std::vector<uchar> jpeg;
    if (!encodeJpegBgr(bgr, jpeg, jpeg_quality_)) {
        return false;
    }
    sendHttpBinary(client, 200, "image/jpeg", jpeg);
    return true;
}

bool HttpMjpegServer::tryServeReviewEntryImage(int client, int entry_id,
                                               const std::string& frame) {
    if (entry_id < 0 || review_queue_path_.empty() || session_replay_dir_.empty()) {
        return false;
    }
    if (frame != "before" && frame != "after") {
        return false;
    }
    std::ifstream in(review_queue_path_);
    if (!in) {
        return false;
    }
    std::string line;
    int cur = 0;
    int session_id = 0;
    while (std::getline(in, line)) {
        if (line.empty()) {
            continue;
        }
        if (cur == entry_id) {
            const auto pos = line.find("\"session_id\":");
            if (pos != std::string::npos) {
                try {
                    session_id = std::stoi(line.substr(pos + 13));
                } catch (...) {
                    session_id = 0;
                }
            }
            break;
        }
        ++cur;
    }
    if (session_id <= 0) {
        return false;
    }
    std::string path = frame == "before"
                           ? SessionReplayWriter::reviewEntryBeforePath(session_replay_dir_,
                                                                        session_id, entry_id)
                           : SessionReplayWriter::reviewEntryAfterPath(session_replay_dir_,
                                                                       session_id, entry_id);
    if (!fileExists(path)) {
        path = session_replay_dir_ + "/session_" + std::to_string(session_id) + "/" + frame +
               ".ppm";
    }
    cv::Mat bgr;
    if (!loadPpmBgr(path, bgr)) {
        return false;
    }
    std::vector<uchar> jpeg;
    if (!encodeJpegBgr(bgr, jpeg, jpeg_quality_)) {
        return false;
    }
    sendHttpBinary(client, 200, "image/jpeg", jpeg);
    return true;
}

bool HttpMjpegServer::tryServeStatic(int client, const std::string& path) {
    if (frontend_root_.empty()) {
        return false;
    }
    std::string disk_path = safeFrontendPath(frontend_root_, path);
    if ((disk_path.empty() || !fileExists(disk_path)) &&
        (path == "/review" || path == "/review/")) {
        disk_path = safeFrontendPath(frontend_root_, "/review.html");
    }
    if (disk_path.empty() || !fileExists(disk_path)) {
        return false;
    }
    const std::string body = readTextFile(disk_path);
    if (body.empty()) {
        return false;
    }
    sendHttpResponse(client, 200, mimeForPath(disk_path), body);
    return true;
}

std::string HttpMjpegServer::buildIndexHtml(int port) const {
    (void)port;
    if (!frontend_root_.empty()) {
        const std::string body = readTextFile(safeFrontendPath(frontend_root_, "/index.html"));
        if (!body.empty()) {
            return body;
        }
    }
    return R"(<!DOCTYPE html><html><head><meta charset="utf-8"><title>fridge</title></head>
<body><p>frontend/ not found.</p><p><a href="/review">Review</a></p></body></html>)";
}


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
    std::cout << "[HttpMjpeg] browser: http://" << ip << ":" << port_ << "/  (含侧栏，勿直接开 /stream)\n";
    std::cout << "[HttpMjpeg] stream:  http://" << ip << ":" << port_ << "/stream  (仅视频)\n";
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
    normalizeCurrentThreadScheduling();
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
    normalizeCurrentThreadScheduling();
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

    const std::string path_raw = requestPath(req);
    std::string path;
    std::string query;
    splitPathAndQuery(path_raw, path, query);

    if (path == "/api/status") {
        sendHttpResponse(client, 200, "application/json; charset=utf-8", statusJson());
        ::close(client);
        return;
    }
    if (path == "/api/events") {
        sendHttpResponse(client, 200, "application/json; charset=utf-8", eventsJson());
        ::close(client);
        return;
    }
    if (path == "/api/quality") {
        if (requestIsPost(req)) {
            const std::string preset = queryParam(query, "preset");
            sendHttpResponse(client, 200, "application/json; charset=utf-8",
                             requestQualityPresetChange(preset));
        } else {
            sendHttpResponse(client, 200, "application/json; charset=utf-8", qualityApiJson());
        }
        ::close(client);
        return;
    }
    if (path == "/api/review") {
        if (!requestIsPost(req)) {
            sendHttpResponse(client, 405, "application/json; charset=utf-8",
                             "{\"ok\":false,\"error\":\"method_not_allowed\"}");
        } else {
            int entry_id = -1;
            try {
                entry_id = std::stoi(queryParam(query, "id"));
            } catch (...) {
                entry_id = -1;
            }
            const std::string action = queryParam(query, "action");
            sendHttpResponse(client, 200, "application/json; charset=utf-8",
                             requestReviewAction(entry_id, action));
        }
        ::close(client);
        return;
    }
    if (path == "/api/inventory") {
        sendHttpResponse(client, 200, "application/json; charset=utf-8", inventoryJson());
        ::close(client);
        return;
    }
    if (path.rfind("/api/review_queue/", 0) == 0) {
        const std::string tail = path.substr(18);
        const auto slash = tail.find('/');
        if (slash != std::string::npos) {
            try {
                const int entry_id = std::stoi(tail.substr(0, slash));
                const std::string frame = tail.substr(slash + 1);
                if ((frame == "before" || frame == "after") &&
                    tryServeReviewEntryImage(client, entry_id, frame)) {
                    ::close(client);
                    return;
                }
            } catch (...) {
            }
            sendHttpResponse(client, 404, "text/plain; charset=utf-8", "not found");
            ::close(client);
            return;
        }
        int entry_id = -1;
        try {
            entry_id = std::stoi(tail);
        } catch (...) {
            entry_id = -1;
        }
        sendHttpResponse(client, 200, "application/json; charset=utf-8",
                         reviewQueueDetailJson(entry_id));
        ::close(client);
        return;
    }
    if (path.rfind("/api/replay/", 0) == 0) {
        const std::string tail = path.substr(12);
        const auto slash = tail.find('/');
        if (slash != std::string::npos) {
            try {
                const int session_id = std::stoi(tail.substr(0, slash));
                const std::string frame = tail.substr(slash + 1);
                if (tryServeReplayImage(client, session_id, frame)) {
                    ::close(client);
                    return;
                }
            } catch (...) {
            }
        }
        sendHttpResponse(client, 404, "text/plain; charset=utf-8", "not found");
        ::close(client);
        return;
    }
    if (path.rfind("/api/events/", 0) == 0 && requestIsPost(req)) {
        int entry_id = -1;
        try {
            entry_id = std::stoi(path.substr(12));
        } catch (...) {
            entry_id = -1;
        }
        std::string action;
        if (path.find("/confirm") != std::string::npos) {
            action = "confirm";
        } else if (path.find("/reject") != std::string::npos) {
            action = "reject";
        } else if (path.find("/mark_uncertain") != std::string::npos) {
            action = "no_change";
        }
        if (!action.empty()) {
            sendHttpResponse(client, 200, "application/json; charset=utf-8",
                             requestReviewAction(entry_id, action));
            ::close(client);
            return;
        }
    }
    if (path == "/api/review_queue") {
        HttpMjpegWebStatus s;
        {
            std::lock_guard<std::mutex> lock(status_mutex_);
            s = web_status_;
        }
        sendHttpResponse(client, 200, "application/json; charset=utf-8",
                         s.review_queue_json.empty() ? "[]" : s.review_queue_json);
        ::close(client);
        return;
    }

    const bool wants_stream = path == "/stream" || path == "/mjpeg";

    if (wants_stream && requestAcceptsHtml(req)) {
        sendHttpRedirect(client, "/");
        ::close(client);
        return;
    }

    if (!wants_stream) {
        if (tryServeStatic(client, path)) {
            ::close(client);
            return;
        }
        const std::string body = buildIndexHtml(port_);
        sendHttpResponse(client, 200, "text/html; charset=utf-8", body);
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
