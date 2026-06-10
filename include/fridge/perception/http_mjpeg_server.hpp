#pragma once

#include <atomic>
#include <chrono>
#include <deque>
#include <mutex>
#include <optional>
#include <opencv2/core.hpp>
#include <string>
#include <thread>
#include <vector>

namespace fridge {

struct HttpMjpegWebStatus {
    std::string fsm = "idle";
    std::string door;
    bool infer_paused = false;
    bool hand_infer_active = false;
    bool item_infer_active = false;
    int item_count = 0;
    float item_max_score = 0.f;
    int item_infer_count = 0;
    bool item_ready = false;
    std::string session_phase;
    std::string last_event;
    std::string gesture;
    int track_count = 0;
    int dwell_frames = 0;
    float motion_score = 0.f;
    /** JSON array of inventory items, e.g. [{"category":"apple","quantity":2,...}] */
    std::string inventory_json = "[]";
    /** JSON array of recent confirmed events. */
    std::string recent_confirmed_json = "[]";
    int pending_review = 0;
    int review_queue_count = 0;
    /** JSON array of pending review entries for the web panel. */
    std::string review_queue_json = "[]";
    int session_id = 0;
    bool scan_before_available = false;
    bool scan_after_available = false;
    std::string detect_quality_preset = "balanced";
    int detect_max_width = 0;
    int item_detect_max_width = 0;
};

class HttpMjpegServer {
public:
    bool start(const std::string& bind_host, int port, int fps = 15, int jpeg_quality = 75);
    void stop();
    void publishFrame(const cv::Mat& bgr);
    void setWebStatus(const HttpMjpegWebStatus& status);
    void pushEventJson(const std::string& json_object);
    /** Queue preset change; main loop applies via consumePendingQualityPreset(). */
    std::string requestQualityPresetChange(const std::string& preset_id);
    std::optional<std::string> consumePendingQualityPreset();
    struct PendingReviewAction {
        int entry_id = -1;
        std::string action;
    };
    std::string requestReviewAction(int entry_id, const std::string& action);
    std::optional<PendingReviewAction> consumePendingReviewAction();
    void setFrontendRoot(std::string path);
    void setSessionReplayDir(std::string path);
    void setReviewQueuePath(std::string path);
    bool isRunning() const { return running_; }

private:
    void serveLoop();
    void encodeLoop();
    void serveClient(int client_fd);
    static bool sendHttpResponse(int client, int code, const char* content_type,
                                 const std::string& body, bool keep_alive = false);
    bool tryServeStatic(int client, const std::string& path);
    bool tryServeReplayImage(int client, int session_id, const std::string& frame);
    bool tryServeReviewEntryImage(int client, int entry_id, const std::string& frame);
    static bool sendHttpBinary(int client, int code, const char* content_type,
                               const std::vector<uchar>& body);
    std::string buildIndexHtml(int port) const;
    std::string statusJson() const;
    std::string eventsJson() const;
    std::string qualityApiJson() const;
    std::string inventoryJson() const;
    std::string reviewQueueDetailJson(int entry_id) const;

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

    mutable std::mutex status_mutex_;
    HttpMjpegWebStatus web_status_;
    mutable std::mutex events_mutex_;
    std::deque<std::string> event_log_;
    static constexpr size_t kMaxEventLog = 40;

    mutable std::mutex quality_mutex_;
    std::optional<std::string> pending_quality_preset_;

    mutable std::mutex review_mutex_;
    std::optional<PendingReviewAction> pending_review_action_;

    std::string frontend_root_;
    std::string session_replay_dir_;
    std::string review_queue_path_;
};

}  // namespace fridge
