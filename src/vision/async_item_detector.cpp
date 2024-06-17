#include "fridge/vision/async_item_detector.hpp"

#include <iostream>

namespace fridge {

AsyncItemDetector::~AsyncItemDetector() { stop(); }

bool AsyncItemDetector::start(const AppConfig& cfg) {
    stop();
    cfg_ = cfg;
    detector_ = std::make_unique<ItemDetector>();
    if (!detector_->init(cfg)) {
        detector_.reset();
        return false;
    }
    running_ = true;
    worker_ = std::thread(&AsyncItemDetector::workerLoop, this);
    std::cout << "[AsyncItemDetector] worker started (snapshot + optional stream)\n";
    return true;
}

void AsyncItemDetector::stop() {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        running_ = false;
        pending_ready_ = false;
    }
    cv_.notify_all();
    if (worker_.joinable()) {
        worker_.join();
    }
    detector_.reset();
}

void AsyncItemDetector::submitDetectFrame(cv::Mat detect_bgr, const DetectFramePrep& prep) {
    if (detect_bgr.empty()) {
        return;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    pending_frame_ = std::move(detect_bgr);
    pending_prep_ = prep;
    pending_prep_.bgr.release();
    pending_is_snapshot_ = false;
    pending_ready_ = true;
    cv_.notify_one();
}

void AsyncItemDetector::submitSnapshot(cv::Mat full_bgr, const std::string& tag, int session_id) {
    if (full_bgr.empty() || tag.empty()) {
        return;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    pending_frame_ = std::move(full_bgr);
    pending_prep_ = {};
    pending_is_snapshot_ = true;
    pending_snapshot_tag_ = tag;
    pending_snapshot_session_id_ = session_id;
    pending_ready_ = true;
    cv_.notify_one();
}

void AsyncItemDetector::clearPending() {
    std::lock_guard<std::mutex> lock(mutex_);
    pending_ready_ = false;
    pending_frame_.release();
    pending_is_snapshot_ = false;
}

bool AsyncItemDetector::consumeIfNew(std::vector<ItemDetection>& out, DetectFramePrep& prep,
                                     uint64_t& seq) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (result_seq_ == 0 || result_seq_ == consumed_seq_) {
        return false;
    }
    out = latest_items_;
    prep = latest_prep_;
    seq = result_seq_;
    consumed_seq_ = seq;
    return true;
}

bool AsyncItemDetector::consumeSnapshotIfNew(std::string& tag, int& session_id,
                                             std::vector<ItemDetection>& out, uint64_t& seq) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (snapshot_seq_ == 0 || snapshot_seq_ == snapshot_consumed_seq_) {
        return false;
    }
    tag = latest_snapshot_tag_;
    session_id = latest_snapshot_session_id_;
    out = latest_snapshot_items_;
    seq = snapshot_seq_;
    snapshot_consumed_seq_ = seq;
    return true;
}

uint64_t AsyncItemDetector::inferCount() const { return infer_count_.load(); }

float AsyncItemDetector::lastMaxScore() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return latest_max_score_;
}

bool AsyncItemDetector::isReady() const { return detector_ != nullptr; }

void AsyncItemDetector::workerLoop() {
    while (true) {
        cv::Mat frame;
        DetectFramePrep prep;
        bool is_snapshot = false;
        std::string snapshot_tag;
        int snapshot_session_id = 0;
        {
            std::unique_lock<std::mutex> lock(mutex_);
            cv_.wait(lock, [this] { return pending_ready_ || !running_; });
            if (!running_ && !pending_ready_) {
                break;
            }
            frame = std::move(pending_frame_);
            prep = pending_prep_;
            is_snapshot = pending_is_snapshot_;
            snapshot_tag = pending_snapshot_tag_;
            snapshot_session_id = pending_snapshot_session_id_;
            pending_ready_ = false;
            pending_is_snapshot_ = false;
        }

        if (frame.empty() || !detector_) {
            continue;
        }

        std::vector<ItemDetection> items;
        if (is_snapshot) {
            items = cfg_.item_tile_enabled ? detector_->detectTiled(frame) : detector_->detect(frame);
            const float max_score = detector_->lastMaxScore();
            {
                std::lock_guard<std::mutex> lock(mutex_);
                latest_snapshot_items_ = items;
                latest_snapshot_tag_ = snapshot_tag;
                latest_snapshot_session_id_ = snapshot_session_id;
                latest_max_score_ = max_score;
                ++snapshot_seq_;
            }
        } else {
            items = detector_->detect(frame);
            const float max_score = detector_->lastMaxScore();
            {
                std::lock_guard<std::mutex> lock(mutex_);
                latest_items_ = items;
                latest_prep_ = prep;
                latest_max_score_ = max_score;
                ++result_seq_;
            }
        }
        infer_count_.fetch_add(1);
    }
}

}  // namespace fridge
