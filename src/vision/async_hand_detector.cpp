#include "fridge/vision/async_hand_detector.hpp"

#include "fridge/vision/hand_detector.hpp"

#include <iostream>

namespace fridge {

AsyncHandDetector::~AsyncHandDetector() { stop(); }

bool AsyncHandDetector::start(const AppConfig& cfg) {
    stop();
    cfg_ = cfg;
    detector_ = std::make_unique<HandDetector>(cfg_);
    if (!detector_->init()) {
        detector_.reset();
        return false;
    }
    running_ = true;
    worker_ = std::thread(&AsyncHandDetector::workerLoop, this);
    std::cout << "[AsyncHandDetector] worker started (latest-frame only)\n";
    return true;
}

void AsyncHandDetector::stop() {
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

void AsyncHandDetector::submitDetectFrame(cv::Mat detect_bgr, const DetectFramePrep& prep) {
    if (detect_bgr.empty()) {
        return;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    pending_frame_ = std::move(detect_bgr);
    pending_prep_ = prep;
    pending_prep_.bgr.release();  // frame in pending_frame_; keep detect_w/h/to_map_* for consume
    pending_ready_ = true;
    cv_.notify_one();
}

void AsyncHandDetector::clearPending() {
    std::lock_guard<std::mutex> lock(mutex_);
    pending_ready_ = false;
    pending_frame_.release();
}

bool AsyncHandDetector::consumeIfNew(HandDetectResult& out, DetectFramePrep& prep, uint64_t& seq) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (result_seq_ == 0 || result_seq_ == consumed_seq_) {
        return false;
    }
    out = latest_result_;
    prep = latest_prep_;
    seq = result_seq_;
    consumed_seq_ = seq;
    return true;
}

uint64_t AsyncHandDetector::inferCount() const { return infer_count_.load(); }

bool AsyncHandDetector::isRunning() const { return running_; }

void AsyncHandDetector::workerLoop() {
    while (true) {
        cv::Mat frame;
        DetectFramePrep prep;
        {
            std::unique_lock<std::mutex> lock(mutex_);
            cv_.wait(lock, [this] { return pending_ready_ || !running_; });
            if (!running_ && !pending_ready_) {
                break;
            }
            frame = std::move(pending_frame_);
            prep = pending_prep_;
            pending_ready_ = false;
        }

        if (frame.empty() || !detector_) {
            continue;
        }

        HandDetectResult result = detector_->detect(frame);

        {
            std::lock_guard<std::mutex> lock(mutex_);
            latest_result_ = std::move(result);
            latest_prep_ = prep;
            ++result_seq_;
        }
        infer_count_.fetch_add(1);
    }
}

}  // namespace fridge
