#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#include <opencv2/core.hpp>

#include "fridge/core/config.hpp"
#include "fridge/session/session_types.hpp"
#include "fridge/vision/detect_frame_prep.hpp"
#include "fridge/vision/item_detector.hpp"

namespace fridge {

/** Item RKNN on a worker thread; latest frame only (same pattern as AsyncHandDetector). */
class AsyncItemDetector {
public:
    AsyncItemDetector() = default;
    ~AsyncItemDetector();

    AsyncItemDetector(const AsyncItemDetector&) = delete;
    AsyncItemDetector& operator=(const AsyncItemDetector&) = delete;

    bool start(const AppConfig& cfg);
    void stop();

    void submitDetectFrame(cv::Mat detect_bgr, const DetectFramePrep& prep);
    void submitSnapshot(cv::Mat full_bgr, const std::string& tag, int session_id);
    void clearPending();

    bool consumeIfNew(std::vector<ItemDetection>& out, DetectFramePrep& prep, uint64_t& seq);
    bool consumeSnapshotIfNew(std::string& tag, int& session_id, std::vector<ItemDetection>& out,
                              uint64_t& seq);

    uint64_t inferCount() const;
    float lastMaxScore() const;
    bool isReady() const;

private:
    void workerLoop();

    AppConfig cfg_;
    std::unique_ptr<ItemDetector> detector_;
    std::thread worker_;
    mutable std::mutex mutex_;
    std::condition_variable cv_;
    bool running_ = false;

    cv::Mat pending_frame_;
    DetectFramePrep pending_prep_;
    bool pending_ready_ = false;
    bool pending_is_snapshot_ = false;
    std::string pending_snapshot_tag_;
    int pending_snapshot_session_id_ = 0;

    std::vector<ItemDetection> latest_items_;
    DetectFramePrep latest_prep_;
    std::vector<ItemDetection> latest_snapshot_items_;
    std::string latest_snapshot_tag_;
    int latest_snapshot_session_id_ = 0;
    uint64_t snapshot_seq_ = 0;
    uint64_t snapshot_consumed_seq_ = 0;
    float latest_max_score_ = 0.f;
    uint64_t result_seq_ = 0;
    uint64_t consumed_seq_ = 0;
    std::atomic<uint64_t> infer_count_{0};
};

}  // namespace fridge
