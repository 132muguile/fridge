#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <opencv2/core.hpp>

#include "fridge/core/config.hpp"
#include "fridge/core/spsc_ring_buffer.hpp"
#include "fridge/session/session_types.hpp"
#include "fridge/vision/detect_frame_prep.hpp"
#include "fridge/vision/item_detector.hpp"
#include "fridge/vision/tile_selector.hpp"

namespace fridge {

struct ItemFrameSlot {
    cv::Mat frame;
    DetectFramePrep prep;
};

/** Item pipeline: ring -> PreprocessExecutor -> NpuExecutor -> PostprocessExecutor. */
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
    void setTileSelectContext(ItemTileSelectContext ctx);

    bool consumeIfNew(std::vector<ItemDetection>& out, DetectFramePrep& prep, uint64_t& seq);
    bool consumeSnapshotIfNew(std::string& tag, int& session_id, std::vector<ItemDetection>& out,
                              uint64_t& seq);

    uint64_t inferCount() const;
    float lastMaxScore() const;
    bool isReady() const;

private:
    void workerLoop();
    void publishStreamResult(std::vector<ItemDetection> items, DetectFramePrep prep, float max_score);
    void publishSnapshotResult(std::vector<ItemDetection> items, const std::string& tag, int session_id,
                               float max_score);
    void runTiledJob(cv::Mat frame, bool is_snapshot, const std::string& snapshot_tag,
                     int snapshot_session_id, DetectFramePrep prep);
    void runSingleFrameJob(cv::Mat frame, bool is_snapshot, const std::string& snapshot_tag,
                           int snapshot_session_id, DetectFramePrep prep);

    AppConfig cfg_;
    std::unique_ptr<ItemDetector> detector_;
    std::thread worker_;
    mutable std::mutex mutex_;
    std::condition_variable cv_;
    bool running_ = false;

    static constexpr size_t kFrameRingCap = 3;
    SpscRingBuffer<ItemFrameSlot, kFrameRingCap> frame_ring_;

    bool snapshot_ready_ = false;
    cv::Mat snapshot_frame_;
    std::string snapshot_tag_;
    int snapshot_session_id_ = 0;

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
    std::atomic<uint64_t> decode_job_seq_{0};
    uint64_t published_stream_decode_seq_ = 0;
    uint64_t published_snapshot_decode_seq_ = 0;

    ItemTileSelectContext tile_select_ctx_;
};

}  // namespace fridge
