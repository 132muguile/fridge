#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <thread>

#include <opencv2/core.hpp>

#include "fridge/core/config.hpp"
#include "fridge/vision/hand_detect_result.hpp"
#include "fridge/vision/detect_frame_prep.hpp"
#include "fridge/core/spsc_ring_buffer.hpp"
#include "fridge/vision/hand_detector.hpp"

namespace fridge {

struct HandFrameSlot {
    cv::Mat frame;
    DetectFramePrep prep;
};

/** Async hand pipeline: ring -> PreprocessExecutor -> NpuExecutor -> PostprocessExecutor. */
class AsyncHandDetector {
public:
    AsyncHandDetector() = default;
    ~AsyncHandDetector();

    AsyncHandDetector(const AsyncHandDetector&) = delete;
    AsyncHandDetector& operator=(const AsyncHandDetector&) = delete;

    bool start(const AppConfig& cfg);
    void stop();

    /** Non-blocking: replaces any pending frame; old pending frame is dropped. */
    void submitDetectFrame(cv::Mat detect_bgr, const DetectFramePrep& prep);

    /** Drop any queued frame (e.g. before item RKNN while door closed). */
    void clearPending();

    /** Returns true when a new inference result is available (not yet consumed). */
    bool consumeIfNew(HandDetectResult& out, DetectFramePrep& prep, uint64_t& seq);

    uint64_t inferCount() const;
    bool isRunning() const;

private:
    void workerLoop();

    AppConfig cfg_;
    std::unique_ptr<HandDetector> detector_;
    std::thread worker_;
    std::mutex mutex_;
    std::condition_variable cv_;
    bool running_ = false;

    static constexpr size_t kFrameRingCap = 3;
    SpscRingBuffer<HandFrameSlot, kFrameRingCap> frame_ring_;

    HandDetectResult latest_result_;
    DetectFramePrep latest_prep_;
    uint64_t result_seq_ = 0;
    uint64_t consumed_seq_ = 0;
    std::atomic<uint64_t> infer_count_{0};
    std::atomic<uint64_t> decode_job_seq_{0};
    uint64_t published_decode_seq_ = 0;
};

}  // namespace fridge
