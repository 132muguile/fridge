#pragma once

#include <chrono>
#include <cstdint>
#include <mutex>
#include <string>

namespace fridge {

struct InferStageTimings {
    using Clock = std::chrono::steady_clock;

    Clock::time_point pipeline_start{};
    Clock::time_point preprocess_submit{};
    Clock::time_point preprocess_start{};
    Clock::time_point npu_submit{};
    Clock::time_point postprocess_submit{};
    Clock::time_point postprocess_start{};

    double preprocess_queue_wait_ms = 0;
    double preprocess_ms = 0;
    double npu_queue_wait_ms = 0;
    double npu_ms = 0;
    double postprocess_queue_wait_ms = 0;
    double postprocess_ms = 0;
    double total_ms = 0;

    double queueWaitMs() const {
        return preprocess_queue_wait_ms + npu_queue_wait_ms + postprocess_queue_wait_ms;
    }
};

inline double inferElapsedMs(InferStageTimings::Clock::time_point from,
                             InferStageTimings::Clock::time_point to) {
    return std::chrono::duration<double, std::milli>(to - from).count();
}

/** Rolling per-stream averages for segmented infer pipeline timing. */
class InferPipelineBenchmark {
public:
    static InferPipelineBenchmark& instance();

    void configure(bool enabled, int log_interval_ms, int window_size);
    void record(const char* stream, const InferStageTimings& timings);
    void maybeLog(int64_t now_ms);

private:
    struct StreamStats {
        int window_size = 32;
        int count = 0;
        int index = 0;
        double sum_queue_wait_ms = 0;
        double sum_preprocess_ms = 0;
        double sum_npu_ms = 0;
        double sum_postprocess_ms = 0;
        double sum_total_ms = 0;
    };

    void recordLocked(const char* stream, const InferStageTimings& timings);

    bool enabled_ = false;
    int log_interval_ms_ = 5000;
    int window_size_ = 32;
    int64_t last_log_ms_ = 0;
    std::mutex mu_;
    StreamStats hand_;
    StreamStats item_;
};

}  // namespace fridge
