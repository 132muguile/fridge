#include "fridge/runtime/infer_pipeline_benchmark.hpp"

#include <algorithm>
#include <iostream>
#include <string>

namespace fridge {

InferPipelineBenchmark& InferPipelineBenchmark::instance() {
    static InferPipelineBenchmark bench;
    return bench;
}

void InferPipelineBenchmark::configure(bool enabled, int log_interval_ms, int window_size) {
    std::lock_guard<std::mutex> lock(mu_);
    enabled_ = enabled;
    log_interval_ms_ = std::max(500, log_interval_ms);
    window_size_ = std::clamp(window_size, 4, 256);
    hand_.window_size = window_size_;
    item_.window_size = window_size_;
}

void InferPipelineBenchmark::record(const char* stream, const InferStageTimings& timings) {
    if (!enabled_ || !stream) {
        return;
    }
    std::lock_guard<std::mutex> lock(mu_);
    recordLocked(stream, timings);
}

void InferPipelineBenchmark::recordLocked(const char* stream, const InferStageTimings& timings) {
    StreamStats* stats = nullptr;
    if (std::string(stream) == "hand") {
        stats = &hand_;
    } else if (std::string(stream) == "item") {
        stats = &item_;
    } else {
        return;
    }

    const double queue_wait = timings.queueWaitMs();
    if (stats->count < stats->window_size) {
        ++stats->count;
    } else {
        const double inv = 1.0 / static_cast<double>(stats->window_size);
        stats->sum_queue_wait_ms -= stats->sum_queue_wait_ms * inv;
        stats->sum_preprocess_ms -= stats->sum_preprocess_ms * inv;
        stats->sum_npu_ms -= stats->sum_npu_ms * inv;
        stats->sum_postprocess_ms -= stats->sum_postprocess_ms * inv;
        stats->sum_total_ms -= stats->sum_total_ms * inv;
    }

    stats->sum_queue_wait_ms += queue_wait;
    stats->sum_preprocess_ms += timings.preprocess_ms;
    stats->sum_npu_ms += timings.npu_ms;
    stats->sum_postprocess_ms += timings.postprocess_ms;
    stats->sum_total_ms += timings.total_ms;
    ++stats->index;
}

void InferPipelineBenchmark::maybeLog(int64_t now_ms) {
    if (!enabled_) {
        return;
    }
    std::lock_guard<std::mutex> lock(mu_);
    if (last_log_ms_ != 0 && now_ms - last_log_ms_ < log_interval_ms_) {
        return;
    }
    last_log_ms_ = now_ms;

    auto logOne = [](const char* stream, const StreamStats& stats) {
        if (stats.count <= 0) {
            return;
        }
        const double n = static_cast<double>(stats.count);
        std::cout << "[infer_bench] " << stream << " n=" << stats.index
                  << " queue_wait_ms=" << (stats.sum_queue_wait_ms / n)
                  << " preprocess_ms=" << (stats.sum_preprocess_ms / n)
                  << " npu_ms=" << (stats.sum_npu_ms / n)
                  << " postprocess_ms=" << (stats.sum_postprocess_ms / n)
                  << " total_ms=" << (stats.sum_total_ms / n) << "\n";
    };

    logOne("hand", hand_);
    logOne("item", item_);
}

}  // namespace fridge
