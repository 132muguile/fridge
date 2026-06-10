#include "fridge/vision/async_item_detector.hpp"

#include "fridge/runtime/infer_pipeline_benchmark.hpp"
#include "fridge/runtime/npu_executor.hpp"
#include "fridge/runtime/postprocess_executor.hpp"
#include "fridge/runtime/preprocess_executor.hpp"
#include "fridge/core/thread_utils.hpp"

#include <future>
#include <iostream>
#include <memory>
#include <utility>

namespace fridge {

AsyncItemDetector::~AsyncItemDetector() { stop(); }

bool AsyncItemDetector::start(const AppConfig& cfg) {
    stop();
    cfg_ = cfg;
    PreprocessExecutor::instance().start();
    PostprocessExecutor::instance().start();
    detector_ = std::make_unique<ItemDetector>();
    if (!detector_->init(cfg)) {
        detector_.reset();
        return false;
    }
    running_ = true;
    worker_ = std::thread(&AsyncItemDetector::workerLoop, this);
    std::cout << "[AsyncItemDetector] pipeline worker started (ring -> preprocess -> NPU -> postprocess)\n";
    return true;
}

void AsyncItemDetector::stop() {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        running_ = false;
        snapshot_ready_ = false;
        snapshot_frame_.release();
        frame_ring_.clear();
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
    ItemFrameSlot slot;
    slot.frame = std::move(detect_bgr);
    slot.prep = prep;
    slot.prep.bgr.release();
    {
        std::lock_guard<std::mutex> lock(mutex_);
        frame_ring_.push(std::move(slot));
    }
    cv_.notify_one();
}

void AsyncItemDetector::submitSnapshot(cv::Mat full_bgr, const std::string& tag, int session_id) {
    if (full_bgr.empty() || tag.empty()) {
        return;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    snapshot_frame_ = std::move(full_bgr);
    snapshot_tag_ = tag;
    snapshot_session_id_ = session_id;
    snapshot_ready_ = true;
    cv_.notify_one();
}

void AsyncItemDetector::clearPending() {
    std::lock_guard<std::mutex> lock(mutex_);
    snapshot_ready_ = false;
    snapshot_frame_.release();
    frame_ring_.clear();
}

void AsyncItemDetector::setTileSelectContext(ItemTileSelectContext ctx) {
    std::lock_guard<std::mutex> lock(mutex_);
    tile_select_ctx_ = std::move(ctx);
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

void AsyncItemDetector::publishStreamResult(std::vector<ItemDetection> items, DetectFramePrep prep,
                                            float max_score) {
    std::lock_guard<std::mutex> lock(mutex_);
    latest_items_ = std::move(items);
    latest_prep_ = prep;
    latest_max_score_ = max_score;
    ++result_seq_;
}

void AsyncItemDetector::publishSnapshotResult(std::vector<ItemDetection> items,
                                              const std::string& tag, int session_id,
                                              float max_score) {
    std::lock_guard<std::mutex> lock(mutex_);
    latest_snapshot_items_ = std::move(items);
    latest_snapshot_tag_ = tag;
    latest_snapshot_session_id_ = session_id;
    latest_max_score_ = max_score;
    ++snapshot_seq_;
}

void AsyncItemDetector::runTiledJob(cv::Mat frame, bool is_snapshot, const std::string& snapshot_tag,
                                    int snapshot_session_id, DetectFramePrep prep) {
    if (!detector_) {
        return;
    }

    ItemDetector* det = detector_.get();
    const uint64_t job_seq = ++decode_job_seq_;
    ItemTileSelectContext tile_ctx;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        tile_ctx = tile_select_ctx_;
    }

    PreprocessExecutor::instance().submit(
        is_snapshot ? PreprocessExecutor::Priority::Hand : PreprocessExecutor::Priority::Item,
        [this, det, frame = std::move(frame), prep, is_snapshot, snapshot_tag, snapshot_session_id,
         job_seq, tile_ctx]() mutable {
            if (!PostprocessExecutor::instance().isRunning()) {
                return;
            }

            auto batch = std::make_shared<TiledInferBatch>();
            const ItemTileSelectContext* ctx_ptr = cfg_.item_tile_select_enabled ? &tile_ctx : nullptr;
            if (!det->beginTiledInfer(frame, *batch, ctx_ptr)) {
                return;
            }

            infer_count_.fetch_add(1);

            PostprocessExecutor::instance().submit(
                [this, det, batch, prep, is_snapshot, snapshot_tag, snapshot_session_id, job_seq]() mutable {
                    const auto items = det->finishTiledDecode(*batch, true);
                    const float max_score = det->lastMaxScore();
                    std::lock_guard<std::mutex> lock(mutex_);
                    if (is_snapshot) {
                        if (job_seq < published_snapshot_decode_seq_) {
                            return;
                        }
                        published_snapshot_decode_seq_ = job_seq;
                        latest_snapshot_items_ = items;
                        latest_snapshot_tag_ = snapshot_tag;
                        latest_snapshot_session_id_ = snapshot_session_id;
                        latest_max_score_ = max_score;
                        ++snapshot_seq_;
                    } else {
                        if (job_seq < published_stream_decode_seq_) {
                            return;
                        }
                        published_stream_decode_seq_ = job_seq;
                        latest_items_ = items;
                        latest_prep_ = prep;
                        latest_max_score_ = max_score;
                        ++result_seq_;
                    }
                });
        },
        !is_snapshot);
}

void AsyncItemDetector::runSingleFrameJob(cv::Mat frame, bool is_snapshot,
                                          const std::string& snapshot_tag, int snapshot_session_id,
                                          DetectFramePrep prep) {
    if (!detector_) {
        return;
    }

    ItemDetector* det = detector_.get();
    const uint64_t job_seq = ++decode_job_seq_;
    const auto pipeline_start = InferStageTimings::Clock::now();
    const bool bench = cfg_.infer_pipeline_benchmark_enabled;
    const char* bench_stream = is_snapshot ? "item" : "item";

    PreprocessExecutor::instance().submit(
        is_snapshot ? PreprocessExecutor::Priority::Hand : PreprocessExecutor::Priority::Item,
        [this, det, frame = std::move(frame), prep, is_snapshot, snapshot_tag, snapshot_session_id,
         job_seq, pipeline_start, bench, bench_stream]() mutable {
            if (!PostprocessExecutor::instance().isRunning()) {
                return;
            }

            auto timings = std::make_shared<InferStageTimings>();
            timings->pipeline_start = pipeline_start;
            timings->preprocess_start = InferStageTimings::Clock::now();
            timings->preprocess_queue_wait_ms =
                inferElapsedMs(pipeline_start, timings->preprocess_start);

            const auto pre_begin = timings->preprocess_start;
            RknnPreprocessResult rknn_prep;
            LetterboxMeta letterbox;
            if (!det->preprocessFrame(frame, rknn_prep, letterbox)) {
                return;
            }
            timings->preprocess_ms = inferElapsedMs(pre_begin, InferStageTimings::Clock::now());

            auto output = std::make_shared<InferOutput>();
            timings->npu_submit = InferStageTimings::Clock::now();
            auto npu_future = std::make_shared<std::future<bool>>(
                det->runNpuAsync(rknn_prep, letterbox, *output, bench ? timings : nullptr));
            const int cols = frame.cols;
            const int rows = frame.rows;

            infer_count_.fetch_add(1);
            timings->postprocess_submit = InferStageTimings::Clock::now();

            PostprocessExecutor::instance().submit(
                [this, det, output, npu_future, prep, cols, rows, is_snapshot, snapshot_tag,
                 snapshot_session_id, job_seq, timings, bench, bench_stream]() mutable {
                    timings->postprocess_start = InferStageTimings::Clock::now();
                    timings->postprocess_queue_wait_ms =
                        inferElapsedMs(timings->postprocess_submit, timings->postprocess_start);

                    if (!waitNpuFuture(*npu_future)) {
                        return;
                    }

                    const auto decode_begin = InferStageTimings::Clock::now();
                    const auto items = det->decodeOutput(std::move(*output), cols, rows, true);
                    const float max_score = det->lastMaxScore();
                    timings->postprocess_ms =
                        inferElapsedMs(decode_begin, InferStageTimings::Clock::now());
                    timings->total_ms =
                        inferElapsedMs(timings->pipeline_start, InferStageTimings::Clock::now());

                    if (bench) {
                        InferPipelineBenchmark::instance().record(bench_stream, *timings);
                    }

                    std::lock_guard<std::mutex> lock(mutex_);
                    if (is_snapshot) {
                        if (job_seq < published_snapshot_decode_seq_) {
                            return;
                        }
                        published_snapshot_decode_seq_ = job_seq;
                        latest_snapshot_items_ = items;
                        latest_snapshot_tag_ = snapshot_tag;
                        latest_snapshot_session_id_ = snapshot_session_id;
                        latest_max_score_ = max_score;
                        ++snapshot_seq_;
                    } else {
                        if (job_seq < published_stream_decode_seq_) {
                            return;
                        }
                        published_stream_decode_seq_ = job_seq;
                        latest_items_ = items;
                        latest_prep_ = prep;
                        latest_max_score_ = max_score;
                        ++result_seq_;
                    }
                });
        },
        !is_snapshot);
}

void AsyncItemDetector::workerLoop() {
    normalizeCurrentThreadScheduling();
    while (true) {
        cv::Mat frame;
        DetectFramePrep prep;
        bool is_snapshot = false;
        std::string snapshot_tag;
        int snapshot_session_id = 0;

        {
            std::unique_lock<std::mutex> lock(mutex_);
            cv_.wait(lock, [this] {
                return snapshot_ready_ || !frame_ring_.empty() || !running_;
            });
            if (!running_ && !snapshot_ready_ && frame_ring_.empty()) {
                break;
            }
            if (snapshot_ready_) {
                frame = std::move(snapshot_frame_);
                snapshot_tag = snapshot_tag_;
                snapshot_session_id = snapshot_session_id_;
                snapshot_ready_ = false;
                is_snapshot = true;
            } else {
                ItemFrameSlot slot;
                if (!frame_ring_.popLatest(slot)) {
                    continue;
                }
                frame = std::move(slot.frame);
                prep = slot.prep;
            }
        }

        if (frame.empty()) {
            continue;
        }

        if (cfg_.item_tile_enabled) {
            runTiledJob(std::move(frame), is_snapshot, snapshot_tag, snapshot_session_id, prep);
        } else {
            runSingleFrameJob(std::move(frame), is_snapshot, snapshot_tag, snapshot_session_id,
                              prep);
        }
    }
}

}  // namespace fridge
