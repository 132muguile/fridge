#include "fridge/vision/async_hand_detector.hpp"

#include "fridge/core/spsc_ring_buffer.hpp"
#include "fridge/runtime/postprocess_executor.hpp"
#include "fridge/runtime/preprocess_executor.hpp"
#include "fridge/vision/hand_detector.hpp"

#include <future>
#include <iostream>
#include <memory>

namespace fridge {

AsyncHandDetector::~AsyncHandDetector() { stop(); }

bool AsyncHandDetector::start(const AppConfig& cfg) {
    stop();
    cfg_ = cfg;
    PreprocessExecutor::instance().start();
    PostprocessExecutor::instance().start();
    detector_ = std::make_unique<HandDetector>(cfg_);
    if (!detector_->init()) {
        detector_.reset();
        return false;
    }
    running_ = true;
    worker_ = std::thread(&AsyncHandDetector::workerLoop, this);
    std::cout << "[AsyncHandDetector] pipeline worker started (ring -> preprocess -> NPU -> postprocess)\n";
    return true;
}

void AsyncHandDetector::stop() {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        running_ = false;
        frame_ring_.clear();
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
    HandFrameSlot slot;
    slot.frame = std::move(detect_bgr);
    slot.prep = prep;
    slot.prep.bgr.release();
    {
        std::lock_guard<std::mutex> lock(mutex_);
        frame_ring_.push(std::move(slot));
    }
    cv_.notify_one();
}

void AsyncHandDetector::clearPending() {
    std::lock_guard<std::mutex> lock(mutex_);
    frame_ring_.clear();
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
        HandFrameSlot slot;
        {
            std::unique_lock<std::mutex> lock(mutex_);
            cv_.wait(lock, [this] { return !frame_ring_.empty() || !running_; });
            if (!running_ && frame_ring_.empty()) {
                break;
            }
            if (!frame_ring_.popLatest(slot)) {
                continue;
            }
        }

        if (slot.frame.empty() || !detector_) {
            continue;
        }

        HandDetector* det = detector_.get();
        const uint64_t job_seq = ++decode_job_seq_;

        PreprocessExecutor::instance().submit(
            PreprocessExecutor::Priority::Hand,
            [this, det, slot = std::move(slot), job_seq]() mutable {
                if (!PostprocessExecutor::instance().isRunning()) {
                    return;
                }

                RknnPreprocessResult rknn_prep;
                LetterboxMeta letterbox;
                if (!det->preprocessFrame(slot.frame, rknn_prep, letterbox)) {
                    return;
                }

                auto output = std::make_shared<InferOutput>();
                auto npu_future = std::make_shared<std::future<bool>>(
                    det->runNpuAsync(rknn_prep, letterbox, *output));
                const int cols = slot.frame.cols;
                const int rows = slot.frame.rows;
                const DetectFramePrep prep = slot.prep;

                PostprocessExecutor::instance().submit(
                    [this, det, output, npu_future, prep, cols, rows, job_seq]() mutable {
                        if (!npu_future->valid() || !npu_future->get()) {
                            return;
                        }
                        HandDetectResult result = det->decodeOutput(std::move(*output), cols, rows);
                        std::lock_guard<std::mutex> lock(mutex_);
                        if (job_seq < published_decode_seq_) {
                            return;
                        }
                        published_decode_seq_ = job_seq;
                        latest_result_ = std::move(result);
                        latest_prep_ = prep;
                        ++result_seq_;
                    });

                infer_count_.fetch_add(1);
            },
            true);
    }
}

}  // namespace fridge
