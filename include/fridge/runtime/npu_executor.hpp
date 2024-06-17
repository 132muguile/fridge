#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <future>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#include "fridge/runtime/infer_output.hpp"
#include "fridge/runtime/rknn_preprocess.hpp"
#include "fridge/runtime/tensor_desc.hpp"

#include <rknn_api.h>

namespace fridge {

/** Serializes rknn_run across all models; hand jobs preempt item jobs. */
class NpuExecutor {
public:
    enum class Priority : int {
        Hand = 0,
        Item = 1,
    };

    static NpuExecutor& instance();

    void start();
    void stop();
    bool isRunning() const { return running_; }

    /** Blocks until this job completes. */
    bool run(rknn_context ctx,
             const RknnPreprocessResult& prep,
             const InputShape& input_shape,
             const YoloV8OutputDesc& yolo,
             const OutputTensorDesc& out_desc,
             const LetterboxMeta& letterbox,
             InferOutput& output,
             Priority priority);

    /** Enqueue without blocking; caller waits on returned future. */
    std::future<bool> submitAsync(rknn_context ctx,
                                  const RknnPreprocessResult& prep,
                                  const InputShape& input_shape,
                                  const YoloV8OutputDesc& yolo,
                                  const OutputTensorDesc& out_desc,
                                  const LetterboxMeta& letterbox,
                                  InferOutput& output,
                                  Priority priority);

private:
    NpuExecutor() = default;

    struct Job {
        rknn_context ctx = 0;
        std::vector<uint8_t> input_copy;
        uint32_t input_bytes = 0;
        InputShape input_shape{};
        YoloV8OutputDesc yolo{};
        OutputTensorDesc out_desc{};
        LetterboxMeta letterbox{};
        InferOutput* output = nullptr;
        Priority priority = Priority::Item;
        bool ok = false;
        std::shared_ptr<std::promise<bool>> async_promise;
        std::mutex* done_mu = nullptr;
        std::condition_variable* done_cv = nullptr;
        bool* done = nullptr;
    };

    void workerLoop();
    std::shared_ptr<Job> dequeueJob();
    void completeJob(const std::shared_ptr<Job>& job, bool ok);
    bool executeRknn(const std::shared_ptr<Job>& job);

    std::thread worker_;
    std::mutex queue_mu_;
    std::condition_variable queue_cv_;
    std::deque<std::shared_ptr<Job>> hand_queue_;
    std::deque<std::shared_ptr<Job>> item_queue_;
    bool running_ = false;
};

}  // namespace fridge
