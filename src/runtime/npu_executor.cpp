#include "fridge/runtime/npu_executor.hpp"

#include <cstring>
#include <iostream>
#include <utility>

#include "fridge/core/thread_utils.hpp"

namespace fridge {

NpuExecutor& NpuExecutor::instance() {
    static NpuExecutor exec;
    return exec;
}

void NpuExecutor::start() {
    std::lock_guard<std::mutex> lock(queue_mu_);
    if (running_) {
        return;
    }
    running_ = true;
    worker_ = std::thread(&NpuExecutor::workerLoop, this);
    std::cout << "[NpuExecutor] NPU worker started (hand priority > item, async queue)\n";
}

void NpuExecutor::stop() {
    {
        std::lock_guard<std::mutex> lock(queue_mu_);
        if (!running_) {
            return;
        }
        running_ = false;
        cancelQueue(hand_queue_);
        cancelQueue(item_queue_);
    }
    queue_cv_.notify_all();
    if (worker_.joinable()) {
        worker_.join();
    }
    std::cout << "[NpuExecutor] NPU worker stopped\n";
}

void NpuExecutor::clearItemQueue() {
    std::lock_guard<std::mutex> lock(queue_mu_);
    cancelQueue(item_queue_);
}

void NpuExecutor::cancelQueue(std::deque<std::shared_ptr<Job>>& queue) {
    for (const auto& job : queue) {
        completeJob(job, false);
    }
    queue.clear();
}

void NpuExecutor::completeJob(const std::shared_ptr<Job>& job, bool ok) {
    if (!job) {
        return;
    }
    if (job->completed.exchange(true)) {
        return;
    }
    job->ok = ok;
    if (job->async_promise) {
        job->async_promise->set_value(ok);
        return;
    }
    if (job->done_mu && job->done_cv && job->done) {
        std::lock_guard<std::mutex> lock(*job->done_mu);
        *job->done = true;
        job->done_cv->notify_one();
    }
}

bool NpuExecutor::executeRknn(const std::shared_ptr<Job>& job) {
    if (!job || job->ctx == 0 || job->input_copy.empty() || !job->output) {
        return false;
    }

    rknn_input input{};
    input.index = 0;
    input.type = RKNN_TENSOR_UINT8;
    input.fmt = RKNN_TENSOR_NHWC;
    input.size = job->input_bytes;
    input.buf = job->input_copy.data();
    input.pass_through = 0;

    if (rknn_inputs_set(job->ctx, 1, &input) < 0) {
        return false;
    }
    if (rknn_run(job->ctx, nullptr) < 0) {
        return false;
    }

    const bool want_float = (job->out_desc.elem_type == TensorElemType::Float32);
    rknn_output out_tensor{};
    out_tensor.want_float = want_float ? 1 : 0;
    out_tensor.is_prealloc = 0;
    if (rknn_outputs_get(job->ctx, 1, &out_tensor, nullptr) < 0 || !out_tensor.buf) {
        if (out_tensor.buf) {
            rknn_outputs_release(job->ctx, 1, &out_tensor);
        }
        return false;
    }

    const size_t elem_count = static_cast<size_t>(job->yolo.num_classes + 4) *
                              static_cast<size_t>(job->yolo.num_boxes);
    InferOutput& output = *job->output;
    output.tensor.clear();
    output.raw.clear();
    output.output_desc = job->out_desc;
    output.input = job->input_shape;
    output.yolo = job->yolo;
    output.letterbox = job->letterbox;

    bool ok = false;
    if (want_float) {
        output.tensor.assign(static_cast<float*>(out_tensor.buf),
                             static_cast<float*>(out_tensor.buf) + elem_count);
        ok = true;
    } else {
        const size_t nbytes = out_tensor.size > 0 ? static_cast<size_t>(out_tensor.size)
                                                  : job->out_desc.byte_size;
        if (nbytes > 0) {
            output.raw.resize(nbytes);
            std::memcpy(output.raw.data(), out_tensor.buf, nbytes);
            ok = true;
        }
    }
    rknn_outputs_release(job->ctx, 1, &out_tensor);
    return ok;
}

std::future<bool> NpuExecutor::submitAsync(rknn_context ctx,
                                             const RknnPreprocessResult& prep,
                                             const InputShape& input_shape,
                                             const YoloV8OutputDesc& yolo,
                                             const OutputTensorDesc& out_desc,
                                             const LetterboxMeta& letterbox,
                                             InferOutput& output,
                                             Priority priority,
                                             const std::shared_ptr<InferStageTimings>& timings) {
    std::promise<bool> broken;
    broken.set_value(false);
    if (!running_ || ctx == 0 || prep.nhwc.empty()) {
        return broken.get_future();
    }

    auto job = std::make_shared<Job>();
    job->ctx = ctx;
    job->input_copy = prep.nhwc;
    job->input_bytes = static_cast<uint32_t>(prep.nhwc.size());
    job->input_shape = input_shape;
    job->yolo = yolo;
    job->out_desc = out_desc;
    job->letterbox = letterbox;
    job->output = &output;
    job->priority = priority;
    job->timings = timings;
    job->enqueued_at = std::chrono::steady_clock::now();
    job->async_promise = std::make_shared<std::promise<bool>>();
    std::future<bool> fut = job->async_promise->get_future();

    {
        std::lock_guard<std::mutex> lock(queue_mu_);
        if (priority == Priority::Hand) {
            cancelQueue(item_queue_);
            hand_queue_.push_back(job);
        } else {
            item_queue_.push_back(job);
        }
    }
    queue_cv_.notify_one();
    return fut;
}

bool NpuExecutor::run(rknn_context ctx,
                      const RknnPreprocessResult& prep,
                      const InputShape& input_shape,
                      const YoloV8OutputDesc& yolo,
                      const OutputTensorDesc& out_desc,
                      const LetterboxMeta& letterbox,
                      InferOutput& output,
                      Priority priority) {
    if (!running_ || ctx == 0 || prep.nhwc.empty()) {
        return false;
    }

    auto job = std::make_shared<Job>();
    job->ctx = ctx;
    job->input_copy = prep.nhwc;
    job->input_bytes = static_cast<uint32_t>(prep.nhwc.size());
    job->input_shape = input_shape;
    job->yolo = yolo;
    job->out_desc = out_desc;
    job->letterbox = letterbox;
    job->output = &output;
    job->priority = priority;
    job->enqueued_at = std::chrono::steady_clock::now();

    std::mutex done_mu;
    std::condition_variable done_cv;
    bool done = false;
    job->done_mu = &done_mu;
    job->done_cv = &done_cv;
    job->done = &done;

    {
        std::lock_guard<std::mutex> lock(queue_mu_);
        if (priority == Priority::Hand) {
            cancelQueue(item_queue_);
            hand_queue_.push_back(job);
        } else {
            item_queue_.push_back(job);
        }
    }
    queue_cv_.notify_one();

    std::unique_lock<std::mutex> lock(done_mu);
    done_cv.wait(lock, [&done] { return done; });
    return job->ok;
}

std::shared_ptr<NpuExecutor::Job> NpuExecutor::dequeueJob() {
    if (!hand_queue_.empty()) {
        std::shared_ptr<Job> job = hand_queue_.front();
        hand_queue_.pop_front();
        return job;
    }
    if (!item_queue_.empty()) {
        std::shared_ptr<Job> job = item_queue_.front();
        item_queue_.pop_front();
        return job;
    }
    return nullptr;
}

void NpuExecutor::workerLoop() {
    normalizeCurrentThreadScheduling();
    while (true) {
        std::shared_ptr<Job> job;
        {
            std::unique_lock<std::mutex> lock(queue_mu_);
            queue_cv_.wait(lock, [this] {
                return !running_ || !hand_queue_.empty() || !item_queue_.empty();
            });
            if (!running_ && hand_queue_.empty() && item_queue_.empty()) {
                break;
            }
            job = dequeueJob();
        }
        if (!job) {
            continue;
        }

        const auto npu_start = std::chrono::steady_clock::now();
        if (job->timings) {
            job->timings->npu_queue_wait_ms =
                inferElapsedMs(job->enqueued_at, npu_start);
        }
        const bool ok = executeRknn(job);
        if (job->timings) {
            job->timings->npu_ms = inferElapsedMs(npu_start, std::chrono::steady_clock::now());
        }
        completeJob(job, ok);
    }
}

}  // namespace fridge
