#pragma once

#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>

#include "fridge/runtime/preprocess_buffer_pool.hpp"

namespace fridge {

/** Shared CPU thread for letterbox/RGA/tile prep before NPU enqueue. */
class PreprocessExecutor {
public:
    enum class Priority : int {
        Hand = 0,
        Item = 1,
    };

    using Task = std::function<void()>;

    static PreprocessExecutor& instance();

    void start();
    void stop();
    bool isRunning() const { return running_; }

    /** Worker-owned letterbox/RGA scratch buffers (not a thread pool). */
    PreprocessBufferPool& bufferPool() { return buffer_pool_; }

    /**
     * Enqueue preprocess work. Hand jobs preempt item jobs on dequeue.
     * When drop_pending is true, unstarted jobs of the same priority are discarded
     * (keeps only the latest frame for that stream).
     */
    void submit(Priority priority, Task task, bool drop_pending = false);

private:
    PreprocessExecutor() = default;
    void workerLoop();

    PreprocessBufferPool buffer_pool_;
    std::thread worker_;
    std::mutex queue_mu_;
    std::condition_variable queue_cv_;
    std::deque<std::shared_ptr<Task>> hand_queue_;
    std::deque<std::shared_ptr<Task>> item_queue_;
    bool running_ = false;
};

}  // namespace fridge
