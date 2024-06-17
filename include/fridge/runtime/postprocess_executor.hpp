#pragma once

#include <atomic>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <queue>
#include <thread>

namespace fridge {

/** Shared CPU thread for YOLO decode / NMS after NPU returns. */
class PostprocessExecutor {
public:
    using Task = std::function<void()>;

    static PostprocessExecutor& instance();

    void start();
    void stop();
    bool isRunning() const { return running_; }

    void submit(Task task);

private:
    PostprocessExecutor() = default;
    void workerLoop();

    std::thread worker_;
    std::mutex queue_mu_;
    std::condition_variable queue_cv_;
    std::queue<Task> queue_;
    bool running_ = false;
};

}  // namespace fridge
