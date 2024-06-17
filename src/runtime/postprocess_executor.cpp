#include "fridge/runtime/postprocess_executor.hpp"

#include <iostream>
#include <utility>

namespace fridge {

PostprocessExecutor& PostprocessExecutor::instance() {
    static PostprocessExecutor exec;
    return exec;
}

void PostprocessExecutor::start() {
    std::lock_guard<std::mutex> lock(queue_mu_);
    if (running_) {
        return;
    }
    running_ = true;
    worker_ = std::thread(&PostprocessExecutor::workerLoop, this);
    std::cout << "[PostprocessExecutor] decode worker started\n";
}

void PostprocessExecutor::stop() {
    {
        std::lock_guard<std::mutex> lock(queue_mu_);
        if (!running_) {
            return;
        }
        running_ = false;
    }
    queue_cv_.notify_all();
    if (worker_.joinable()) {
        worker_.join();
    }
    {
        std::lock_guard<std::mutex> lock(queue_mu_);
        while (!queue_.empty()) {
            queue_.pop();
        }
    }
    std::cout << "[PostprocessExecutor] decode worker stopped\n";
}

void PostprocessExecutor::submit(Task task) {
    if (!running_) {
        return;
    }
    {
        std::lock_guard<std::mutex> lock(queue_mu_);
        queue_.push(std::move(task));
    }
    queue_cv_.notify_one();
}

void PostprocessExecutor::workerLoop() {
    while (true) {
        Task task;
        {
            std::unique_lock<std::mutex> lock(queue_mu_);
            queue_cv_.wait(lock, [this] { return !running_ || !queue_.empty(); });
            if (!running_ && queue_.empty()) {
                break;
            }
            task = std::move(queue_.front());
            queue_.pop();
        }
        if (task) {
            task();
        }
    }
}

}  // namespace fridge
