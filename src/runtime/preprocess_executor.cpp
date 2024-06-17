#include "fridge/runtime/preprocess_executor.hpp"

#include <iostream>
#include <utility>

namespace fridge {

PreprocessExecutor& PreprocessExecutor::instance() {
    static PreprocessExecutor exec;
    return exec;
}

void PreprocessExecutor::start() {
    std::lock_guard<std::mutex> lock(queue_mu_);
    if (running_) {
        return;
    }
    running_ = true;
    worker_ = std::thread(&PreprocessExecutor::workerLoop, this);
    std::cout << "[PreprocessExecutor] preprocess worker started\n";
}

void PreprocessExecutor::stop() {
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
        hand_queue_.clear();
        item_queue_.clear();
    }
    std::cout << "[PreprocessExecutor] preprocess worker stopped\n";
}

void PreprocessExecutor::submit(Priority priority, Task task, bool drop_pending) {
    if (!running_ || !task) {
        return;
    }
    auto wrapped = std::make_shared<Task>(std::move(task));
    {
        std::lock_guard<std::mutex> lock(queue_mu_);
        if (priority == Priority::Hand) {
            if (drop_pending) {
                hand_queue_.clear();
            }
            hand_queue_.push_back(wrapped);
        } else {
            if (drop_pending) {
                item_queue_.clear();
            }
            item_queue_.push_back(wrapped);
        }
    }
    queue_cv_.notify_one();
}

void PreprocessExecutor::workerLoop() {
    while (true) {
        std::shared_ptr<Task> task;
        {
            std::unique_lock<std::mutex> lock(queue_mu_);
            queue_cv_.wait(lock, [this] {
                return !running_ || !hand_queue_.empty() || !item_queue_.empty();
            });
            if (!running_ && hand_queue_.empty() && item_queue_.empty()) {
                break;
            }
            if (!hand_queue_.empty()) {
                task = hand_queue_.front();
                hand_queue_.pop_front();
            } else if (!item_queue_.empty()) {
                task = item_queue_.front();
                item_queue_.pop_front();
            }
        }
        if (task && *task) {
            (*task)();
        }
    }
}

}  // namespace fridge
