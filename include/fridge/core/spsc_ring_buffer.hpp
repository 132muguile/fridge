#pragma once

#include <atomic>
#include <cstddef>
#include <utility>

namespace fridge {

/**
 * Single-producer / single-consumer ring buffer.
 * push() overwrites the oldest slot when full (latest-frame semantics).
 */
template <typename T, size_t Capacity>
class SpscRingBuffer {
public:
    static_assert(Capacity >= 2, "SpscRingBuffer requires Capacity >= 2");

    bool push(T item) {
        const size_t head = head_.load(std::memory_order_relaxed);
        const size_t next = (head + 1) % Capacity;
        size_t tail = tail_.load(std::memory_order_acquire);
        if (next == tail) {
            tail_.store((tail + 1) % Capacity, std::memory_order_release);
        }
        slots_[head] = std::move(item);
        head_.store(next, std::memory_order_release);
        return true;
    }

    bool pop(T& item) {
        const size_t tail = tail_.load(std::memory_order_relaxed);
        if (tail == head_.load(std::memory_order_acquire)) {
            return false;
        }
        item = std::move(slots_[tail]);
        tail_.store((tail + 1) % Capacity, std::memory_order_release);
        return true;
    }

    /** Drain intermediate frames; returns the newest queued item. */
    bool popLatest(T& item) {
        bool got = false;
        T tmp;
        while (pop(tmp)) {
            item = std::move(tmp);
            got = true;
        }
        return got;
    }

    bool empty() const {
        return tail_.load(std::memory_order_acquire) == head_.load(std::memory_order_acquire);
    }

    void clear() {
        T discarded;
        while (pop(discarded)) {
        }
    }

private:
    std::atomic<size_t> head_{0};
    std::atomic<size_t> tail_{0};
    T slots_[Capacity]{};
};

}  // namespace fridge
