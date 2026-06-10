#include "fridge/session/item_scan_scheduler.hpp"

#include <iostream>

namespace fridge {

ItemScanScheduler::ItemScanScheduler(const AppConfig& cfg)
    : cfg_(cfg), closed_buffer_(cfg), open_buffer_(cfg) {}

void ItemScanScheduler::onDoorClosed(int64_t timestamp_ms) {
    if (!cfg_.item_timed_scan_enabled) {
        return;
    }
    closed_buffer_.reset();
    closed_baseline_.clear();
    closed_baseline_valid_ = false;
    closed_baseline_ts_ms_ = 0;
    closed_baseline_frame_count_ = 0;
    phase_ = Phase::ClosedScan;
    scanning_ = true;
    scan_until_ms_ = timestamp_ms + std::max(1000, cfg_.item_closed_scan_duration_ms);
    closed_baseline_ready_ = false;
    open_snapshot_ready_ = false;
    std::cout << "[item_scan] door_closed -> scan " << cfg_.item_closed_scan_duration_ms
              << "ms for baseline (window aggregate)\n";
}

void ItemScanScheduler::onDoorOpen(int64_t timestamp_ms) {
    if (!cfg_.item_timed_scan_enabled) {
        return;
    }
    if (cfg_.item_open_scan_duration_ms <= 0) {
        return;
    }
    open_buffer_.reset();
    open_snapshot_.clear();
    phase_ = Phase::OpenScan;
    scanning_ = true;
    scan_until_ms_ = timestamp_ms + std::max(200, cfg_.item_open_scan_duration_ms);
    open_snapshot_ready_ = false;
    std::cout << "[item_scan] door_open -> scan " << cfg_.item_open_scan_duration_ms
              << "ms then hand infer (window aggregate)\n";
}

void ItemScanScheduler::tick(int64_t timestamp_ms) {
    if (!scanning_ || timestamp_ms < scan_until_ms_) {
        return;
    }
    scanning_ = false;
    if (phase_ == Phase::ClosedScan) {
        closed_baseline_ = closed_buffer_.finalizeStable();
        closed_baseline_ready_ = true;
        closed_baseline_valid_ = true;
        closed_baseline_ts_ms_ = timestamp_ms;
        closed_baseline_frame_count_ = closed_buffer_.frameCount();
        std::cout << "[item_scan] closed window done baseline n=" << closed_baseline_.size()
                  << " frames=" << closed_baseline_frame_count_ << "\n";
    } else if (phase_ == Phase::OpenScan) {
        open_snapshot_ = open_buffer_.finalizeStable();
        open_snapshot_ready_ = true;
        std::cout << "[item_scan] open window done snapshot n=" << open_snapshot_.size()
                  << " frames=" << open_buffer_.frameCount() << " (hand infer enabled)\n";
    }
    phase_ = Phase::Idle;
}

bool ItemScanScheduler::allowItemInfer(int64_t timestamp_ms, DoorState door) const {
    if (!cfg_.item_timed_scan_enabled || !scanning_ || timestamp_ms >= scan_until_ms_) {
        return false;
    }
    if (phase_ == Phase::ClosedScan && door == DoorState::Closed) {
        return true;
    }
    if (phase_ == Phase::OpenScan && door == DoorState::Open) {
        return true;
    }
    return false;
}

bool ItemScanScheduler::allowHandInfer(int64_t timestamp_ms, DoorState door) const {
    if (!cfg_.item_timed_scan_enabled) {
        return true;
    }
    if (door != DoorState::Open) {
        return true;
    }
    if (phase_ == Phase::OpenScan && scanning_ && timestamp_ms < scan_until_ms_) {
        return false;
    }
    return true;
}

const char* ItemScanScheduler::phaseName() const {
    switch (phase_) {
        case Phase::ClosedScan:
            return "closed_item_scan";
        case Phase::OpenScan:
            return "open_item_scan";
        default:
            return "idle";
    }
}

bool ItemScanScheduler::consumeClosedBaselineReady() {
    if (!closed_baseline_ready_) {
        return false;
    }
    closed_baseline_ready_ = false;
    return true;
}

bool ItemScanScheduler::consumeOpenSnapshotReady() {
    if (!open_snapshot_ready_) {
        return false;
    }
    open_snapshot_ready_ = false;
    return true;
}

void ItemScanScheduler::setClosedBaseline(std::vector<ItemDetection> items) {
    closed_baseline_ = std::move(items);
    closed_baseline_valid_ = true;
}

int64_t ItemScanScheduler::closedBaselineAgeMs(int64_t timestamp_ms) const {
    if (!closed_baseline_valid_ || closed_baseline_ts_ms_ <= 0) {
        return -1;
    }
    return std::max<int64_t>(0, timestamp_ms - closed_baseline_ts_ms_);
}

void ItemScanScheduler::updateRunningSnapshot(const std::vector<ItemDetection>& items) {
    if (phase_ == Phase::ClosedScan) {
        closed_buffer_.pushFrame(items);
    } else if (phase_ == Phase::OpenScan) {
        open_buffer_.pushFrame(items);
    }
}

}  // namespace fridge
