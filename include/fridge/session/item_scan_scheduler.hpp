#pragma once

#include "fridge/core/config.hpp"
#include "fridge/inventory/item_scan_aggregate.hpp"
#include "fridge/session/session_types.hpp"

#include <cstdint>
#include <vector>

namespace fridge {

/** Timed item windows: closed 10s baseline, open 1s snapshot, then hands. */
class ItemScanScheduler {
public:
    explicit ItemScanScheduler(const AppConfig& cfg);

    void onDoorClosed(int64_t timestamp_ms);
    void onDoorOpen(int64_t timestamp_ms);
    void tick(int64_t timestamp_ms);

    bool allowItemInfer(int64_t timestamp_ms, DoorState door) const;
    /** When timed scan enabled, gate hand infer during open 1s window. */
    bool allowHandInfer(int64_t timestamp_ms, DoorState door) const;

    bool scanning() const { return scanning_; }
    const char* phaseName() const;

    /** Called when a timed window ends. */
    bool consumeClosedBaselineReady();
    bool consumeOpenSnapshotReady();

    void setClosedBaseline(std::vector<ItemDetection> items);
    void updateRunningSnapshot(const std::vector<ItemDetection>& items);
    const std::vector<ItemDetection>& closedBaseline() const { return closed_baseline_; }
    const std::vector<ItemDetection>& openSnapshot() const { return open_snapshot_; }

    bool hasClosedBaseline() const { return closed_baseline_valid_; }
    int64_t closedBaselineTimestampMs() const { return closed_baseline_ts_ms_; }
    int closedBaselineFrameCount() const { return closed_baseline_frame_count_; }
    int64_t closedBaselineAgeMs(int64_t timestamp_ms) const;

private:
    enum class Phase {
        Idle = 0,
        ClosedScan,
        OpenScan
    };

    AppConfig cfg_;
    Phase phase_ = Phase::Idle;
    bool scanning_ = false;
    int64_t scan_until_ms_ = 0;
    bool closed_baseline_ready_ = false;
    bool open_snapshot_ready_ = false;
    bool closed_baseline_valid_ = false;
    int64_t closed_baseline_ts_ms_ = 0;
    int closed_baseline_frame_count_ = 0;
    std::vector<ItemDetection> closed_baseline_;
    std::vector<ItemDetection> open_snapshot_;
    ItemScanWindowBuffer closed_buffer_;
    ItemScanWindowBuffer open_buffer_;
};

}  // namespace fridge
