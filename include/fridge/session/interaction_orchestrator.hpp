#pragma once

#include "fridge/core/config.hpp"
#include "fridge/core/types.hpp"
#include "fridge/inventory/inventory_store.hpp"
#include "fridge/session/hand_held_sampler.hpp"
#include "fridge/session/interaction_types.hpp"
#include "fridge/session/object_interaction_tracker.hpp"

#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace fridge {

using InteractionCallback = std::function<void(const InteractionRecord&)>;

/** Session-scoped before/after snapshots, diff, fusion, inventory updates. */
class InteractionOrchestrator {
public:
    explicit InteractionOrchestrator(const AppConfig& cfg, InventoryStore& inventory);

    void resetSession();
    void onSessionStart(int session_id, int64_t timestamp_ms);
    void onSessionEnd(int session_id, int64_t timestamp_ms);
    void onGestureCandidate(const FridgeEvent& candidate);
    void onHandEnter(int64_t timestamp_ms, const Rect2f& hand_box, int hand_track_id);
    void onHandLeave(int64_t timestamp_ms, const Rect2f& hand_box, int hand_track_id);
    void onHandHeldFrame(int64_t timestamp_ms, const Rect2f& hand_box, int hand_track_id,
                         const std::vector<ItemDetection>& items, int frame_w, int frame_h);

    void requestBeforeSnapshot();
    void requestAfterSnapshot(const char* tag);
    void tick(int64_t timestamp_ms);

    bool needsSnapshot() const { return pending_snapshot_tag_ != SnapshotTag::None; }
    void markSnapshotSubmitted();
    std::optional<std::string_view> pendingSnapshotTag() const;
    int pendingSnapshotSessionId() const { return session_id_; }

    void onSnapshotReady(const char* tag, int session_id, int64_t timestamp_ms,
                         std::vector<ItemDetection> items);

    /** Open 1s probe only: seeds interior baseline, never confirms inventory. */
    void onDoorOpenProbe(int session_id, int64_t timestamp_ms,
                         const std::vector<ItemDetection>& closed_baseline,
                         const std::vector<ItemDetection>& open_probe);

    const std::vector<ItemDetection>& displayItems() const { return display_items_; }
    int sessionNearHandStreak() const { return object_tracker_.maxNearHandStreak(); }

private:
    enum class SnapshotTag {
        None = 0,
        Before,
        AfterCandidate,
        AfterFinal
    };

    void tryFuseAfterCandidate(int64_t timestamp_ms);
    void tryFuseIfReady();
    void emitRecord(InteractionRecord record);
    void setPipelinePhase(InteractionPipelinePhase phase, const char* reason);
    CandidateInfo toCandidateInfo(const FridgeEvent& e) const;

    AppConfig cfg_;
    InventoryStore& inventory_;
    InteractionCallback on_record_;

    int session_id_ = 0;
    SnapshotTag pending_snapshot_tag_ = SnapshotTag::None;

    std::vector<ItemDetection> before_items_;
    std::vector<ItemDetection> after_items_;
    std::vector<std::vector<ItemDetection>> after_aggregate_buffer_;
    std::vector<ItemDetection> closed_baseline_;
    std::vector<ItemDetection> open_probe_;
    std::vector<ItemDetection> display_items_;
    std::optional<CandidateInfo> pending_candidate_;

    HandHeldSampler hand_held_;
    ObjectInteractionTracker object_tracker_;

    int64_t after_due_ms_ = 0;
    bool after_scheduled_ = false;
    bool pending_fuse_ = false;
    int64_t pending_fuse_ts_ = 0;
    InteractionPipelinePhase pipeline_phase_ = InteractionPipelinePhase::Standby;

public:
    void setInteractionCallback(InteractionCallback cb) { on_record_ = std::move(cb); }
};

}  // namespace fridge
