#include "fridge/session/interaction_orchestrator.hpp"

#include "fridge/core/types.hpp"
#include "fridge/inventory/item_diff.hpp"
#include "fridge/session/event_fusion.hpp"

#include <iostream>

namespace fridge {

InteractionOrchestrator::InteractionOrchestrator(const AppConfig& cfg, InventoryStore& inventory)
    : cfg_(cfg), inventory_(inventory), hand_held_(cfg), object_tracker_(cfg) {}

void InteractionOrchestrator::resetSession() {
    pending_snapshot_tag_ = SnapshotTag::None;
    before_items_.clear();
    after_items_.clear();
    closed_baseline_.clear();
    open_probe_.clear();
    display_items_.clear();
    pending_candidate_.reset();
    after_due_ms_ = 0;
    after_scheduled_ = false;
    pending_fuse_ = false;
    pending_fuse_ts_ = 0;
    hand_held_.reset();
    object_tracker_.reset();
}

void InteractionOrchestrator::onSessionStart(int session_id, int64_t timestamp_ms) {
    (void)timestamp_ms;
    session_id_ = session_id;
    resetSession();
    if (!cfg_.item_timed_scan_enabled) {
        requestBeforeSnapshot();
    }
}

void InteractionOrchestrator::onSessionEnd(int session_id, int64_t timestamp_ms) {
    (void)timestamp_ms;
    if (session_id_ != session_id) {
        return;
    }
    if (!cfg_.item_timed_scan_enabled) {
        requestAfterSnapshot("after_final");
    }
}

void InteractionOrchestrator::onGestureCandidate(const FridgeEvent& candidate) {
    pending_candidate_ = toCandidateInfo(candidate);
}

void InteractionOrchestrator::onHandEnter(int64_t timestamp_ms, const Rect2f& hand_box,
                                          int hand_track_id) {
    (void)timestamp_ms;
    hand_held_.onHandEnter(hand_box, hand_track_id);
    object_tracker_.reset();
    if (cfg_.item_infer_during_hand_session || !cfg_.item_timed_scan_enabled) {
        requestBeforeSnapshot();
    }
}

void InteractionOrchestrator::onHandLeave(int64_t timestamp_ms, const Rect2f& hand_box,
                                           int hand_track_id) {
    (void)timestamp_ms;
    hand_held_.onHandLeave(hand_box, hand_track_id);
    const int delay = std::max(kMinSnapshotDelayMs, cfg_.session_item_after_delay_ms);
    after_due_ms_ = timestamp_ms + delay;
    after_scheduled_ = true;
}

void InteractionOrchestrator::onHandHeldFrame(int64_t timestamp_ms, const Rect2f& hand_box,
                                              int hand_track_id,
                                              const std::vector<ItemDetection>& items, int frame_w,
                                              int frame_h) {
    if (!cfg_.hand_held_infer_enabled) {
        return;
    }
    hand_held_.pushFrame(hand_box, items);
    hand_held_.tick(timestamp_ms);
    object_tracker_.update(items, hand_box, hand_track_id, frame_w, frame_h);
    tryFuseIfReady();
}

void InteractionOrchestrator::requestBeforeSnapshot() {
    pending_snapshot_tag_ = SnapshotTag::Before;
}

void InteractionOrchestrator::requestAfterSnapshot(const char* tag) {
    if (std::string(tag) == "after_final") {
        pending_snapshot_tag_ = SnapshotTag::AfterFinal;
    } else {
        pending_snapshot_tag_ = SnapshotTag::AfterCandidate;
    }
}

void InteractionOrchestrator::tick(int64_t timestamp_ms) {
    hand_held_.tick(timestamp_ms);
    tryFuseIfReady();

    if (after_scheduled_ && timestamp_ms >= after_due_ms_ &&
        pending_snapshot_tag_ == SnapshotTag::None) {
        after_scheduled_ = false;
        requestAfterSnapshot("after_candidate");
    }
}

void InteractionOrchestrator::markSnapshotSubmitted() {
    pending_snapshot_tag_ = SnapshotTag::None;
}

std::optional<std::string_view> InteractionOrchestrator::pendingSnapshotTag() const {
    switch (pending_snapshot_tag_) {
        case SnapshotTag::Before:
            return "before";
        case SnapshotTag::AfterCandidate:
            return "after_candidate";
        case SnapshotTag::AfterFinal:
            return "after_final";
        default:
            return std::nullopt;
    }
}

CandidateInfo InteractionOrchestrator::toCandidateInfo(const FridgeEvent& e) const {
    CandidateInfo c;
    c.type = e.type;
    c.gesture = e.gesture;
    c.track_id = e.track_id;
    c.confidence = e.confidence;
    return c;
}

void InteractionOrchestrator::onSnapshotReady(const char* tag, int session_id,
                                              int64_t timestamp_ms,
                                              std::vector<ItemDetection> items) {
    if (session_id != session_id_) {
        return;
    }
    pending_snapshot_tag_ = SnapshotTag::None;
    display_items_ = items;

    const std::string tag_s(tag ? tag : "");
    if (tag_s == "before") {
        before_items_ = std::move(items);
        std::cout << "[interaction] before_items n=" << before_items_.size()
                  << " session=" << session_id_ << "\n";
        return;
    }

    after_items_ = std::move(items);
    if (tag_s == "after_candidate") {
        pending_fuse_ = true;
        pending_fuse_ts_ = timestamp_ms;
        tryFuseIfReady();
        return;
    }

    if (tag_s == "after_final") {
        InteractionRecord record;
        record.session_id = session_id_;
        record.timestamp_ms = timestamp_ms;
        record.before_items = before_items_;
        record.after_items = after_items_;
        record.item_delta =
            diffItems(before_items_, after_items_, cfg_.item_diff_iou_thresh, cfg_.item_diff_use_iou);
        emitRecord(std::move(record));
    }
}

void InteractionOrchestrator::tryFuseIfReady() {
    if (!pending_fuse_) {
        return;
    }
    if (cfg_.hand_held_infer_enabled && !hand_held_.ready()) {
        return;
    }
    tryFuseAfterCandidate(pending_fuse_ts_);
    pending_fuse_ = false;
}

void InteractionOrchestrator::tryFuseAfterCandidate(int64_t timestamp_ms) {
    InteractionRecord record;
    record.session_id = session_id_;
    record.timestamp_ms = timestamp_ms;
    record.before_items = before_items_;
    record.after_items = after_items_;
    record.item_delta = diffItems(before_items_, after_items_, cfg_.item_diff_iou_thresh,
                                  cfg_.item_hand_diff_use_iou);
    if (pending_candidate_) {
        record.candidate = *pending_candidate_;
    }

    FusionInput fin;
    fin.candidate = record.candidate;
    fin.item_delta = record.item_delta;
    if (hand_held_.ready()) {
        record.hand_held = hand_held_.evidence();
        fin.hand_held = record.hand_held;
        record.active_hand_id = hand_held_.evidence().hand_track_id;
        record.hand_held_enter_samples = hand_held_.enterSamples();
        record.hand_held_leave_samples = hand_held_.leaveSamples();
    }
    record.object_trajectory = object_tracker_.summarize();
    fin.object_trajectory = record.object_trajectory;

    const FusionScores scores = computeFusionScores(fin);
    record.fusion_put_score = scores.put;
    record.fusion_take_score = scores.take;

    record.confirmed = fuseInteraction(fin);

    if (record.confirmed) {
        const FridgeEventType t = record.confirmed->type;
        if (t == FridgeEventType::PutInConfirmed || t == FridgeEventType::TakeOutConfirmed) {
            inventory_.applyConfirmed(*record.confirmed, timestamp_ms, record.inventory_delta);
        } else if (t == FridgeEventType::PutInPending || t == FridgeEventType::TakeOutPending) {
            inventory_.addPendingAction(session_id_, timestamp_ms, *record.confirmed);
        } else if (t == FridgeEventType::NeedsReview) {
            inventory_.addNeedsReview(record);
        }
    }

    emitRecord(std::move(record));

    before_items_ = after_items_;
    after_items_.clear();
    pending_candidate_.reset();
    hand_held_.reset();
    object_tracker_.reset();
}

void InteractionOrchestrator::emitRecord(InteractionRecord record) {
    if (on_record_) {
        on_record_(record);
    }
}

void InteractionOrchestrator::onDoorOpenProbe(int session_id, int64_t timestamp_ms,
                                              const std::vector<ItemDetection>& closed_baseline,
                                              const std::vector<ItemDetection>& open_probe) {
    if (session_id != session_id_) {
        return;
    }
    closed_baseline_ = closed_baseline;
    open_probe_ = open_probe;
    before_items_ = closed_baseline;
    display_items_ = open_probe;

    InteractionRecord record;
    record.session_id = session_id;
    record.timestamp_ms = timestamp_ms;
    record.before_items = closed_baseline;
    record.after_items = open_probe;
    record.item_delta =
        diffItems(closed_baseline, open_probe, cfg_.item_diff_iou_thresh, cfg_.item_diff_use_iou);

    std::cout << "[interaction] door_open_probe (no inventory) baseline n=" << closed_baseline.size()
              << " probe n=" << open_probe.size() << " delta=" << record.item_delta.size() << "\n";
    emitRecord(std::move(record));
}

}  // namespace fridge
