#pragma once

#include "fridge/core/types.hpp"
#include "fridge/inventory/item_diff.hpp"
#include "fridge/session/baseline_trust.hpp"
#include "fridge/session/hand_held_types.hpp"
#include "fridge/session/object_interaction_tracker.hpp"
#include "fridge/session/session_types.hpp"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace fridge {

struct CandidateInfo {
    FridgeEventType type = FridgeEventType::None;
    GestureType gesture = GestureType::None;
    int track_id = -1;
    float confidence = 0.f;
};

struct ConfirmedInfo {
    FridgeEventType type = FridgeEventType::None;
    std::string class_name;
    int quantity = 0;
    float confidence = 0.f;
};

struct InteractionRecord {
    int session_id = 0;
    int64_t timestamp_ms = 0;
    int active_hand_id = -1;
    float fusion_put_score = 0.f;
    float fusion_take_score = 0.f;
    float fusion_gesture_score = 0.f;
    float fusion_item_score = 0.f;
    float fusion_track_score = 0.f;
    float fusion_session_score = 0.f;
    float fusion_final_score = 0.f;
    std::vector<HandHeldFrameSample> hand_held_enter_samples;
    std::vector<HandHeldFrameSample> hand_held_leave_samples;
    std::optional<CandidateInfo> candidate;
    std::vector<ItemDetection> before_items;
    std::vector<ItemDetection> after_items;
    std::vector<ItemDetection> during_items;
    BaselineMeta before_baseline;
    BaselineMeta after_baseline;
    std::vector<ItemDetection> before_weak_items;
    std::vector<ItemDetection> after_weak_items;
    std::vector<ItemCountDelta> item_delta;
    std::optional<HandHeldEvidence> hand_held;
    std::optional<ObjectTrajectoryEvidence> object_trajectory;
    std::optional<ConfirmedInfo> confirmed;
    std::vector<ItemCountDelta> inventory_delta;
    /** auto_confirm | needs_review | ignore */
    std::string fusion_decision_tier;
    std::string fusion_review_reason;
};

struct InventoryItem {
    std::string category;
    std::string name;
    int quantity = 0;
    int64_t updated_at = 0;
    /** Belief that item is still in the fridge (0..1). */
    float confidence = 0.75f;
    /** Consecutive closed scans without seeing this class. */
    int missing_streak = 0;
    int64_t last_seen_closed_scan = 0;
};

}  // namespace fridge
