#pragma once

#include <cstdint>
#include <string>

#include "fridge/core/types.hpp"

namespace fridge {

enum class HandContactState {
    None = 0,
    Near,
    Contact,
    Occluded
};

/** Per-frame vote: item detection overlapping the hand box. */
struct HandHeldFrameSample {
    bool holding = false;
    std::string dominant_class;
    float best_score = 0.f;
    float held_score = 0.f;
    float contact_score = 0.f;
    float overlap_score = 0.f;
    float distance_score = 0.f;
    float temporal_near_hand_score = 0.f;
    float same_motion_score = 0.f;
    float object_persistence_score = 0.f;
    int near_hand_streak = 0;
    bool occlusion_flag = false;
    HandContactState contact_state = HandContactState::None;
    float contact_confidence = 0.f;
};

/** Cross-frame state for contact / motion scoring in HandHeldSampler. */
struct HandHeldMotionState {
    bool has_prev = false;
    Rect2f prev_hand_box{};
    Rect2f prev_item_box{};
    int near_hand_streak = 0;
    float prev_item_area = 0.f;
    bool occlusion_active = false;
};

/** Aggregated enter-window vs leave-window hand-held state. */
struct HandHeldEvidence {
    bool enter_valid = false;
    bool leave_valid = false;
    bool holding_on_enter = false;
    bool holding_on_leave = false;
    std::string class_on_enter;
    std::string class_on_leave;
    float confidence_enter = 0.f;
    float confidence_leave = 0.f;
    int enter_sample_count = 0;
    int leave_sample_count = 0;
    int hand_track_id = -1;
};

enum class HandHeldInferredAction {
    Unknown = 0,
    None,
    PutIn,
    TakeOut,
    Ambiguous
};

/** enter 持物 + leave 空手 → 放入；enter 空手 + leave 持物 → 取出。 */
HandHeldInferredAction inferHandHeldAction(const HandHeldEvidence& evidence);

}  // namespace fridge
