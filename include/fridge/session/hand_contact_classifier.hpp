#pragma once

#include "fridge/core/config.hpp"
#include "fridge/core/types.hpp"
#include "fridge/session/hand_held_types.hpp"
#include "fridge/session/session_types.hpp"

namespace fridge {

struct HandContactResult {
    HandContactState state = HandContactState::None;
    float confidence = 0.f;
    std::string linked_class;
    float same_motion_score = 0.f;
    int near_hand_streak = 0;
};

HandContactResult classifyHandContact(const AppConfig& cfg, const Rect2f& hand_box,
                                      const std::vector<ItemDetection>& items,
                                      HandHeldMotionState* motion);

const char* handContactStateName(HandContactState state);

}  // namespace fridge
