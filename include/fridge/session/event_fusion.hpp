#pragma once

#include "fridge/core/types.hpp"
#include "fridge/inventory/item_diff.hpp"
#include "fridge/session/hand_held_types.hpp"
#include "fridge/session/interaction_types.hpp"
#include "fridge/session/object_interaction_tracker.hpp"

#include <optional>
#include <vector>

namespace fridge {

struct FusionInput {
    std::optional<CandidateInfo> candidate;
    std::vector<ItemCountDelta> item_delta;
    std::optional<HandHeldEvidence> hand_held;
    std::optional<ObjectTrajectoryEvidence> object_trajectory;
    bool closed_scan_confirm = false;
    float closed_scan_class_missing = 0.f;
};

struct FusionScores {
    float put = 0.f;
    float take = 0.f;
    float conflict = 0.f;
};

FusionScores computeFusionScores(const FusionInput& in);
ConfirmedInfo fuseInteraction(const FusionInput& in);

}  // namespace fridge
