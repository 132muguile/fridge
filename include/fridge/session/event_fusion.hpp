#pragma once

#include "fridge/core/types.hpp"
#include "fridge/inventory/item_diff.hpp"
#include "fridge/session/hand_held_types.hpp"
#include "fridge/session/interaction_types.hpp"

#include <optional>
#include <vector>

namespace fridge {

struct FusionInput {
    std::optional<CandidateInfo> candidate;
    std::vector<ItemCountDelta> item_delta;
    std::optional<HandHeldEvidence> hand_held;
};

ConfirmedInfo fuseInteraction(const FusionInput& in);

}  // namespace fridge
