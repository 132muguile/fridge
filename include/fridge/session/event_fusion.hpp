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
    /** Frames aggregated into before/after snapshots (1 = single frame). */
    int snapshot_aggregate_frames = 1;
    float confirm_threshold = 0.75f;
    float review_threshold = 0.45f;
};

/** Weighted evidence breakdown (gesture/item/track/session → final). */
struct EvidenceScores {
    float gesture = 0.f;
    float item = 0.f;
    float track = 0.f;
    float session = 0.f;
    float final_score = 0.f;
    float put = 0.f;
    float take = 0.f;
    float conflict = 0.f;
};

/** Legacy action-axis scores (put/take/conflict). */
using FusionScores = EvidenceScores;

EvidenceScores computeEvidenceScores(const FusionInput& in);
inline EvidenceScores computeFusionScores(const FusionInput& in) {
    return computeEvidenceScores(in);
}
ConfirmedInfo fuseInteraction(const FusionInput& in);

}  // namespace fridge
