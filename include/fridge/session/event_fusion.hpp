#pragma once

#include "fridge/core/types.hpp"
#include "fridge/inventory/item_diff.hpp"
#include "fridge/session/baseline_trust.hpp"
#include "fridge/session/hand_held_types.hpp"
#include "fridge/session/interaction_types.hpp"
#include "fridge/session/object_interaction_tracker.hpp"

#include <optional>
#include <string>
#include <vector>

namespace fridge {

enum class FusionDecisionTier { AutoConfirm, NeedsReview, Ignore };

const char* fusionDecisionTierName(FusionDecisionTier tier);

struct FusionInput {
    std::optional<CandidateInfo> candidate;
    std::vector<ItemCountDelta> item_delta;
    std::optional<HandHeldEvidence> hand_held;
    std::optional<ObjectTrajectoryEvidence> object_trajectory;
    bool closed_scan_confirm = false;
    float closed_scan_class_missing = 0.f;
    int snapshot_aggregate_frames = 1;
    float confirm_threshold = 0.75f;
    float review_threshold = 0.45f;
};

struct FusionContext {
    std::optional<CandidateInfo> candidate;
    std::vector<ItemDetection> before_items;
    std::vector<ItemDetection> after_items;
    std::vector<ItemDetection> during_items;
    std::vector<ItemCountDelta> item_delta;
    BaselineMeta before_baseline;
    BaselineMeta after_baseline;
    bool session_had_hand = false;
    bool session_complete = true;
    int snapshot_aggregate_frames = 1;
    float iou_match_thresh = 0.30f;
    float auto_confirm_threshold = 0.40f;
    float force_review_threshold = 0.20f;
    float item_quality_min_score = 0.10f;
    float item_strong_min_score = 0.40f;
    float item_weak_min_score = 0.20f;
    float item_only_auto_confirm_threshold = 0.40f;
    std::vector<ItemDetection> before_weak_items;
    std::vector<ItemDetection> after_weak_items;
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

using FusionScores = EvidenceScores;

struct FusionDecision {
    FusionDecisionTier tier = FusionDecisionTier::Ignore;
    ConfirmedInfo confirmed;
    EvidenceScores scores;
    std::vector<std::string> review_reasons;
};

EvidenceScores computeEvidenceScores(const FusionInput& in);
inline EvidenceScores computeFusionScores(const FusionInput& in) {
    return computeEvidenceScores(in);
}

/** Rule fusion + three-tier decision (auto_confirm / needs_review / ignore). */
FusionDecision decideFusion(const FusionContext& ctx);

/** Legacy: confirmed event only (defaults tier via decideFusion). */
ConfirmedInfo fuseInteraction(const FusionInput& in);

void applyFusionDecisionToRecord(InteractionRecord& record, const FusionDecision& decision);

/** Strong-tier diff for inventory; weak tier stored as review evidence. */
void populateTieredItemDiff(InteractionRecord& record, const AppConfig& cfg);

FusionContext fusionContextFromRecord(const InteractionRecord& record, const AppConfig& cfg,
                                      bool session_had_hand, bool session_complete);

}  // namespace fridge
