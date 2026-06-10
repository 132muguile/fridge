#include "fridge/session/event_fusion.hpp"

#include "fridge/core/config.hpp"
#include "fridge/session/baseline_trust.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>

namespace fridge {
namespace {

bool hasAdded(const std::vector<ItemCountDelta>& deltas) {
    return std::any_of(deltas.begin(), deltas.end(),
                       [](const ItemCountDelta& d) { return d.delta > 0; });
}

bool hasRemoved(const std::vector<ItemCountDelta>& deltas) {
    return std::any_of(deltas.begin(), deltas.end(),
                       [](const ItemCountDelta& d) { return d.delta < 0; });
}

bool isFlat(const std::vector<ItemCountDelta>& deltas) {
    return !hasAdded(deltas) && !hasRemoved(deltas);
}

int deltaClassCount(const std::vector<ItemCountDelta>& deltas) {
    int n = 0;
    for (const auto& d : deltas) {
        if (d.delta != 0) {
            ++n;
        }
    }
    return n;
}

const ItemCountDelta* primaryDelta(const std::vector<ItemCountDelta>& deltas, bool added) {
    const ItemCountDelta* best = nullptr;
    for (const auto& d : deltas) {
        if (added && d.delta <= 0) {
            continue;
        }
        if (!added && d.delta >= 0) {
            continue;
        }
        if (!best || std::abs(d.delta) > std::abs(best->delta)) {
            best = &d;
        }
    }
    return best;
}

ConfirmedInfo makeOutcome(FridgeEventType type, const std::string& cls, int qty, float conf) {
    ConfirmedInfo out;
    out.type = type;
    out.class_name = cls;
    out.quantity = std::max(0, std::abs(qty));
    out.confidence = std::clamp(conf, 0.f, 1.f);
    return out;
}

bool isPutCandidate(const std::optional<CandidateInfo>& c) {
    return c && (c->type == FridgeEventType::PutInCandidate || c->gesture == GestureType::PutIn);
}

bool isTakeCandidate(const std::optional<CandidateInfo>& c) {
    return c && (c->type == FridgeEventType::TakeOutCandidate ||
                 c->gesture == GestureType::TakeOut);
}

bool isOrganizeCandidate(const std::optional<CandidateInfo>& c) {
    return c &&
           (c->type == FridgeEventType::OrganizeCandidate || c->gesture == GestureType::Organize);
}

bool hasGestureCandidate(const std::optional<CandidateInfo>& c) {
    return isPutCandidate(c) || isTakeCandidate(c) || isOrganizeCandidate(c);
}

float candidateConfidence(const std::optional<CandidateInfo>& c, float fallback) {
    if (!c) {
        return fallback;
    }
    return std::max(fallback, c->confidence);
}

float maxItemScore(const std::vector<ItemDetection>& items) {
    float mx = 0.f;
    for (const auto& it : items) {
        mx = std::max(mx, it.score);
    }
    return mx;
}

int totalItemCount(const std::vector<ItemDetection>& items) {
    int total = 0;
    for (const auto& [cls, cnt] : countItemsByClass(items)) {
        (void)cls;
        total += cnt;
    }
    return total;
}

bool detectClassInstability(const std::vector<ItemDetection>& before,
                            const std::vector<ItemDetection>& after, float iou_thresh) {
    for (const auto& a : after) {
        float best_iou = 0.f;
        const ItemDetection* match = nullptr;
        for (const auto& b : before) {
            const float iou = rectIou(a.box, b.box);
            if (iou > best_iou) {
                best_iou = iou;
                match = &b;
            }
        }
        if (match && best_iou >= iou_thresh &&
            sanitizeItemClass(match->class_name) != sanitizeItemClass(a.class_name)) {
            return true;
        }
    }
    return false;
}

bool gestureMatchesDelta(const std::optional<CandidateInfo>& c,
                         const std::vector<ItemCountDelta>& deltas) {
    const bool added = hasAdded(deltas);
    const bool removed = hasRemoved(deltas);
    if (isTakeCandidate(c)) {
        return removed && !added;
    }
    if (isPutCandidate(c)) {
        return added && !removed;
    }
    if (isOrganizeCandidate(c)) {
        return isFlat(deltas);
    }
    return false;
}

bool gestureConflictsDelta(const std::optional<CandidateInfo>& c,
                           const std::vector<ItemCountDelta>& deltas) {
    const bool added = hasAdded(deltas);
    const bool removed = hasRemoved(deltas);
    if (isTakeCandidate(c) && added) {
        return true;
    }
    if (isPutCandidate(c) && removed && !added) {
        return true;
    }
    return added && removed;
}

float itemDeltaStructuralConfidence(const FusionContext& ctx, bool added) {
    const float item_max = added ? maxItemScore(ctx.after_items) : maxItemScore(ctx.before_items);
    float conf = std::clamp(0.55f + item_max * 0.35f, 0.f, 0.92f);
    if (gestureMatchesDelta(ctx.candidate, ctx.item_delta)) {
        conf = std::max(conf, candidateConfidence(ctx.candidate, conf) * 0.90f);
    }
    return conf;
}

bool itemOnlyDeltaClear(const std::vector<ItemCountDelta>& deltas) {
    const bool added = hasAdded(deltas);
    const bool removed = hasRemoved(deltas);
    return (added && !removed) || (removed && !added);
}

bool isNeutralFusionOutcome(FridgeEventType type) {
    switch (type) {
        case FridgeEventType::HandInterference:
        case FridgeEventType::OrganizeConfirmed:
        case FridgeEventType::BaselineInitialized:
        case FridgeEventType::NoChange:
        case FridgeEventType::ScanEmpty:
        case FridgeEventType::ScanUncertain:
            return true;
        default:
            return false;
    }
}

bool hasHardBlockForItemOnlyAutoConfirm(const FusionContext& ctx) {
    if (hasGestureCandidate(ctx.candidate)) {
        return true;
    }
    if (!itemOnlyDeltaClear(ctx.item_delta)) {
        return true;
    }
    if (deltaClassCount(ctx.item_delta) > 1) {
        return true;
    }
    if (!baselineCanAutoInventory(ctx.before_baseline, ctx.after_baseline)) {
        return true;
    }
    if (!baselineCanDiff(ctx.before_baseline, ctx.after_baseline)) {
        return true;
    }
    if (!ctx.before_baseline.inventory_safe && !ctx.before_baseline.manual_verified) {
        return true;
    }
    if (!ctx.after_baseline.inventory_safe && !ctx.after_baseline.manual_verified) {
        return true;
    }
    if (detectClassInstability(ctx.before_items, ctx.after_items, ctx.iou_match_thresh)) {
        return true;
    }
    if (gestureConflictsDelta(ctx.candidate, ctx.item_delta)) {
        return true;
    }

    const int before_strong = totalItemCount(ctx.before_items);
    const int after_strong = totalItemCount(ctx.after_items);
    const bool added = hasAdded(ctx.item_delta);

    if (before_strong == 0 && after_strong > 0) {
        return true;
    }
    if (added && before_strong == 0) {
        return true;
    }
    if (before_strong == 0 && after_strong == 0) {
        return true;
    }

    const float before_max = maxItemScore(ctx.before_items);
    const float after_max = maxItemScore(ctx.after_items);
    if (before_strong > 0 && before_max < ctx.item_strong_min_score) {
        return true;
    }
    if (after_strong > 0 && after_max < ctx.item_strong_min_score) {
        return true;
    }
    if (added && after_strong > 0 && after_max < ctx.item_strong_min_score) {
        return true;
    }
    if (!added && hasRemoved(ctx.item_delta) && before_strong > 0 &&
        before_max < ctx.item_strong_min_score) {
        return true;
    }
    return false;
}

void stripItemOnlySoftReviewReasons(std::vector<std::string>& reasons) {
    reasons.erase(std::remove_if(reasons.begin(), reasons.end(),
                                 [](const std::string& r) {
                                     return r == "item_delta_without_candidate" ||
                                            r == "empty_before_or_after";
                                 }),
                    reasons.end());
}

ConfirmedInfo inferStructuralOutcome(const FusionContext& ctx) {
    const bool added = hasAdded(ctx.item_delta);
    const bool removed = hasRemoved(ctx.item_delta);
    const bool flat = isFlat(ctx.item_delta);
    const int before_strong = totalItemCount(ctx.before_items);
    const int after_strong = totalItemCount(ctx.after_items);
    const bool before_empty = before_strong == 0;
    const bool after_empty = after_strong == 0;
    const bool can_diff = baselineCanDiff(ctx.before_baseline, ctx.after_baseline);
    const bool can_auto = baselineCanAutoInventory(ctx.before_baseline, ctx.after_baseline);
    const bool before_inventory_ok =
        ctx.before_baseline.inventory_safe || ctx.before_baseline.manual_verified;

    if (before_empty && !after_empty && !before_inventory_ok) {
        const auto* d = primaryDelta(ctx.item_delta, true);
        if (can_diff) {
            return makeOutcome(FridgeEventType::BaselineInitialized,
                               d ? d->class_name : "unknown", d ? std::abs(d->delta) : 1, 0.50f);
        }
        return makeOutcome(FridgeEventType::NeedsReview, d ? d->class_name : "unknown",
                           d ? std::abs(d->delta) : 1, 0.45f);
    }

    if (flat && before_empty && after_empty) {
        return can_diff ? makeOutcome(FridgeEventType::ScanEmpty, "", 0, 0.50f)
                        : makeOutcome(FridgeEventType::ScanUncertain, "", 0, 0.45f);
    }

    if (!can_diff) {
        if (added && !removed && before_empty && !after_empty) {
            const auto* d = primaryDelta(ctx.item_delta, true);
            return makeOutcome(FridgeEventType::BaselineInitialized,
                               d ? d->class_name : "unknown", d ? std::abs(d->delta) : 1, 0.50f);
        }
        if (flat) {
            return makeOutcome(FridgeEventType::ScanUncertain, "", 0, 0.45f);
        }
        const bool net_added = added && !removed;
        const auto* d = primaryDelta(ctx.item_delta, net_added);
        return makeOutcome(FridgeEventType::ScanUncertain, d ? d->class_name : "unknown",
                           d ? std::abs(d->delta) : 1, 0.45f);
    }

    if (added && !removed && before_empty) {
        const auto* d = primaryDelta(ctx.item_delta, true);
        return makeOutcome(FridgeEventType::BaselineInitialized, d ? d->class_name : "unknown",
                           d ? std::abs(d->delta) : 1, 0.50f);
    }

    if (!can_auto) {
        if (flat) {
            return makeOutcome(FridgeEventType::ScanUncertain, "", 0, 0.48f);
        }
        const bool net_added = added && !removed;
        const auto* d = primaryDelta(ctx.item_delta, net_added);
        return makeOutcome(FridgeEventType::ScanUncertain, d ? d->class_name : "unknown",
                           d ? std::abs(d->delta) : 1, 0.45f);
    }

    if (removed && !added) {
        if (isPutCandidate(ctx.candidate)) {
            return makeOutcome(FridgeEventType::NeedsReview, "", 0, 0.50f);
        }
        const auto* d = primaryDelta(ctx.item_delta, false);
        const float conf = itemDeltaStructuralConfidence(ctx, false);
        return makeOutcome(FridgeEventType::TakeOutConfirmed, d ? d->class_name : "unknown",
                           d ? std::abs(d->delta) : 1, conf);
    }

    if (added && !removed) {
        if (isTakeCandidate(ctx.candidate)) {
            return makeOutcome(FridgeEventType::NeedsReview, "", 0, 0.50f);
        }
        if (before_empty) {
            const auto* d = primaryDelta(ctx.item_delta, true);
            return makeOutcome(FridgeEventType::BaselineInitialized, d ? d->class_name : "unknown",
                               d ? std::abs(d->delta) : 1, 0.50f);
        }
        const auto* d = primaryDelta(ctx.item_delta, true);
        const std::string cls = d ? d->class_name : "unknown";
        const int qty = d ? std::abs(d->delta) : 1;
        const float conf = itemDeltaStructuralConfidence(ctx, true);
        return makeOutcome(FridgeEventType::PutInConfirmed, cls, qty, conf);
    }

    if (added && removed) {
        const auto* d = primaryDelta(ctx.item_delta, removed);
        return makeOutcome(FridgeEventType::NeedsReview, d ? d->class_name : "unknown",
                           d ? std::abs(d->delta) : 1, 0.45f);
    }

    if (flat) {
        if (isTakeCandidate(ctx.candidate) || isPutCandidate(ctx.candidate)) {
            return makeOutcome(FridgeEventType::NeedsReview, "", 0,
                               candidateConfidence(ctx.candidate, 0.50f));
        }
        return makeOutcome(FridgeEventType::NoChange, "", 0, 0.50f);
    }

    return makeOutcome(FridgeEventType::NeedsReview, "unknown", 1, 0.40f);
}

float computeFinalConfidence(const FusionContext& ctx, const EvidenceScores& scores,
                             bool gesture_aligned) {
    float final_conf = scores.final_score;
    if (gesture_aligned && hasGestureCandidate(ctx.candidate)) {
        final_conf = std::max(final_conf, 0.35f * scores.gesture + 0.55f * scores.item + 0.10f);
        final_conf = std::max(final_conf, ctx.candidate->confidence * 0.85f);
    }

    if (!ctx.during_items.empty() && hasRemoved(ctx.item_delta)) {
        const ItemCountDelta* d = primaryDelta(ctx.item_delta, false);
        if (d) {
            const std::string cls = sanitizeItemClass(d->class_name);
            for (const auto& during : ctx.during_items) {
                if (sanitizeItemClass(during.class_name) == cls &&
                    during.score >= ctx.item_quality_min_score) {
                    final_conf = std::min(1.f, final_conf + 0.08f);
                    break;
                }
            }
        }
    }
    if (!ctx.during_items.empty() && hasAdded(ctx.item_delta)) {
        const ItemCountDelta* d = primaryDelta(ctx.item_delta, true);
        if (d) {
            const std::string cls = sanitizeItemClass(d->class_name);
            for (const auto& during : ctx.during_items) {
                if (sanitizeItemClass(during.class_name) == cls &&
                    during.score >= ctx.item_quality_min_score) {
                    final_conf = std::min(1.f, final_conf + 0.06f);
                    break;
                }
            }
        }
    }

    return std::clamp(final_conf, 0.f, 1.f);
}

std::vector<std::string> collectReviewReasons(const FusionContext& ctx,
                                              const ConfirmedInfo& structural, float final_conf) {
    std::vector<std::string> reasons;
    const bool added = hasAdded(ctx.item_delta);
    const bool removed = hasRemoved(ctx.item_delta);
    const bool flat = isFlat(ctx.item_delta);

    if (!ctx.before_baseline.stable) {
        reasons.push_back("before_baseline_unstable");
    }
    if (!ctx.after_baseline.stable) {
        reasons.push_back("after_baseline_unstable");
    }
    if (baselineCanDiff(ctx.before_baseline, ctx.after_baseline) &&
        !baselineCanAutoInventory(ctx.before_baseline, ctx.after_baseline) &&
        (added || removed)) {
        reasons.push_back("baseline_not_inventory_safe");
    }
    if (final_conf < ctx.force_review_threshold) {
        reasons.push_back("low_final_confidence");
    }
    if (gestureConflictsDelta(ctx.candidate, ctx.item_delta)) {
        reasons.push_back("gesture_item_conflict");
    }
    if (deltaClassCount(ctx.item_delta) > 1) {
        reasons.push_back("multi_item_delta");
    }
    if (!ctx.before_weak_items.empty() || !ctx.after_weak_items.empty()) {
        if (isFlat(ctx.item_delta)) {
            reasons.push_back("weak_items_only_evidence");
        }
    }
    if (detectClassInstability(ctx.before_items, ctx.after_items, ctx.iou_match_thresh)) {
        reasons.push_back("class_instability");
    }
    if (ctx.before_items.empty() && ctx.after_items.empty()) {
        reasons.push_back("empty_before_and_after");
    }
    const float before_max = maxItemScore(ctx.before_items);
    const float after_max = maxItemScore(ctx.after_items);
    if ((!ctx.before_items.empty() && before_max < ctx.item_strong_min_score) ||
        (!ctx.after_items.empty() && after_max < ctx.item_strong_min_score)) {
        reasons.push_back("low_item_detection_quality");
    }
    if (!ctx.session_complete) {
        reasons.push_back("session_incomplete");
    }
    if (hasGestureCandidate(ctx.candidate) && flat &&
        (isTakeCandidate(ctx.candidate) || isPutCandidate(ctx.candidate))) {
        reasons.push_back("candidate_without_item_delta");
    }
    if (structural.type == FridgeEventType::NeedsReview && reasons.empty()) {
        reasons.push_back("needs_review");
    }
    return reasons;
}

FusionDecisionTier tierForOutcome(FridgeEventType type) {
    if (isNeutralFusionOutcome(type)) {
        return FusionDecisionTier::Ignore;
    }
    if (type == FridgeEventType::NeedsReview) {
        return FusionDecisionTier::NeedsReview;
    }
    if (type == FridgeEventType::PutInConfirmed || type == FridgeEventType::TakeOutConfirmed) {
        return FusionDecisionTier::AutoConfirm;
    }
    return FusionDecisionTier::Ignore;
}

}  // namespace

const char* fusionDecisionTierName(FusionDecisionTier tier) {
    switch (tier) {
        case FusionDecisionTier::AutoConfirm:
            return "auto_confirm";
        case FusionDecisionTier::NeedsReview:
            return "needs_review";
        case FusionDecisionTier::Ignore:
        default:
            return "ignore";
    }
}

EvidenceScores computeEvidenceScores(const FusionInput& in) {
    EvidenceScores out;
    out.gesture = candidateConfidence(in.candidate, 0.f);
    if (hasAdded(in.item_delta)) {
        out.item = 0.85f;
    } else if (hasRemoved(in.item_delta)) {
        out.item = 0.85f;
    } else if (isFlat(in.item_delta)) {
        out.item = 0.80f;
    }
    out.final_score = 0.35f * out.gesture + 0.65f * out.item;
    if (isPutCandidate(in.candidate)) {
        out.put = out.final_score;
    }
    if (isTakeCandidate(in.candidate)) {
        out.take = out.final_score;
    }
    if (gestureConflictsDelta(in.candidate, in.item_delta)) {
        out.conflict = 0.90f;
    }
    return out;
}

FusionDecision decideFusion(const FusionContext& ctx) {
    FusionDecision decision;
    ConfirmedInfo structural = inferStructuralOutcome(ctx);

    FusionInput fin;
    fin.candidate = ctx.candidate;
    fin.item_delta = ctx.item_delta;
    fin.snapshot_aggregate_frames = ctx.snapshot_aggregate_frames;
    decision.scores = computeEvidenceScores(fin);

    const bool gesture_aligned = gestureMatchesDelta(ctx.candidate, ctx.item_delta);
    const float final_conf = computeFinalConfidence(ctx, decision.scores, gesture_aligned);
    decision.scores.final_score = final_conf;
    structural.confidence = final_conf;

    std::vector<std::string> reasons = collectReviewReasons(ctx, structural, final_conf);

    FusionDecisionTier tier = tierForOutcome(structural.type);
    bool item_only_auto = false;

    if (tier == FusionDecisionTier::NeedsReview &&
        structural.type == FridgeEventType::NeedsReview &&
        !hasGestureCandidate(ctx.candidate) && itemOnlyDeltaClear(ctx.item_delta) &&
        ctx.item_only_auto_confirm_threshold > 0.f &&
        final_conf >= ctx.item_only_auto_confirm_threshold &&
        !hasHardBlockForItemOnlyAutoConfirm(ctx)) {
        const bool added = hasAdded(ctx.item_delta);
        const auto* d = primaryDelta(ctx.item_delta, added);
        structural = makeOutcome(added ? FridgeEventType::PutInConfirmed
                                       : FridgeEventType::TakeOutConfirmed,
                                 d ? d->class_name : "unknown", d ? std::abs(d->delta) : 1,
                                 final_conf);
        tier = FusionDecisionTier::AutoConfirm;
        item_only_auto = true;
        stripItemOnlySoftReviewReasons(reasons);
    }

    if (tier == FusionDecisionTier::AutoConfirm) {
        const float confirm_thresh =
            item_only_auto ? ctx.item_only_auto_confirm_threshold : ctx.auto_confirm_threshold;
        if (!baselineCanAutoInventory(ctx.before_baseline, ctx.after_baseline)) {
            tier = FusionDecisionTier::NeedsReview;
            reasons.push_back("baseline_not_inventory_safe");
        } else if (!baselineCanDiff(ctx.before_baseline, ctx.after_baseline)) {
            tier = FusionDecisionTier::NeedsReview;
            reasons.push_back("baseline_unstable");
        } else if (deltaClassCount(ctx.item_delta) > 1) {
            tier = FusionDecisionTier::NeedsReview;
            reasons.push_back("multi_item_delta");
        } else if (!reasons.empty()) {
            tier = FusionDecisionTier::NeedsReview;
        } else if (final_conf < confirm_thresh) {
            tier = FusionDecisionTier::NeedsReview;
            reasons.push_back(item_only_auto ? "below_item_only_auto_confirm_threshold"
                                             : "below_auto_confirm_threshold");
        }
    }

    if (tier == FusionDecisionTier::NeedsReview &&
        structural.type != FridgeEventType::NeedsReview &&
        !isNeutralFusionOutcome(structural.type)) {
        structural.type = FridgeEventType::NeedsReview;
        if (reasons.empty()) {
            reasons.push_back("needs_review");
        }
    }

    if (tier == FusionDecisionTier::Ignore &&
        structural.type == FridgeEventType::NeedsReview) {
        tier = FusionDecisionTier::NeedsReview;
    }

    decision.tier = tier;
    decision.confirmed = structural;
    decision.review_reasons = std::move(reasons);
    return decision;
}

ConfirmedInfo fuseInteraction(const FusionInput& in) {
    FusionContext ctx;
    ctx.candidate = in.candidate;
    ctx.item_delta = in.item_delta;
    ctx.snapshot_aggregate_frames = in.snapshot_aggregate_frames;
    return decideFusion(ctx).confirmed;
}

void applyFusionDecisionToRecord(InteractionRecord& record, const FusionDecision& decision) {
    record.confirmed = decision.confirmed;
    record.fusion_put_score = decision.scores.put;
    record.fusion_take_score = decision.scores.take;
    record.fusion_gesture_score = decision.scores.gesture;
    record.fusion_item_score = decision.scores.item;
    record.fusion_track_score = decision.scores.track;
    record.fusion_session_score = decision.scores.session;
    record.fusion_final_score = decision.scores.final_score;
    record.fusion_decision_tier = fusionDecisionTierName(decision.tier);
    record.fusion_review_reason =
        decision.review_reasons.empty() ? "" : decision.review_reasons.front();

    const FridgeEventType t = record.confirmed ? record.confirmed->type : FridgeEventType::None;
    if (t == FridgeEventType::BaselineInitialized || t == FridgeEventType::NeedsReview ||
        t == FridgeEventType::ScanUncertain || isNeutralFusionOutcome(t) ||
        record.fusion_decision_tier != "auto_confirm") {
        record.inventory_delta.clear();
    }
}

void populateTieredItemDiff(InteractionRecord& record, const AppConfig& cfg) {
    const TieredItemDiff tiered =
        tieredItemDiff(record.before_items, record.after_items, cfg.item_diff_iou_thresh,
                       cfg.item_diff_use_iou, cfg.item_strong_min_score, cfg.item_weak_min_score);
    record.before_weak_items = std::move(tiered.weak_before);
    record.after_weak_items = std::move(tiered.weak_after);
    record.item_delta = std::move(tiered.strong_delta);
}

FusionContext fusionContextFromRecord(const InteractionRecord& record, const AppConfig& cfg,
                                      bool session_had_hand, bool session_complete) {
    FusionContext ctx;
    ctx.candidate = record.candidate;
    ctx.before_items =
        filterItemsMinScore(record.before_items, cfg.item_strong_min_score);
    ctx.after_items = filterItemsMinScore(record.after_items, cfg.item_strong_min_score);
    ctx.before_weak_items = record.before_weak_items;
    ctx.after_weak_items = record.after_weak_items;
    ctx.during_items = record.during_items;
    ctx.item_delta = record.item_delta;
    if (ctx.item_delta.empty() && !ctx.before_items.empty() && !ctx.after_items.empty()) {
        ctx.item_delta = diffItems(ctx.before_items, ctx.after_items, cfg.item_diff_iou_thresh,
                                   cfg.item_diff_use_iou);
    }
    ctx.before_baseline = record.before_baseline;
    ctx.after_baseline = record.after_baseline;
    ctx.session_had_hand = session_had_hand;
    ctx.session_complete = session_complete;
    ctx.snapshot_aggregate_frames = std::max(1, cfg.item_snapshot_aggregate_frames);
    ctx.iou_match_thresh = cfg.item_diff_iou_thresh;
    ctx.auto_confirm_threshold = cfg.fusion_auto_confirm_threshold;
    ctx.force_review_threshold = cfg.fusion_force_review_threshold;
    ctx.item_quality_min_score = cfg.fusion_item_quality_min_score;
    ctx.item_strong_min_score = cfg.item_strong_min_score;
    ctx.item_weak_min_score = cfg.item_weak_min_score;
    ctx.item_only_auto_confirm_threshold = cfg.fusion_item_only_auto_confirm_threshold;
    return ctx;
}

}  // namespace fridge
