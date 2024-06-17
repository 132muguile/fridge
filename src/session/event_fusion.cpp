#include "fridge/session/event_fusion.hpp"

#include "fridge/inventory/item_diff.hpp"
#include "fridge/session/hand_held_types.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>

namespace fridge {
namespace {

constexpr float kConfirmThreshold = 0.85f;
constexpr float kPendingThreshold = 0.55f;
constexpr float kConflictPenaltyHigh = 0.30f;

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

const ItemCountDelta* primaryDelta(const std::vector<ItemCountDelta>& deltas, bool added) {
    const ItemCountDelta* best = nullptr;
    for (const auto& d : deltas) {
        if (added && d.delta <= 0) continue;
        if (!added && d.delta >= 0) continue;
        if (!best || std::abs(d.delta) > std::abs(best->delta)) best = &d;
    }
    return best;
}

ConfirmedInfo makeConfirmed(FridgeEventType type, const std::string& cls, int qty, float conf) {
    ConfirmedInfo out;
    out.type = type;
    out.class_name = cls;
    out.quantity = std::max(1, std::abs(qty));
    out.confidence = std::clamp(conf, 0.f, 1.f);
    return out;
}

bool classMatches(const std::string& a, const std::string& b) {
    return a.empty() || b.empty() || a == b;
}

bool trajectorySupports(const ObjectTrajectoryEvidence& traj, ObjectTrajectoryAction expected) {
    return traj.valid && traj.action == expected;
}

// ---------------------------------------------------------------------------
// Weighted evidence → put_score / take_score
// ---------------------------------------------------------------------------

struct ActionScores {
    float put = 0.f;
    float take = 0.f;
    float conflict = 0.f;
};

ActionScores scoreHandHeld(const HandHeldEvidence& hh) {
    ActionScores s;
    if (hh.holding_on_enter)   s.put  += 0.30f + 0.10f * hh.confidence_enter;
    if (!hh.holding_on_leave)  s.put  += 0.22f + 0.08f * (1.f - hh.confidence_leave);
    if (hh.holding_on_leave)   s.take += 0.30f + 0.10f * hh.confidence_leave;
    if (!hh.holding_on_enter)  s.take += 0.22f + 0.08f * (1.f - hh.confidence_enter);
    return s;
}

float scoreTrajectory(const ObjectTrajectoryEvidence& traj, ObjectTrajectoryAction target) {
    if (!trajectorySupports(traj, target)) return 0.f;
    float w = 0.18f + 0.10f * traj.confidence;
    if (traj.boundary_cross_count > 0) w += 0.08f;
    w += 0.06f * traj.same_motion_score;
    return w;
}

float scoreItemDelta(bool delta_matches, float weight) {
    return delta_matches ? weight : 0.f;
}

float scoreCandidate(bool agrees, float weight) {
    return agrees ? weight : 0.f;
}

float scoreClosedScan(bool confirm, float weight) {
    return confirm ? weight : 0.f;
}

ActionScores computeFusionScoresImpl(const FusionInput& in) {
    ActionScores s;

    if (in.hand_held && in.hand_held->enter_valid && in.hand_held->leave_valid) {
        s = scoreHandHeld(*in.hand_held);
    }

    if (in.object_trajectory) {
        s.put  += scoreTrajectory(*in.object_trajectory, ObjectTrajectoryAction::PutIn);
        s.take += scoreTrajectory(*in.object_trajectory, ObjectTrajectoryAction::TakeOut);

        if (trajectorySupports(*in.object_trajectory, ObjectTrajectoryAction::PutIn) &&
            trajectorySupports(*in.object_trajectory, ObjectTrajectoryAction::TakeOut)) {
            s.conflict += kConflictPenaltyHigh;
        }
    }

    if (hasAdded(in.item_delta)) s.put += 0.20f;
    if (hasRemoved(in.item_delta)) s.take += 0.20f;
    if (hasAdded(in.item_delta) && hasRemoved(in.item_delta)) s.conflict += 0.20f;

    if (in.candidate) {
        const auto& c = *in.candidate;
        if (c.type == FridgeEventType::PutInCandidate || c.gesture == GestureType::PutIn)
            s.put += 0.06f;
        if (c.type == FridgeEventType::TakeOutCandidate || c.gesture == GestureType::TakeOut)
            s.take += 0.06f;
    }

    if (in.closed_scan_confirm) {
        if (in.hand_held && in.hand_held->holding_on_enter) s.put += 0.15f;
        if (in.hand_held && in.hand_held->holding_on_leave) s.take += 0.10f;
    }
    if (in.closed_scan_class_missing > 0.f) {
        s.take += 0.10f * std::min(1.f, in.closed_scan_class_missing);
    }

    s.put  = std::max(0.f, s.put  - s.conflict * 0.5f);
    s.take = std::max(0.f, s.take - s.conflict * 0.5f);

    return s;
}

}  // namespace

FusionScores computeFusionScores(const FusionInput& in) {
    ActionScores s = computeFusionScoresImpl(in);
    return {s.put, s.take, s.conflict};
}

namespace {

FridgeEventType decideEvent(float score, FridgeEventType confirm_type,
                             FridgeEventType pending_type) {
    if (score >= kConfirmThreshold) return confirm_type;
    if (score >= kPendingThreshold) return pending_type;
    return FridgeEventType::NeedsReview;
}

ConfirmedInfo buildResult(FridgeEventType type, const std::string& cls, int qty, float score) {
    if (type == FridgeEventType::NeedsReview)
        return makeConfirmed(type, cls, 1, std::max(0.40f, score));
    return makeConfirmed(type, cls, qty, std::clamp(score, 0.65f, 1.f));
}

std::string pickClass(const FusionInput& in, bool is_put) {
    if (in.hand_held) {
        auto& cls = is_put ? in.hand_held->class_on_enter : in.hand_held->class_on_leave;
        if (!cls.empty() && cls != "unknown") return cls;
    }
    if (in.object_trajectory && in.object_trajectory->valid &&
        !in.object_trajectory->class_name.empty()) {
        return in.object_trajectory->class_name;
    }
    const auto* d = primaryDelta(in.item_delta, is_put);
    if (d && !d->class_name.empty()) return d->class_name;
    const auto* alt = primaryDelta(in.item_delta, !is_put);
    if (alt && !alt->class_name.empty()) return alt->class_name;
    return "unknown";
}

ConfirmedInfo fuseWithHandHeld(const FusionInput& in) {
    const ActionScores s = computeFusionScoresImpl(in);

    if (s.conflict >= kConflictPenaltyHigh) {
        const std::string cls = in.hand_held ? in.hand_held->class_on_enter : "unknown";
        std::cout << "[fusion] NeedsReview conflict cls=" << cls
                  << " enter_holding=" << (in.hand_held && in.hand_held->holding_on_enter)
                  << " leave_holding=" << (in.hand_held && in.hand_held->holding_on_leave)
                  << " put=" << s.put << " take=" << s.take
                  << " traj_action="
                  << (in.object_trajectory
                          ? objectTrajectoryActionName(in.object_trajectory->action)
                          : "none")
                  << " delta_added=" << hasAdded(in.item_delta)
                  << " delta_removed=" << hasRemoved(in.item_delta) << "\n";
        return makeConfirmed(FridgeEventType::NeedsReview, cls, 1, 0.45f);
    }

    bool put_stronger = s.put > s.take;
    const float chosen_score = put_stronger ? s.put : s.take;

    if (chosen_score < kPendingThreshold) {
        return makeConfirmed(FridgeEventType::OrganizeConfirmed, "", 0, 0.50f);
    }

    const auto* delta = primaryDelta(in.item_delta, put_stronger);
    const FridgeEventType ev = decideEvent(
        chosen_score,
        put_stronger ? FridgeEventType::PutInConfirmed : FridgeEventType::TakeOutConfirmed,
        put_stronger ? FridgeEventType::PutInPending : FridgeEventType::TakeOutPending);

    const std::string cls = pickClass(in, put_stronger);
    const int qty = delta ? std::abs(delta->delta) : 1;

    const ConfirmedInfo result = buildResult(ev, cls, qty, chosen_score);
    if (result.type == FridgeEventType::NeedsReview) {
        std::cout << "[fusion] NeedsReview cls=" << cls
                  << " enter_holding=" << (in.hand_held && in.hand_held->holding_on_enter)
                  << " leave_holding=" << (in.hand_held && in.hand_held->holding_on_leave)
                  << " put=" << s.put << " take=" << s.take
                  << " traj_action="
                  << (in.object_trajectory
                          ? objectTrajectoryActionName(in.object_trajectory->action)
                          : "none")
                  << " delta_added=" << hasAdded(in.item_delta)
                  << " delta_removed=" << hasRemoved(in.item_delta) << "\n";
    }
    return result;
}

ConfirmedInfo fuseWithoutHand(const FusionInput& in) {
    if (in.object_trajectory && in.object_trajectory->valid &&
        (in.object_trajectory->action == ObjectTrajectoryAction::PutIn ||
         in.object_trajectory->action == ObjectTrajectoryAction::TakeOut)) {
        return makeConfirmed(FridgeEventType::NeedsReview,
                             in.object_trajectory->class_name, 1,
                             in.object_trajectory->confidence);
    }

    if (hasAdded(in.item_delta) || hasRemoved(in.item_delta)) {
        const auto* pick = primaryDelta(in.item_delta, hasAdded(in.item_delta));
        return makeConfirmed(FridgeEventType::NeedsReview,
                             pick ? pick->class_name : "unknown",
                             pick ? std::abs(pick->delta) : 0, 0.38f);
    }
    if (isFlat(in.item_delta)) {
        return makeConfirmed(FridgeEventType::OrganizeConfirmed, "", 0, 0.50f);
    }
    return makeConfirmed(FridgeEventType::HandInterference, "", 0, 0.40f);
}

}  // namespace

ConfirmedInfo fuseInteraction(const FusionInput& in) {
    if (in.hand_held && in.hand_held->enter_valid && in.hand_held->leave_valid) {
        return fuseWithHandHeld(in);
    }
    return fuseWithoutHand(in);
}

}  // namespace fridge
