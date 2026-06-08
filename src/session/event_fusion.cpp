#include "fridge/session/event_fusion.hpp"

#include "fridge/inventory/item_diff.hpp"
#include "fridge/session/hand_held_types.hpp"

#include <algorithm>
#include <cmath>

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

const ItemCountDelta* primaryAdded(const std::vector<ItemCountDelta>& deltas) {
    const ItemCountDelta* best = nullptr;
    for (const auto& d : deltas) {
        if (d.delta <= 0) {
            continue;
        }
        if (!best || d.delta > best->delta) {
            best = &d;
        }
    }
    return best;
}

const ItemCountDelta* primaryRemoved(const std::vector<ItemCountDelta>& deltas) {
    const ItemCountDelta* best = nullptr;
    for (const auto& d : deltas) {
        if (d.delta >= 0) {
            continue;
        }
        if (!best || d.delta < best->delta) {
            best = &d;
        }
    }
    return best;
}

bool allowsEmptyClass(FridgeEventType type) {
    return type == FridgeEventType::OrganizeConfirmed || type == FridgeEventType::HandInterference;
}

ConfirmedInfo makeConfirmed(FridgeEventType type, const std::string& cls, int qty, float conf) {
    ConfirmedInfo out;
    out.type = type;
    out.class_name = allowsEmptyClass(type) ? cls : sanitizeItemClass(cls);
    out.quantity = std::max(1, std::abs(qty));
    out.confidence = conf;
    return out;
}

bool classMatchesDelta(const std::string& preferred, const std::string& delta_cls) {
    return preferred.empty() || delta_cls.empty() || preferred == delta_cls;
}

bool classMatchesTrajectory(const std::string& cls, const ObjectTrajectoryEvidence& traj) {
    return cls.empty() || traj.class_name.empty() || cls == traj.class_name;
}

bool candidateAgrees(HandHeldInferredAction action, const CandidateInfo& c) {
    if (action == HandHeldInferredAction::PutIn) {
        return c.type == FridgeEventType::PutInCandidate || c.gesture == GestureType::PutIn;
    }
    if (action == HandHeldInferredAction::TakeOut) {
        return c.type == FridgeEventType::TakeOutCandidate || c.gesture == GestureType::TakeOut;
    }
    return c.type == FridgeEventType::OrganizeCandidate || c.gesture == GestureType::Organize;
}

bool trajectoryAgreesPutIn(const ObjectTrajectoryEvidence& traj) {
    return traj.valid && traj.action == ObjectTrajectoryAction::PutIn;
}

bool trajectoryAgreesTakeOut(const ObjectTrajectoryEvidence& traj) {
    return traj.valid && traj.action == ObjectTrajectoryAction::TakeOut;
}

ConfirmedInfo fuseWithoutHand(const FusionInput& in);

ConfirmedInfo applyTrajectoryBoost(ConfirmedInfo out, HandHeldInferredAction hand_action,
                                   const std::optional<ObjectTrajectoryEvidence>& traj) {
    if (!traj || !traj->valid) {
        return out;
    }
    const bool hand_put = hand_action == HandHeldInferredAction::PutIn;
    const bool hand_take = hand_action == HandHeldInferredAction::TakeOut;
    if (hand_put && trajectoryAgreesPutIn(*traj) &&
        classMatchesTrajectory(out.class_name, *traj)) {
        out.confidence = std::min(1.f, out.confidence + 0.08f);
    } else if (hand_take && trajectoryAgreesTakeOut(*traj) &&
               classMatchesTrajectory(out.class_name, *traj)) {
        out.confidence = std::min(1.f, out.confidence + 0.08f);
    } else if ((hand_put && trajectoryAgreesTakeOut(*traj)) ||
               (hand_take && trajectoryAgreesPutIn(*traj))) {
        return makeConfirmed(FridgeEventType::NeedsReview, out.class_name, out.quantity, 0.42f);
    }
    return out;
}

ConfirmedInfo fuseWithHandHeld(const HandHeldEvidence& hand, HandHeldInferredAction action,
                               const std::vector<ItemCountDelta>& item_delta,
                               const std::optional<CandidateInfo>& candidate,
                               const std::optional<ObjectTrajectoryEvidence>& traj) {
    const bool added = hasAdded(item_delta);
    const bool removed = hasRemoved(item_delta);
    const bool flat = isFlat(item_delta);
    const auto* add = primaryAdded(item_delta);
    const auto* rem = primaryRemoved(item_delta);

    auto bump = [&](ConfirmedInfo out) -> ConfirmedInfo {
        if (candidate && candidateAgrees(action, *candidate)) {
            out.confidence = std::min(1.f, out.confidence + 0.06f);
        }
        return applyTrajectoryBoost(std::move(out), action, traj);
    };

    if (action == HandHeldInferredAction::PutIn) {
        const std::string hand_cls = sanitizeItemClass(hand.class_on_enter);
        std::string cls =
            hand_cls != "unknown"
                ? hand_cls
                : (add ? add->class_name
                       : (traj && traj->valid ? traj->class_name
                                              : (rem ? rem->class_name : "unknown")));
        if (added && add && classMatchesDelta(hand_cls, add->class_name)) {
            return bump(makeConfirmed(FridgeEventType::PutInConfirmed, add->class_name, add->delta,
                                      std::max(0.85f, hand.confidence_enter)));
        }
        if (flat && traj && trajectoryAgreesPutIn(*traj) && classMatchesTrajectory(cls, *traj)) {
            return bump(makeConfirmed(FridgeEventType::PutInConfirmed, traj->class_name, 1,
                                      std::max(0.78f, traj->confidence)));
        }
        if (flat && cls == "unknown") {
            return bump(makeConfirmed(FridgeEventType::NeedsReview, cls, 1,
                                      std::max(0.5f, hand.confidence_enter)));
        }
        if (flat) {
            return bump(makeConfirmed(FridgeEventType::PutInPending, cls, 1,
                                      std::max(0.72f, hand.confidence_enter)));
        }
        return bump(makeConfirmed(FridgeEventType::PutInPending, cls, add ? add->delta : 1, 0.65f));
    }

    if (action == HandHeldInferredAction::TakeOut) {
        const std::string hand_cls = sanitizeItemClass(hand.class_on_leave);
        std::string cls =
            hand_cls != "unknown"
                ? hand_cls
                : (rem ? rem->class_name
                       : (traj && traj->valid ? traj->class_name
                                              : (add ? add->class_name : "unknown")));
        if (removed && rem && classMatchesDelta(hand_cls, rem->class_name)) {
            return bump(makeConfirmed(FridgeEventType::TakeOutConfirmed, rem->class_name, rem->delta,
                                      std::max(0.85f, hand.confidence_leave)));
        }
        if (flat && traj && trajectoryAgreesTakeOut(*traj) && classMatchesTrajectory(cls, *traj)) {
            return bump(makeConfirmed(FridgeEventType::TakeOutConfirmed, traj->class_name, 1,
                                      std::max(0.78f, traj->confidence)));
        }
        if (flat && cls == "unknown") {
            return bump(makeConfirmed(FridgeEventType::NeedsReview, cls, 1,
                                      std::max(0.5f, hand.confidence_leave)));
        }
        if (flat) {
            return bump(makeConfirmed(FridgeEventType::TakeOutPending, cls, 1,
                                      std::max(0.72f, hand.confidence_leave)));
        }
        return bump(makeConfirmed(FridgeEventType::TakeOutPending, cls,
                                  rem ? std::abs(rem->delta) : 1, 0.65f));
    }

    if (action == HandHeldInferredAction::None) {
        if (flat) {
            return bump(makeConfirmed(FridgeEventType::OrganizeConfirmed, "", 0, 0.62f));
        }
        if (added || removed) {
            const ItemCountDelta* pick = add ? add : rem;
            return makeConfirmed(FridgeEventType::NeedsReview, pick ? pick->class_name : "unknown",
                                 pick ? pick->delta : 0, 0.42f);
        }
    }

    return makeConfirmed(FridgeEventType::NeedsReview, "", 0, 0.4f);
}

ConfirmedInfo fuseWithTrajectoryOnly(const FusionInput& in) {
    const auto* traj = in.object_trajectory ? &*in.object_trajectory : nullptr;
    if (!traj || !traj->valid) {
        return fuseWithoutHand(in);
    }
    if (traj->action == ObjectTrajectoryAction::PutIn ||
        traj->action == ObjectTrajectoryAction::TakeOut) {
        return makeConfirmed(FridgeEventType::NeedsReview, traj->class_name, 1, traj->confidence);
    }
    return fuseWithoutHand(in);
}

ConfirmedInfo fuseWithoutHand(const FusionInput& in) {
    const bool added = hasAdded(in.item_delta);
    const bool removed = hasRemoved(in.item_delta);
    const bool flat = isFlat(in.item_delta);
    const auto* add = primaryAdded(in.item_delta);
    const auto* rem = primaryRemoved(in.item_delta);

    if (in.object_trajectory && in.object_trajectory->valid &&
        (in.object_trajectory->action == ObjectTrajectoryAction::PutIn ||
         in.object_trajectory->action == ObjectTrajectoryAction::TakeOut)) {
        return fuseWithTrajectoryOnly(in);
    }

    if (added || removed) {
        const ItemCountDelta* pick = add ? add : rem;
        return makeConfirmed(FridgeEventType::NeedsReview, pick ? pick->class_name : "unknown",
                             pick ? pick->delta : 0, 0.38f);
    }
    if (flat) {
        return makeConfirmed(FridgeEventType::OrganizeConfirmed, "", 0, 0.5f);
    }
    (void)in.candidate;
    return makeConfirmed(FridgeEventType::HandInterference, "", 0, 0.4f);
}

}  // namespace

ConfirmedInfo fuseInteraction(const FusionInput& in) {
    if (in.hand_held && in.hand_held->enter_valid && in.hand_held->leave_valid) {
        const HandHeldInferredAction action = inferHandHeldAction(*in.hand_held);
        if (action == HandHeldInferredAction::PutIn || action == HandHeldInferredAction::TakeOut ||
            action == HandHeldInferredAction::None) {
            return fuseWithHandHeld(*in.hand_held, action, in.item_delta, in.candidate,
                                  in.object_trajectory);
        }
    }
    return fuseWithoutHand(in);
}

}  // namespace fridge
