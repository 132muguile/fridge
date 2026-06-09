#include "fridge/session/event_fusion.hpp"

#include "fridge/inventory/item_diff.hpp"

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
    return c && (c->type == FridgeEventType::TakeOutCandidate || c->gesture == GestureType::TakeOut);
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

}  // namespace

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
    out.final_score = 0.20f * out.gesture + 0.45f * out.item;
    if (isPutCandidate(in.candidate)) {
        out.put = out.final_score;
    }
    if (isTakeCandidate(in.candidate)) {
        out.take = out.final_score;
    }
    return out;
}

ConfirmedInfo fuseInteraction(const FusionInput& in) {
    const bool added = hasAdded(in.item_delta);
    const bool removed = hasRemoved(in.item_delta);
    const bool flat = isFlat(in.item_delta);
    const bool has_candidate = hasGestureCandidate(in.candidate);
    const float conf = candidateConfidence(in.candidate, 0.72f);

    if (isTakeCandidate(in.candidate) && removed && !added) {
        const auto* d = primaryDelta(in.item_delta, false);
        return makeOutcome(FridgeEventType::TakeOutConfirmed, d ? d->class_name : "unknown",
                           d ? std::abs(d->delta) : 1, conf);
    }
    if (isPutCandidate(in.candidate) && added && !removed) {
        const auto* d = primaryDelta(in.item_delta, true);
        return makeOutcome(FridgeEventType::PutInConfirmed, d ? d->class_name : "unknown",
                           d ? std::abs(d->delta) : 1, conf);
    }
    if (isOrganizeCandidate(in.candidate) && flat) {
        return makeOutcome(FridgeEventType::OrganizeConfirmed, "", 0, conf);
    }
    if (has_candidate && flat) {
        return makeOutcome(FridgeEventType::HandInterference, "", 0, 0.40f);
    }
    if (!has_candidate && (added || removed)) {
        const auto* d = primaryDelta(in.item_delta, added);
        return makeOutcome(FridgeEventType::NeedsReview, d ? d->class_name : "unknown",
                           d ? std::abs(d->delta) : 1, 0.50f);
    }
    if (has_candidate && added && removed) {
        const auto* d = primaryDelta(in.item_delta, removed);
        return makeOutcome(FridgeEventType::NeedsReview, d ? d->class_name : "unknown",
                           d ? std::abs(d->delta) : 1, 0.45f);
    }

    if (flat) {
        return makeOutcome(FridgeEventType::OrganizeConfirmed, "", 0, 0.50f);
    }
    return makeOutcome(FridgeEventType::NeedsReview, "unknown", 1, 0.40f);
}

}  // namespace fridge
