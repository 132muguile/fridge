#include "fridge/inventory/inventory_review.hpp"

#include "fridge/session/event_fusion.hpp"

#include <algorithm>

namespace fridge {

std::vector<std::string> reviewReasons(const InteractionRecord& record,
                                       float low_conf_threshold) {
    if (!record.fusion_review_reason.empty()) {
        return {record.fusion_review_reason};
    }
    if (record.fusion_decision_tier == "needs_review") {
        return {"needs_review"};
    }

    std::vector<std::string> reasons;
    if (!record.confirmed) {
        reasons.push_back("no_confirmed");
        return reasons;
    }
    const ConfirmedInfo& c = *record.confirmed;
    if (c.type == FridgeEventType::OrganizeConfirmed ||
        c.type == FridgeEventType::HandInterference ||
        c.type == FridgeEventType::BaselineInitialized || c.type == FridgeEventType::NoChange ||
        c.type == FridgeEventType::ScanEmpty || c.type == FridgeEventType::ScanUncertain) {
        return reasons;
    }
    if (record.fusion_decision_tier == "ignore") {
        return reasons;
    }
    if (record.fusion_decision_tier == "auto_confirm") {
        return reasons;
    }
    if (c.type == FridgeEventType::NeedsReview) {
        reasons.push_back("needs_review");
    }
    if (c.confidence < low_conf_threshold) {
        reasons.push_back("low_final_confidence");
    }
    if (record.before_items.empty() || record.after_items.empty()) {
        reasons.push_back("empty_before_or_after");
    }
    int delta_classes = 0;
    for (const auto& d : record.item_delta) {
        if (d.delta != 0) {
            ++delta_classes;
        }
    }
    if (delta_classes > 1) {
        reasons.push_back("multi_item_delta");
    }
    if (!record.candidate && !record.item_delta.empty()) {
        reasons.push_back("item_delta_without_candidate");
    }
    return reasons;
}

bool shouldQueueForReview(const InteractionRecord& record, float low_conf_threshold,
                          std::string& primary_reason) {
    if (record.fusion_decision_tier == "ignore" ||
        record.fusion_decision_tier == "auto_confirm") {
        return false;
    }
    if (record.fusion_decision_tier == "needs_review") {
        primary_reason =
            record.fusion_review_reason.empty() ? "needs_review" : record.fusion_review_reason;
        return true;
    }

    const auto reasons = reviewReasons(record, low_conf_threshold);
    if (reasons.empty()) {
        return false;
    }
    primary_reason = reasons.front();
    return true;
}

}  // namespace fridge
