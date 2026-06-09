#include "fridge/inventory/inventory_review.hpp"

#include "fridge/inventory/item_diff.hpp"

#include <algorithm>

namespace fridge {

std::vector<std::string> reviewReasons(const InteractionRecord& record,
                                       float low_conf_threshold) {
    std::vector<std::string> reasons;
    if (!record.confirmed) {
        reasons.push_back("no_confirmed");
        return reasons;
    }
    const ConfirmedInfo& c = *record.confirmed;
    if (c.type == FridgeEventType::OrganizeConfirmed ||
        c.type == FridgeEventType::HandInterference) {
        return reasons;
    }
    if (c.type == FridgeEventType::NeedsReview) {
        reasons.push_back("needs_review");
    }
    if (c.type == FridgeEventType::PutInConfirmed || c.type == FridgeEventType::TakeOutConfirmed) {
        if (c.confidence < low_conf_threshold) {
            reasons.push_back("low_confidence_confirmed");
        }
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
    const bool added = std::any_of(record.item_delta.begin(), record.item_delta.end(),
                                   [](const ItemCountDelta& d) { return d.delta > 0; });
    const bool removed = std::any_of(record.item_delta.begin(), record.item_delta.end(),
                                     [](const ItemCountDelta& d) { return d.delta < 0; });
    if (c.type == FridgeEventType::TakeOutConfirmed && added) {
        reasons.push_back("class_conflict_take_vs_add");
    }
    if (c.type == FridgeEventType::PutInConfirmed && removed && !added) {
        reasons.push_back("class_conflict_put_vs_remove");
    }
    return reasons;
}

bool shouldQueueForReview(const InteractionRecord& record, float low_conf_threshold,
                          std::string& primary_reason) {
    const auto reasons = reviewReasons(record, low_conf_threshold);
    if (reasons.empty()) {
        return false;
    }
    primary_reason = reasons.front();
    return true;
}

}  // namespace fridge
