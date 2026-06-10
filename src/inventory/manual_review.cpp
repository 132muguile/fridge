#include "fridge/inventory/manual_review.hpp"

#include <chrono>
#include <sstream>

namespace fridge {

namespace {

FridgeEventType eventTypeFromName(const std::string& name) {
    if (name == "put_in_confirmed" || name == "put_in") {
        return FridgeEventType::PutInConfirmed;
    }
    if (name == "take_out_confirmed" || name == "take_out") {
        return FridgeEventType::TakeOutConfirmed;
    }
    if (name == "needs_review") {
        return FridgeEventType::NeedsReview;
    }
    return FridgeEventType::None;
}

FridgeEventType inferFromDelta(const ReviewQueueEntry& entry) {
    if (entry.item_delta > 0) {
        return FridgeEventType::PutInConfirmed;
    }
    if (entry.item_delta < 0) {
        return FridgeEventType::TakeOutConfirmed;
    }
    return FridgeEventType::None;
}

}  // namespace

bool resolveManualConfirmed(const ReviewQueueEntry& entry, const std::string& action,
                            ConfirmedInfo& out) {
    if (entry.class_name.empty()) {
        return false;
    }
    out.class_name = entry.class_name;
    out.quantity = entry.quantity > 0 ? entry.quantity : 1;
    out.confidence = 0.9f;

    if (action == "put_in" || action == "put") {
        out.type = FridgeEventType::PutInConfirmed;
        return true;
    }
    if (action == "take_out" || action == "take") {
        out.type = FridgeEventType::TakeOutConfirmed;
        return true;
    }
    if (action != "confirm") {
        return false;
    }

    const FridgeEventType hinted = eventTypeFromName(entry.confirmed_type);
    if (hinted == FridgeEventType::PutInConfirmed || hinted == FridgeEventType::TakeOutConfirmed) {
        out.type = hinted;
        return true;
    }

    const FridgeEventType inferred = inferFromDelta(entry);
    if (inferred != FridgeEventType::None) {
        out.type = inferred;
        out.quantity = std::max(1, std::abs(entry.item_delta));
        return true;
    }

    return false;
}

std::string manualReviewJsonl(const std::string& action, const ReviewQueueEntry& entry,
                              const ConfirmedInfo* applied) {
    const auto now = std::chrono::system_clock::now();
    const int64_t wall_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                now.time_since_epoch())
                                .count();
    std::ostringstream os;
    os << "{\"record_type\":\"manual_review\""
       << ",\"type\":\"" << action << "\""
       << ",\"action\":\"" << action << "\""
       << ",\"queue_id\":" << entry.id << ",\"reason\":\"" << entry.reason << "\""
       << ",\"session_id\":" << entry.session_id << ",\"ts\":" << entry.timestamp_ms
       << ",\"wall_ts\":" << wall_ms;
    if (applied) {
        os << ",\"applied\":{\"type\":\"" << fridgeEventTypeName(applied->type) << "\",\"class\":\""
           << applied->class_name << "\",\"quantity\":" << applied->quantity << "}";
    }
    os << "}";
    return os.str();
}

}  // namespace fridge
