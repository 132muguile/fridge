#pragma once

#include "fridge/inventory/review_queue.hpp"
#include "fridge/session/interaction_types.hpp"

#include <string>

namespace fridge {

/** Resolve put/take from review entry and requested action (confirm / put_in / take_out). */
bool resolveManualConfirmed(const ReviewQueueEntry& entry, const std::string& action,
                            ConfirmedInfo& out);

std::string manualReviewJsonl(const std::string& action, const ReviewQueueEntry& entry,
                              const ConfirmedInfo* applied);

}  // namespace fridge
