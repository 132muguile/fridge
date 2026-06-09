#pragma once

#include "fridge/session/interaction_types.hpp"

#include <string>
#include <vector>

namespace fridge {

std::vector<std::string> reviewReasons(const InteractionRecord& record, float low_conf_threshold);

bool shouldQueueForReview(const InteractionRecord& record, float low_conf_threshold,
                          std::string& primary_reason);

}  // namespace fridge
