#pragma once

#include "fridge/core/types.hpp"
#include "fridge/session/interaction_types.hpp"
#include "fridge/session/session_types.hpp"

#include <string>
#include <vector>

namespace fridge {

std::string fridgeEventToJsonl(const FridgeEvent& e);
std::string sessionEventToJsonl(const SessionEvent& e);
std::string itemSnapshotToJsonl(int session_id, int64_t ts_ms, const char* tag,
                                const std::vector<ItemDetection>& items);
std::string interactionRecordToJsonl(const InteractionRecord& r);

void appendJsonlLine(const std::string& path, const std::string& line);

}  // namespace fridge
