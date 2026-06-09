#pragma once

#include "fridge/session/session_types.hpp"

#include <map>
#include <string>
#include <vector>

namespace fridge {

struct ItemCountDelta {
    std::string class_name;
    int delta = 0;
};

/** Never use empty class keys in inventory / fusion (avoids "" pending rows). */
inline std::string sanitizeItemClass(std::string cls) {
    auto is_space = [](unsigned char c) { return c == ' ' || c == '\t' || c == '\r' || c == '\n'; };
    while (!cls.empty() && is_space(static_cast<unsigned char>(cls.front()))) {
        cls.erase(cls.begin());
    }
    while (!cls.empty() && is_space(static_cast<unsigned char>(cls.back()))) {
        cls.pop_back();
    }
    return cls.empty() ? "unknown" : cls;
}

std::map<std::string, int> countItemsByClass(const std::vector<ItemDetection>& items);

/** Count-based diff (fast baseline). */
std::vector<ItemCountDelta> diffItemsByCount(const std::vector<ItemDetection>& before,
                                             const std::vector<ItemDetection>& after);

/** IoU matching per class; unmatched after=added, unmatched before=removed. */
std::vector<ItemCountDelta> diffItemsByIoU(const std::vector<ItemDetection>& before,
                                           const std::vector<ItemDetection>& after,
                                           float iou_match_thresh);

std::vector<ItemCountDelta> diffItems(const std::vector<ItemDetection>& before,
                                      const std::vector<ItemDetection>& after,
                                      float iou_match_thresh, bool prefer_iou);

/** Per-class max-count merge across frames (reduces single-frame flicker). */
std::vector<ItemDetection> aggregateItemSnapshots(
    const std::vector<std::vector<ItemDetection>>& frames);

}  // namespace fridge
