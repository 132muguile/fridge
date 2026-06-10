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

/** Per-class median-count merge across frames (robust to single-frame over-detect). */
std::vector<ItemDetection> aggregateItemSnapshots(
    const std::vector<std::vector<ItemDetection>>& frames);

struct ItemSnapshotQualityGate {
    int min_items = 2;
    float min_avg_conf = 0.10f;
    float low_conf_threshold = 0.10f;
};

struct ItemSnapshotQuality {
    bool acceptable = false;
    bool too_empty = true;
    float avg_conf = 0.f;
    int low_conf_count = 0;
    int item_count = 0;
};

std::vector<ItemDetection> filterItemsMinScore(const std::vector<ItemDetection>& items,
                                               float min_score);

/** weak_min <= score < strong_min */
std::vector<ItemDetection> filterItemsWeakTier(const std::vector<ItemDetection>& items,
                                               float weak_min, float strong_min);

struct TieredItemDiff {
    std::vector<ItemDetection> strong_before;
    std::vector<ItemDetection> strong_after;
    std::vector<ItemDetection> weak_before;
    std::vector<ItemDetection> weak_after;
    std::vector<ItemCountDelta> strong_delta;
};

/** Inventory auto-confirm diff uses strong tier only; weak tier is review evidence. */
TieredItemDiff tieredItemDiff(const std::vector<ItemDetection>& before,
                              const std::vector<ItemDetection>& after, float iou_match_thresh,
                              bool prefer_iou, float strong_min, float weak_min);

ItemSnapshotQuality assessItemSnapshotQuality(const std::vector<ItemDetection>& items,
                                              const ItemSnapshotQualityGate& gate);

}  // namespace fridge
