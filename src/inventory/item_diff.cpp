#include "fridge/inventory/item_diff.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <unordered_map>
#include <vector>

namespace fridge {
namespace {

std::map<std::string, int> countByClass(const std::vector<ItemDetection>& items) {
    std::map<std::string, int> counts;
    for (const auto& it : items) {
        ++counts[sanitizeItemClass(it.class_name)];
    }
    return counts;
}

void appendDelta(std::vector<ItemCountDelta>& out, const std::string& cls, int delta) {
    if (delta == 0) {
        return;
    }
    const std::string key = sanitizeItemClass(cls);
    for (auto& d : out) {
        if (d.class_name == key) {
            d.delta += delta;
            return;
        }
    }
    out.push_back({key, delta});
}

int medianCount(const std::vector<int>& values) {
    if (values.empty()) {
        return 0;
    }
    std::vector<int> sorted = values;
    std::sort(sorted.begin(), sorted.end());
    const size_t n = sorted.size();
    if (n % 2 == 1) {
        return sorted[n / 2];
    }
    return (sorted[n / 2 - 1] + sorted[n / 2]) / 2;
}

}  // namespace

std::map<std::string, int> countItemsByClass(const std::vector<ItemDetection>& items) {
    return countByClass(items);
}

std::vector<ItemCountDelta> diffItemsByCount(const std::vector<ItemDetection>& before,
                                             const std::vector<ItemDetection>& after) {
    const auto before_counts = countByClass(before);
    const auto after_counts = countByClass(after);
    std::vector<ItemCountDelta> deltas;
    for (const auto& [cls, cnt] : after_counts) {
        const int b = before_counts.count(cls) ? before_counts.at(cls) : 0;
        appendDelta(deltas, cls, cnt - b);
    }
    for (const auto& [cls, cnt] : before_counts) {
        if (after_counts.count(cls) == 0) {
            appendDelta(deltas, cls, -cnt);
        }
    }
    return deltas;
}

std::vector<ItemCountDelta> diffItemsByIoU(const std::vector<ItemDetection>& before,
                                           const std::vector<ItemDetection>& after,
                                           float iou_match_thresh) {
    iou_match_thresh = std::max(0.05f, std::min(0.95f, iou_match_thresh));
    std::vector<bool> before_used(before.size(), false);
    std::vector<bool> after_used(after.size(), false);

    for (size_t i = 0; i < before.size(); ++i) {
        int best_j = -1;
        float best_iou = 0.f;
        for (size_t j = 0; j < after.size(); ++j) {
            if (after_used[j] || before[i].class_name != after[j].class_name) {
                continue;
            }
            const float iou = rectIou(before[i].box, after[j].box);
            if (iou >= iou_match_thresh && iou > best_iou) {
                best_iou = iou;
                best_j = static_cast<int>(j);
            }
        }
        if (best_j >= 0) {
            before_used[i] = true;
            after_used[static_cast<size_t>(best_j)] = true;
        }
    }

    std::vector<ItemCountDelta> deltas;
    for (size_t j = 0; j < after.size(); ++j) {
        if (!after_used[j]) {
            appendDelta(deltas, after[j].class_name, 1);
        }
    }
    for (size_t i = 0; i < before.size(); ++i) {
        if (!before_used[i]) {
            appendDelta(deltas, before[i].class_name, -1);
        }
    }
    return deltas;
}

std::vector<ItemCountDelta> diffItems(const std::vector<ItemDetection>& before,
                                      const std::vector<ItemDetection>& after,
                                      float iou_match_thresh, bool prefer_iou) {
    if (prefer_iou) {
        return diffItemsByIoU(before, after, iou_match_thresh);
    }
    return diffItemsByCount(before, after);
}

std::vector<ItemDetection> aggregateItemSnapshots(
    const std::vector<std::vector<ItemDetection>>& frames) {
    if (frames.empty()) {
        return {};
    }
    if (frames.size() == 1) {
        return frames.front();
    }

    std::map<std::string, std::vector<const ItemDetection*>> pool;
    std::map<std::string, std::vector<int>> per_class_series;
    for (const auto& frame : frames) {
        for (const auto& det : frame) {
            const std::string cls = sanitizeItemClass(det.class_name);
            pool[cls].push_back(&det);
            if (!per_class_series.count(cls)) {
                per_class_series[cls] = std::vector<int>(frames.size(), 0);
            }
        }
    }
    for (size_t fi = 0; fi < frames.size(); ++fi) {
        const auto counts = countByClass(frames[fi]);
        for (auto& [cls, series] : per_class_series) {
            series[fi] = counts.count(cls) ? counts.at(cls) : 0;
        }
    }

    std::vector<ItemDetection> out;
    for (const auto& [cls, series] : per_class_series) {
        const int target = medianCount(series);
        if (target <= 0) {
            continue;
        }
        auto& refs = pool[cls];
        std::sort(refs.begin(), refs.end(), [](const ItemDetection* a, const ItemDetection* b) {
            return a->score > b->score;
        });
        const int take = std::min(target, static_cast<int>(refs.size()));
        for (int i = 0; i < take; ++i) {
            out.push_back(*refs[static_cast<size_t>(i)]);
        }
    }
    return out;
}

ItemSnapshotQuality assessItemSnapshotQuality(const std::vector<ItemDetection>& items,
                                              const ItemSnapshotQualityGate& gate) {
    ItemSnapshotQuality q;
    q.item_count = static_cast<int>(items.size());
    q.too_empty = q.item_count < std::max(1, gate.min_items);
    if (items.empty()) {
        return q;
    }
    float sum = 0.f;
    for (const auto& d : items) {
        sum += d.score;
        if (d.score < gate.low_conf_threshold) {
            ++q.low_conf_count;
        }
    }
    q.avg_conf = sum / static_cast<float>(items.size());
    const bool low_avg = q.avg_conf < gate.min_avg_conf;
    const bool too_many_low =
        q.low_conf_count >= std::max(1, q.item_count / 2);
    q.acceptable = !q.too_empty && !low_avg && !too_many_low;
    return q;
}

std::vector<ItemDetection> filterItemsMinScore(const std::vector<ItemDetection>& items,
                                               float min_score) {
    std::vector<ItemDetection> out;
    out.reserve(items.size());
    for (const auto& it : items) {
        if (it.score >= min_score) {
            out.push_back(it);
        }
    }
    return out;
}

std::vector<ItemDetection> filterItemsWeakTier(const std::vector<ItemDetection>& items,
                                               float weak_min, float strong_min) {
    std::vector<ItemDetection> out;
    out.reserve(items.size());
    for (const auto& it : items) {
        if (it.score >= weak_min && it.score < strong_min) {
            out.push_back(it);
        }
    }
    return out;
}

TieredItemDiff tieredItemDiff(const std::vector<ItemDetection>& before,
                              const std::vector<ItemDetection>& after, float iou_match_thresh,
                              bool prefer_iou, float strong_min, float weak_min) {
    TieredItemDiff out;
    out.strong_before = filterItemsMinScore(before, strong_min);
    out.strong_after = filterItemsMinScore(after, strong_min);
    out.weak_before = filterItemsWeakTier(before, weak_min, strong_min);
    out.weak_after = filterItemsWeakTier(after, weak_min, strong_min);
    out.strong_delta =
        diffItems(out.strong_before, out.strong_after, iou_match_thresh, prefer_iou);
    return out;
}

}  // namespace fridge
