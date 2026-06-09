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

    std::map<std::string, int> max_count;
    std::map<std::string, std::vector<const ItemDetection*>> pool;
    for (const auto& frame : frames) {
        const auto counts = countByClass(frame);
        for (const auto& [cls, cnt] : counts) {
            max_count[cls] = std::max(max_count[cls], cnt);
        }
        for (const auto& det : frame) {
            const std::string cls = sanitizeItemClass(det.class_name);
            pool[cls].push_back(&det);
        }
    }

    std::vector<ItemDetection> out;
    for (const auto& [cls, target] : max_count) {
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

}  // namespace fridge
