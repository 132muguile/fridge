#pragma once

#include <algorithm>
#include <cmath>
#include <vector>

namespace fridge {

/** Greedy score-sorted NMS with optional same-class filter. */
template<typename Det, typename IouFn, typename SameClassFn>
std::vector<Det> nmsGreedy(std::vector<Det> dets, float nms_thresh, IouFn iou_fn,
                           SameClassFn same_class_fn) {
    if (dets.size() <= 1) {
        return dets;
    }
    nms_thresh = std::max(0.05f, std::min(0.95f, nms_thresh));
    std::sort(dets.begin(), dets.end(),
              [](const Det& a, const Det& b) { return a.score > b.score; });

    std::vector<Det> kept;
    std::vector<bool> removed(dets.size(), false);
    kept.reserve(dets.size());
    for (size_t i = 0; i < dets.size(); ++i) {
        if (removed[i]) {
            continue;
        }
        kept.push_back(dets[i]);
        for (size_t j = i + 1; j < dets.size(); ++j) {
            if (removed[j]) {
                continue;
            }
            if (same_class_fn(dets[i], dets[j]) && iou_fn(dets[i], dets[j]) > nms_thresh) {
                removed[j] = true;
            }
        }
    }
    return kept;
}

}  // namespace fridge
