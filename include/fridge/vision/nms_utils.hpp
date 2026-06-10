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

/** Greedy non-maximum merging: union boxes instead of suppressing (SAHI GREEDYNMM). */
template<typename Det, typename OverlapFn, typename SameClassFn, typename MergeFn>
std::vector<Det> greedyNmm(std::vector<Det> dets, float match_thresh, OverlapFn overlap_fn,
                           SameClassFn same_class_fn, MergeFn merge_fn) {
    if (dets.size() <= 1) {
        return dets;
    }
    match_thresh = std::max(0.05f, std::min(0.95f, match_thresh));
    std::sort(dets.begin(), dets.end(),
              [](const Det& a, const Det& b) { return a.score > b.score; });

    std::vector<Det> merged;
    merged.reserve(dets.size());
    for (const Det& det : dets) {
        int best = -1;
        float best_ov = 0.f;
        for (size_t i = 0; i < merged.size(); ++i) {
            if (!same_class_fn(merged[i], det)) {
                continue;
            }
            const float ov = overlap_fn(merged[i], det);
            if (ov >= match_thresh && ov > best_ov) {
                best_ov = ov;
                best = static_cast<int>(i);
            }
        }
        if (best >= 0) {
            merge_fn(merged[static_cast<size_t>(best)], det);
        } else {
            merged.push_back(det);
        }
    }
    return merged;
}

}  // namespace fridge
