#include "fridge/vision/item_track_stabilizer.hpp"

#include <algorithm>
#include <cmath>

namespace fridge {
namespace {

float boxIou(const Rect2f& a, const Rect2f& b) {
    const float x1 = std::max(a.x1, b.x1);
    const float y1 = std::max(a.y1, b.y1);
    const float x2 = std::min(a.x2, b.x2);
    const float y2 = std::min(a.y2, b.y2);
    const float inter = std::max(0.f, x2 - x1) * std::max(0.f, y2 - y1);
    const float area_a = std::max(0.f, a.x2 - a.x1) * std::max(0.f, a.y2 - a.y1);
    const float area_b = std::max(0.f, b.x2 - b.x1) * std::max(0.f, b.y2 - b.y1);
    const float uni = area_a + area_b - inter;
    return uni > 0.f ? inter / uni : 0.f;
}

void blendBox(Rect2f& dst, const Rect2f& src, float alpha) {
    alpha = std::max(0.f, std::min(1.f, alpha));
    const float keep = 1.f - alpha;
    dst.x1 = alpha * src.x1 + keep * dst.x1;
    dst.y1 = alpha * src.y1 + keep * dst.y1;
    dst.x2 = alpha * src.x2 + keep * dst.x2;
    dst.y2 = alpha * src.y2 + keep * dst.y2;
}

}  // namespace

void ItemTrackStabilizer::reset() { tracks_.clear(); }

std::vector<ItemDetection> ItemTrackStabilizer::update(const std::vector<ItemDetection>& raw,
                                                       const AppConfig& cfg) {
    const float iou_thresh = std::max(0.05f, cfg.item_iou_match_thresh);
    const float alpha = std::max(0.05f, std::min(1.f, cfg.item_smooth_alpha));
    const int hold = std::max(0, cfg.item_hold_frames);
    const int min_hits = std::max(1, cfg.item_stable_min_hits);

    std::vector<bool> raw_used(raw.size(), false);
    for (auto& track : tracks_) {
        int best_j = -1;
        float best_iou = 0.f;
        for (size_t j = 0; j < raw.size(); ++j) {
            if (raw_used[j]) {
                continue;
            }
            const float iou = boxIou(track.det.box, raw[j].box);
            if (iou >= iou_thresh && iou > best_iou) {
                best_iou = iou;
                best_j = static_cast<int>(j);
            }
        }

        if (best_j >= 0) {
            raw_used[static_cast<size_t>(best_j)] = true;
            const ItemDetection& m = raw[static_cast<size_t>(best_j)];
            blendBox(track.det.box, m.box, alpha);
            if (m.class_name == track.det.class_name || m.score >= track.det.score) {
                track.det.class_name = m.class_name;
            }
            track.det.score = std::max(track.det.score * 0.85f + m.score * 0.15f, m.score);
            ++track.hits;
            track.misses = 0;
        } else {
            ++track.misses;
        }
    }

    tracks_.erase(std::remove_if(tracks_.begin(), tracks_.end(),
                                 [&](const Track& t) { return t.misses > hold; }),
                  tracks_.end());

    for (size_t j = 0; j < raw.size(); ++j) {
        if (raw_used[j]) {
            continue;
        }
        Track track;
        track.det = raw[j];
        track.hits = 1;
        tracks_.push_back(std::move(track));
    }

    std::vector<ItemDetection> stable;
    stable.reserve(tracks_.size());
    for (const Track& t : tracks_) {
        if (t.hits >= min_hits && t.misses <= hold) {
            stable.push_back(t.det);
        }
    }
    return stable;
}

}  // namespace fridge
