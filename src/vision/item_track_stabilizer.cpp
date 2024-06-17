#include "fridge/vision/item_track_stabilizer.hpp"

#include "fridge/core/track_associator.hpp"

#include <algorithm>
#include <cmath>

namespace fridge {
namespace {

constexpr float kScoreEmaKeep = 0.85f;
constexpr float kScoreEmaNew = 0.15f;
constexpr float kImpossible = -1e6f;

void blendBox(Rect2f& dst, const Rect2f& src, float alpha) {
    alpha = std::max(0.f, std::min(1.f, alpha));
    const float keep = 1.f - alpha;
    dst.x1 = alpha * src.x1 + keep * dst.x1;
    dst.y1 = alpha * src.y1 + keep * dst.y1;
    dst.x2 = alpha * src.x2 + keep * dst.x2;
    dst.y2 = alpha * src.y2 + keep * dst.y2;
}

}  // namespace

void ItemTrackStabilizer::reset() {
    tracks_.clear();
    frame_w_ = 0;
    frame_h_ = 0;
}

Rect2f ItemTrackStabilizer::predictBox(const Track& t) const {
    if (!t.has_center) {
        return t.det.box;
    }
    const float pw = t.det.box.width();
    const float ph = t.det.box.height();
    const float pcx = t.last_cx + t.vx;
    const float pcy = t.last_cy + t.vy;
    return {pcx - pw * 0.5f, pcy - ph * 0.5f, pcx + pw * 0.5f, pcy + ph * 0.5f};
}

float ItemTrackStabilizer::matchScore(const Track& t, const ItemDetection& det, int frame_w,
                                      int frame_h) const {
    if (!t.det.class_name.empty() && det.class_name != t.det.class_name) {
        return kImpossible;
    }
    const float iou_det = rectIou(t.det.box, det.box);
    float score = iou_det;
    if (t.has_center) {
        const Rect2f pred = predictBox(t);
        const float iou_pred = rectIou(pred, det.box);
        score = 0.55f * iou_det + 0.45f * iou_pred;
    }
    if (frame_w > 0 && frame_h > 0 && t.has_center) {
        const float dx = det.box.centerX() - t.last_cx;
        const float dy = det.box.centerY() - t.last_cy;
        const float diag = std::sqrt(static_cast<float>(frame_w * frame_w + frame_h * frame_h));
        const float cdist = std::sqrt(dx * dx + dy * dy) / std::max(1.f, diag);
        score += 0.15f * std::max(0.f, 1.f - cdist * 4.f);
    }
    return score;
}

std::vector<ItemDetection> ItemTrackStabilizer::update(const std::vector<ItemDetection>& raw,
                                                       const AppConfig& cfg) {
    const float iou_thresh = std::max(0.05f, cfg.item_iou_match_thresh);
    const float alpha = std::max(0.05f, std::min(1.f, cfg.item_smooth_alpha));
    const int hold = std::max(0, cfg.item_hold_frames);
    const int min_hits = std::max(1, cfg.item_stable_min_hits);
    const float high_thresh =
        std::max(cfg.item_conf_threshold, cfg.hand_held_min_item_score) * 1.2f;

    for (const auto& det : raw) {
        frame_w_ = std::max(frame_w_, static_cast<int>(det.box.x2 + 1));
        frame_h_ = std::max(frame_h_, static_cast<int>(det.box.y2 + 1));
    }

    for (auto& track : tracks_) {
        ++track.misses;
        if (track.has_center) {
            track.last_cx += track.vx;
            track.last_cy += track.vy;
        }
    }

    const int num_tracks = static_cast<int>(tracks_.size());
    const int num_dets = static_cast<int>(raw.size());
    const auto pairs = byteTrackAssociate(
        num_tracks, num_dets,
        [&](int ti, int di) {
            return matchScore(tracks_[static_cast<size_t>(ti)], raw[static_cast<size_t>(di)],
                              frame_w_, frame_h_);
        },
        [&](int di) { return raw[static_cast<size_t>(di)].score >= high_thresh; }, iou_thresh);

    std::vector<bool> det_used(raw.size(), false);
    for (const auto& p : pairs) {
        if (p.track_idx < 0 || p.det_idx < 0) {
            continue;
        }
        det_used[static_cast<size_t>(p.det_idx)] = true;
        auto& track = tracks_[static_cast<size_t>(p.track_idx)];
        const ItemDetection& m = raw[static_cast<size_t>(p.det_idx)];

        const float cx = m.box.centerX();
        const float cy = m.box.centerY();
        if (track.has_center) {
            track.vx = cx - track.last_cx;
            track.vy = cy - track.last_cy;
        } else {
            track.last_cx = cx;
            track.last_cy = cy;
            track.has_center = true;
        }
        track.last_cx = cx;
        track.last_cy = cy;

        blendBox(track.det.box, m.box, alpha);
        if (m.class_name == track.det.class_name || m.score >= track.det.score) {
            track.det.class_name = m.class_name;
        }
        track.det.score =
            std::max(track.det.score * kScoreEmaKeep + m.score * kScoreEmaNew, m.score);
        ++track.hits;
        track.misses = 0;
    }

    tracks_.erase(std::remove_if(tracks_.begin(), tracks_.end(),
                                 [&](const Track& t) { return t.misses > hold; }),
                  tracks_.end());

    for (size_t j = 0; j < raw.size(); ++j) {
        if (det_used[j]) {
            continue;
        }
        Track track;
        track.det = raw[j];
        track.hits = 1;
        track.misses = 0;
        track.last_cx = raw[j].box.centerX();
        track.last_cy = raw[j].box.centerY();
        track.has_center = true;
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
