#include "fridge/session/object_interaction_tracker.hpp"

#include "fridge/core/track_associator.hpp"
#include "fridge/gesture/roi_geometry.hpp"

#include <algorithm>
#include <cmath>

namespace fridge {

namespace {

constexpr float kDoorBoundaryBandPx = 28.f;
constexpr float kSameMotionCosThreshold = 0.55f;

constexpr float kClassMatchWeight = 2.0f;
constexpr float kIouWeight = 1.5f;
constexpr float kCenterDistWeight = 1.0f;
constexpr float kKalmanPredWeight = 0.8f;
constexpr float kHandProxWeight = 0.5f;
constexpr float kMatchScoreMin = 0.55f;
constexpr float kImpossible = -1e6f;

float trackIou(const Rect2f& a, const Rect2f& b) { return rectIou(a, b); }

float centerDistanceNorm(const Rect2f& a, const Rect2f& b, int frame_w, int frame_h) {
    const float dx = a.centerX() - b.centerX();
    const float dy = a.centerY() - b.centerY();
    const float diag = std::sqrt(static_cast<float>(frame_w * frame_w + frame_h * frame_h));
    if (diag < 1.f) return 1.f;
    return std::sqrt(dx * dx + dy * dy) / diag;
}

float handProximityScore(const Rect2f& det_box, const Rect2f& hand_box, float expand_ratio,
                         float min_iou) {
    if (hand_box.width() <= 1.f || hand_box.height() <= 1.f) {
        return 0.f;
    }
    const Rect2f expanded = expandRect(hand_box, expand_ratio);
    const float iou = rectIou(det_box, expanded);
    if (iou < min_iou && !rectCenterInside(det_box, expanded)) {
        return 0.f;
    }
    return std::min(1.f, iou * 2.f);
}

bool isOutsideZone(ItemZone z) {
    return z == ItemZone::Outside || z == ItemZone::DoorBoundary ||
           z == ItemZone::NearHandOutside;
}

bool isInsideZone(ItemZone z) {
    return z == ItemZone::ShelfInside || z == ItemZone::DoorBoundary ||
           z == ItemZone::NearHandInside;
}

bool zonesImplyPutIn(ItemZone first_z, ItemZone last_z, int boundary_cross) {
    if (boundary_cross <= 0) return false;
    if (isOutsideZone(first_z) && isInsideZone(last_z)) return true;
    return first_z == ItemZone::Outside && last_z == ItemZone::ShelfInside;
}

bool zonesImplyTakeOut(ItemZone first_z, ItemZone last_z, int boundary_cross) {
    if (boundary_cross <= 0) return false;
    if (isInsideZone(first_z) && isOutsideZone(last_z)) return true;
    return first_z == ItemZone::ShelfInside && last_z == ItemZone::Outside;
}

bool zoneCrossesShelfBoundary(ItemZone prev, ItemZone cur) {
    if (prev == ItemZone::Unknown || cur == ItemZone::Unknown) return false;
    if ((prev == ItemZone::DoorBoundary || cur == ItemZone::DoorBoundary) && prev != cur) return true;
    const bool prev_out = isOutsideZone(prev) && prev != ItemZone::DoorBoundary;
    const bool prev_in = isInsideZone(prev) && prev != ItemZone::DoorBoundary;
    const bool cur_out = isOutsideZone(cur) && cur != ItemZone::DoorBoundary;
    const bool cur_in = isInsideZone(cur) && cur != ItemZone::DoorBoundary;
    return (prev_out && cur_in) || (prev_in && cur_out);
}

bool isInsideShelfZone(const Rect2f& item_box, int frame_w, int frame_h, const AppConfig& cfg) {
    return boxInInventoryRoi(item_box, frame_w, frame_h, cfg);
}

bool isDoorBoundaryZone(const Rect2f& item_box, int frame_w, int frame_h, const AppConfig& cfg) {
    if (frame_w <= 0 || frame_h <= 0) {
        return false;
    }
    const Rect2f roi = roiRectPixels(frame_w, frame_h, cfg.inventory_roi_x_min,
                                     cfg.inventory_roi_x_max, cfg.inventory_roi_y_min,
                                     cfg.inventory_roi_y_max, 0.f);
    const float cx = item_box.centerX();
    const float cy = item_box.centerY();
    const float band = kDoorBoundaryBandPx;
    const bool near_edge = cx <= roi.x1 + band || cx >= roi.x2 - band || cy <= roi.y1 + band ||
                           cy >= roi.y2 - band;
    return near_edge && itemRoiOverlap(item_box, frame_w, frame_h, cfg) >= 0.05f;
}

float sameMotionScore(float hand_vx, float hand_vy, float item_vx, float item_vy) {
    const float hand_mag = std::sqrt(hand_vx * hand_vx + hand_vy * hand_vy);
    const float item_mag = std::sqrt(item_vx * item_vx + item_vy * item_vy);
    if (hand_mag < 1.5f || item_mag < 1.5f) {
        return 0.f;
    }
    const float dot = hand_vx * item_vx + hand_vy * item_vy;
    const float cos_sim = dot / (hand_mag * item_mag);
    if (cos_sim < kSameMotionCosThreshold) {
        return 0.f;
    }
    return std::min(1.f, (cos_sim - kSameMotionCosThreshold) / (1.f - kSameMotionCosThreshold));
}

}  // namespace

const char* itemZoneName(ItemZone z) {
    switch (z) {
        case ItemZone::Outside:
            return "outside";
        case ItemZone::DoorBoundary:
            return "door_boundary";
        case ItemZone::ShelfInside:
            return "shelf_inside";
        case ItemZone::NearHandOutside:
            return "near_hand_outside";
        case ItemZone::NearHandInside:
            return "near_hand_inside";
        case ItemZone::OccludedNearHand:
            return "occluded_near_hand";
        default:
            return "unknown";
    }
}

const char* objectTrajectoryActionName(ObjectTrajectoryAction a) {
    switch (a) {
        case ObjectTrajectoryAction::PutIn:
            return "put_in";
        case ObjectTrajectoryAction::TakeOut:
            return "take_out";
        case ObjectTrajectoryAction::None:
            return "none";
        case ObjectTrajectoryAction::Ambiguous:
            return "ambiguous";
        default:
            return "unknown";
    }
}

ObjectInteractionTracker::ObjectInteractionTracker(const AppConfig& cfg) : cfg_(cfg) {}

void ObjectInteractionTracker::reset() {
    tracks_.clear();
    next_id_ = 1;
    last_hand_box_ = {};
    has_hand_box_ = false;
    last_hand_cx_ = 0.f;
    last_hand_cy_ = 0.f;
    has_hand_center_ = false;
    hand_vx_ = 0.f;
    hand_vy_ = 0.f;
    bound_hand_track_id_ = -1;
}

ItemZone ObjectInteractionTracker::classifyZone(const Rect2f& item_box, const Rect2f& hand_box,
                                                int frame_w, int frame_h) const {
    bool near_hand = false;
    if (hand_box.width() > 1.f && hand_box.height() > 1.f) {
        const Rect2f expanded = expandRect(hand_box, cfg_.hand_held_box_expand);
        if (rectCenterInside(item_box, expanded) ||
            rectIou(item_box, expanded) >= cfg_.hand_held_min_iou) {
            near_hand = true;
        }
    }
    const bool inside_shelf = isInsideShelfZone(item_box, frame_w, frame_h, cfg_);
    if (near_hand) {
        return inside_shelf ? ItemZone::NearHandInside : ItemZone::NearHandOutside;
    }
    if (inside_shelf) {
        return ItemZone::ShelfInside;
    }
    if (isDoorBoundaryZone(item_box, frame_w, frame_h, cfg_)) {
        return ItemZone::DoorBoundary;
    }
    return ItemZone::Outside;
}

void ObjectInteractionTracker::pruneTracks() {
    const int max_miss = std::max(1, cfg_.object_track_max_missed);
    tracks_.erase(std::remove_if(tracks_.begin(), tracks_.end(),
                                 [max_miss](const Track& t) {
                                     if (t.misses > max_miss) {
                                         return true;
                                     }
                                     return t.lost_after_near_hand > max_miss / 2 &&
                                            t.near_hand_streak >= 2;
                                 }),
                  tracks_.end());
}

void ObjectInteractionTracker::update(const std::vector<ItemDetection>& items,
                                      const Rect2f& hand_box, int hand_track_id, int frame_w,
                                      int frame_h) {
    if (frame_w <= 0 || frame_h <= 0) {
        return;
    }

    if (hand_box.width() > 1.f && hand_box.height() > 1.f) {
        const float cx = hand_box.centerX();
        const float cy = hand_box.centerY();
        if (has_hand_center_) {
            hand_vx_ = cx - last_hand_cx_;
            hand_vy_ = cy - last_hand_cy_;
        }
        last_hand_cx_ = cx;
        last_hand_cy_ = cy;
        has_hand_center_ = true;
        last_hand_box_ = hand_box;
        has_hand_box_ = true;
        if (hand_track_id >= 0) {
            bound_hand_track_id_ = hand_track_id;
        }
    }

    const Rect2f hand = has_hand_box_ ? last_hand_box_ : hand_box;

    for (auto& t : tracks_) {
        t.misses += 1;
        if (t.has_center) {
            t.predicted_box = predictBox(t);
            t.has_predicted_box = true;
        }
    }

    const float min_score = cfg_.hand_held_min_item_score;
    const float high_thresh = min_score * 1.5f;
    std::vector<int> high_dets;
    for (int di = 0; di < static_cast<int>(items.size()); ++di) {
        if (items[di].score < min_score) {
            continue;
        }
        if (items[di].score >= high_thresh) {
            high_dets.push_back(di);
        }
    }

    const float match_min = kMatchScoreMin;
    const int num_tracks = static_cast<int>(tracks_.size());
    const int num_dets = static_cast<int>(items.size());
    const auto assignments = byteTrackAssociate(
        num_tracks, num_dets,
        [&](int ti, int di) {
            if (items[di].score < min_score) {
                return kImpossible;
            }
            return compoundMatchScore(tracks_[static_cast<size_t>(ti)], items[di], hand, frame_w,
                                      frame_h);
        },
        [&](int di) { return items[di].score >= high_thresh; }, match_min);

    std::vector<bool> det_used(items.size(), false);
    for (const auto& m : assignments) {
        if (m.track_idx < 0 || m.det_idx < 0) {
            continue;
        }
        det_used[static_cast<size_t>(m.det_idx)] = true;
    }

    for (const auto& m : assignments) {
        if (m.track_idx < 0 || m.det_idx < 0) {
            continue;
        }
        auto& t = tracks_[m.track_idx];
        const auto& det = items[m.det_idx];
        const ItemZone zone = classifyZone(det.box, hand, frame_w, frame_h);
        const float cx = det.box.centerX();
        const float cy = det.box.centerY();

        if (zoneCrossesShelfBoundary(t.last_zone, zone)) {
            t.boundary_cross_count += 1;
        }
        if (t.has_center) {
            t.vx = cx - t.last_cx;
            t.vy = cy - t.last_cy;
            if (has_hand_center_) {
                const float motion = sameMotionScore(hand_vx_, hand_vy_, t.vx, t.vy);
                if (motion > 0.f) {
                    t.same_motion_hits += 1;
                }
            }
        }
        if (!t.has_center) {
            t.first_cx = cx;
            t.first_cy = cy;
        }
        t.last_cx = cx;
        t.last_cy = cy;
        t.has_center = true;
        t.det = det;
        t.hits += 1;
        t.misses = 0;
        t.lost_after_near_hand = 0;
        t.last_zone = zone;
        if (det.score < high_thresh) {
            t.low_score_hits += 1;
        }
        if (bound_hand_track_id_ >= 0) {
            t.hand_track_id = bound_hand_track_id_;
        }
        if (zone == ItemZone::NearHandOutside || zone == ItemZone::NearHandInside) {
            t.near_hand_count += 1;
            t.near_hand_streak += 1;
            t.occluded_streak = 0;
        } else {
            t.near_hand_streak = 0;
        }
        t.lost_after_near_hand = 0;
    }

    for (int di : high_dets) {
        if (det_used[di]) continue;
        const auto& det = items[di];
        const ItemZone zone = classifyZone(det.box, hand, frame_w, frame_h);
        const float cx = det.box.centerX();
        const float cy = det.box.centerY();

        Track nt;
        nt.id = next_id_++;
        nt.hand_track_id = bound_hand_track_id_;
        nt.det = det;
        nt.hits = 1;
        nt.misses = 0;
        nt.first_zone = zone;
        nt.last_zone = zone;
        nt.first_cx = cx;
        nt.first_cy = cy;
        nt.last_cx = cx;
        nt.last_cy = cy;
        nt.has_center = true;
        if (zone == ItemZone::NearHandOutside || zone == ItemZone::NearHandInside) {
            nt.near_hand_count = 1;
            nt.near_hand_streak = 1;
        }
        tracks_.push_back(nt);
    }

    for (auto& t : tracks_) {
        if (t.misses <= 0) continue;
        if (t.near_hand_streak >= 2) {
            t.lost_after_near_hand += 1;
            t.occluded_streak += 1;
            if (t.last_zone == ItemZone::NearHandOutside ||
                t.last_zone == ItemZone::NearHandInside) {
                t.last_zone = ItemZone::OccludedNearHand;
            }
        } else {
            t.near_hand_streak = 0;
            t.occluded_streak = 0;
        }
    }

    pruneTracks();
}

Rect2f ObjectInteractionTracker::predictBox(const Track& t) const {
    if (!t.has_center) return t.det.box;
    const float pw = t.det.box.width();
    const float ph = t.det.box.height();
    const float pcx = t.last_cx + t.vx;
    const float pcy = t.last_cy + t.vy;
    return {pcx - pw * 0.5f, pcy - ph * 0.5f, pcx + pw * 0.5f, pcy + ph * 0.5f};
}

float ObjectInteractionTracker::compoundMatchScore(const Track& t, const ItemDetection& det,
                                                    const Rect2f& hand_box, int frame_w,
                                                    int frame_h) const {
    float score = 0.f;

    const float class_match = (t.det.class_name == det.class_name) ? 1.f : 0.f;
    score += kClassMatchWeight * class_match;

    const float iou = rectIou(t.det.box, det.box);
    score += kIouWeight * iou;

    const float cdist = centerDistanceNorm(t.det.box, det.box, frame_w, frame_h);
    score += kCenterDistWeight * std::max(0.f, 1.f - cdist * 3.f);

    if (t.has_predicted_box) {
        const float pred_iou = rectIou(t.predicted_box, det.box);
        score += kKalmanPredWeight * pred_iou;
    }

    if (hand_box.width() > 1.f && hand_box.height() > 1.f) {
        score += kHandProxWeight * handProximityScore(det.box, hand_box,
                                                       cfg_.hand_held_box_expand,
                                                       cfg_.hand_held_min_iou);
    }

    return score;
}

int ObjectInteractionTracker::maxNearHandStreak() const {
    int best = 0;
    for (const auto& t : tracks_) {
        best = std::max(best, t.near_hand_streak);
    }
    return best;
}

ObjectTrajectoryEvidence ObjectInteractionTracker::summarize() const {
    ObjectTrajectoryEvidence out;
    const int min_hits = std::max(1, cfg_.object_track_min_hits);

    const Track* best = nullptr;
    int best_score = -1;
    for (const auto& t : tracks_) {
        if (t.hits < min_hits) {
            continue;
        }
        const int score = t.hits * 10 + t.near_hand_count * 3 + t.boundary_cross_count * 8 +
                          t.same_motion_hits * 4;
        if (!best || score > best_score) {
            best = &t;
            best_score = score;
        }
    }
    if (!best) {
        return out;
    }

    out.valid = true;
    out.track_id = best->id;
    out.hand_track_id = best->hand_track_id;
    out.class_name = best->det.class_name;
    out.first_zone = best->first_zone;
    out.last_zone = best->last_zone;
    out.hit_count = best->hits;
    out.near_hand_count = best->near_hand_count;
    out.near_hand_streak = best->near_hand_streak;
    out.boundary_cross_count = best->boundary_cross_count;
    out.motion_vx = best->vx;
    out.motion_vy = best->vy;
    out.low_score_hits = best->low_score_hits;
    out.occluded_streak = best->occluded_streak;
    if (best->same_motion_hits > 0 && best->hits > 0) {
        out.same_motion_score =
            std::min(1.f, static_cast<float>(best->same_motion_hits) / static_cast<float>(best->hits));
    }

    if (zonesImplyPutIn(best->first_zone, best->last_zone, best->boundary_cross_count)) {
        out.action = ObjectTrajectoryAction::PutIn;
        out.confidence = std::min(0.94f, 0.52f + 0.04f * static_cast<float>(best->hits) +
                                            0.06f * static_cast<float>(best->boundary_cross_count) +
                                            0.05f * out.same_motion_score);
    } else if (zonesImplyTakeOut(best->first_zone, best->last_zone, best->boundary_cross_count)) {
        out.action = ObjectTrajectoryAction::TakeOut;
        out.confidence = std::min(0.94f, 0.52f + 0.04f * static_cast<float>(best->hits) +
                                            0.06f * static_cast<float>(best->boundary_cross_count) +
                                            0.05f * out.same_motion_score);
    } else if (best->near_hand_count >= min_hits || best->near_hand_streak >= min_hits) {
        out.action = ObjectTrajectoryAction::Ambiguous;
        out.confidence = 0.45f + 0.05f * out.same_motion_score;
    } else {
        out.action = ObjectTrajectoryAction::None;
        out.confidence = 0.35f;
    }

    if (best->near_hand_streak >= min_hits) {
        out.confidence = std::min(1.f, out.confidence + 0.06f);
    }
    return out;
}

}  // namespace fridge
