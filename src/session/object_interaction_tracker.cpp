#include "fridge/session/object_interaction_tracker.hpp"

#include "fridge/gesture/roi_geometry.hpp"

#include <algorithm>
#include <cmath>

namespace fridge {

namespace {

float trackIou(const Rect2f& a, const Rect2f& b) {
    return rectIou(a, b);
}

bool zonesImplyPutIn(ItemZone first_z, ItemZone last_z) {
    return first_z == ItemZone::OutsideRoi && last_z == ItemZone::InsideRoi;
}

bool zonesImplyTakeOut(ItemZone first_z, ItemZone last_z) {
    return first_z == ItemZone::InsideRoi && last_z == ItemZone::OutsideRoi;
}

}  // namespace

const char* itemZoneName(ItemZone z) {
    switch (z) {
        case ItemZone::OutsideRoi:
            return "outside";
        case ItemZone::InsideRoi:
            return "inside";
        case ItemZone::NearHand:
            return "near_hand";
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
}

ItemZone ObjectInteractionTracker::classifyZone(const Rect2f& item_box, const Rect2f& hand_box,
                                              int frame_w, int frame_h) const {
    if (hand_box.width() > 1.f && hand_box.height() > 1.f) {
        const Rect2f expanded = expandRect(hand_box, cfg_.hand_held_box_expand);
        if (rectCenterInside(item_box, expanded) ||
            rectIou(item_box, expanded) >= cfg_.hand_held_min_iou) {
            return ItemZone::NearHand;
        }
    }
    if (boxOverlapsRoi(item_box, frame_w, frame_h, cfg_, cfg_.detect_roi_margin,
                       cfg_.roi_inside_overlap)) {
        return ItemZone::InsideRoi;
    }
    return ItemZone::OutsideRoi;
}

void ObjectInteractionTracker::pruneTracks() {
    const int max_miss = std::max(1, cfg_.object_track_max_missed);
    tracks_.erase(std::remove_if(tracks_.begin(), tracks_.end(),
                                 [max_miss](const Track& t) { return t.misses > max_miss; }),
                  tracks_.end());
}

void ObjectInteractionTracker::update(const std::vector<ItemDetection>& items,
                                      const Rect2f& hand_box, int frame_w, int frame_h) {
    if (frame_w <= 0 || frame_h <= 0) {
        return;
    }
    if (hand_box.width() > 1.f && hand_box.height() > 1.f) {
        last_hand_box_ = hand_box;
        has_hand_box_ = true;
    }
    const Rect2f hand = has_hand_box_ ? last_hand_box_ : hand_box;

    for (auto& t : tracks_) {
        t.misses += 1;
    }

    const float match_iou = std::max(0.1f, cfg_.object_track_iou_match);
    for (const auto& det : items) {
        if (det.score < cfg_.hand_held_min_item_score) {
            continue;
        }
        Track* best = nullptr;
        float best_iou = 0.f;
        for (auto& t : tracks_) {
            if (t.det.class_name != det.class_name) {
                continue;
            }
            const float iou = trackIou(t.det.box, det.box);
            if (iou >= match_iou && iou > best_iou) {
                best_iou = iou;
                best = &t;
            }
        }
        const ItemZone zone = classifyZone(det.box, hand, frame_w, frame_h);
        if (best) {
            best->det = det;
            best->hits += 1;
            best->misses = 0;
            best->last_zone = zone;
            if (zone == ItemZone::NearHand) {
                best->near_hand_count += 1;
            }
            if (has_hand_box_ && zone == ItemZone::NearHand) {
                best->moving_with_hand_count += 1;
            }
        } else {
            Track nt;
            nt.id = next_id_++;
            nt.det = det;
            nt.hits = 1;
            nt.misses = 0;
            nt.first_zone = zone;
            nt.last_zone = zone;
            if (zone == ItemZone::NearHand) {
                nt.near_hand_count = 1;
                nt.moving_with_hand_count = 1;
            }
            tracks_.push_back(nt);
        }
    }

    pruneTracks();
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
        const int score = t.hits * 10 + t.near_hand_count;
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
    out.class_name = best->det.class_name;
    out.first_zone = best->first_zone;
    out.last_zone = best->last_zone;
    out.hit_count = best->hits;
    out.near_hand_count = best->near_hand_count;

    if (zonesImplyPutIn(best->first_zone, best->last_zone)) {
        out.action = ObjectTrajectoryAction::PutIn;
        out.confidence = std::min(0.92f, 0.55f + 0.04f * static_cast<float>(best->hits));
    } else if (zonesImplyTakeOut(best->first_zone, best->last_zone)) {
        out.action = ObjectTrajectoryAction::TakeOut;
        out.confidence = std::min(0.92f, 0.55f + 0.04f * static_cast<float>(best->hits));
    } else if (best->near_hand_count >= min_hits) {
        out.action = ObjectTrajectoryAction::Ambiguous;
        out.confidence = 0.45f;
    } else {
        out.action = ObjectTrajectoryAction::None;
        out.confidence = 0.35f;
    }

    if (best->near_hand_count >= min_hits) {
        out.confidence = std::min(1.f, out.confidence + 0.08f);
    }
    return out;
}

}  // namespace fridge
