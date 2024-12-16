#include "fridge/gesture/track_interaction_fsm.hpp"

#include "fridge/gesture/roi_geometry.hpp"

#include <algorithm>
#include <iostream>

namespace fridge {

const HandTrack* pickStableTrack(const std::vector<HandTrack>& tracks, int frame_w, int frame_h,
                               const AppConfig& cfg) {
    const HandTrack* best = nullptr;
    float best_ov = -1.f;
    for (const auto& t : tracks) {
        if (t.age_frames < cfg.track_stable_min_age) {
            continue;
        }
        if (t.missed_frames > cfg.track_stable_max_miss) {
            continue;
        }
        if (t.quality == TrackQuality::Lost || t.quality == TrackQuality::Stale) {
            continue;
        }
        if (t.rknn_missed > cfg.rknn_show_limit) {
            continue;
        }
        const float ov = boxOverlapFractionInRoi(t.last.box, frame_w, frame_h, cfg.roi_inner_x_min,
                                                 cfg.roi_inner_x_max, cfg.roi_inner_y_min,
                                                 cfg.roi_inner_y_max, cfg.detect_roi_margin);
        if (ov < cfg.detect_roi_overlap_min) {
            continue;
        }
        if (!best || ov > best_ov + 0.02f ||
            (std::abs(ov - best_ov) <= 0.02f && t.age_frames > best->age_frames)) {
            best = &t;
            best_ov = ov;
        }
    }
    return best;
}

TrackInteractionFsm::TrackInteractionFsm(const AppConfig& cfg, const GestureRecognizer& recognizer)
    : cfg_(cfg), recognizer_(recognizer) {}

void TrackInteractionFsm::reset() {
    state_ = InteractionFsmState::Idle;
    inside_confirm_streak_ = 0;
    outside_confirm_streak_ = 0;
    inside_dwell_frames_ = 0;
    active_track_id_ = -1;
    session_ = {};
}

void TrackInteractionFsm::beginSession(const HandTrack& track, int frame_w, int frame_h) {
    session_ = {};
    session_.track_id = track.id;
    session_.first_overlap = track.roi_overlap;
    session_.max_overlap = track.roi_overlap;
    recordSample(track, frame_w, frame_h);
}

void TrackInteractionFsm::recordSample(const HandTrack& track, int frame_w, int frame_h) {
    if (frame_w <= 0 || frame_h <= 0) {
        return;
    }
    const float cx = track.last.box.centerX() / static_cast<float>(frame_w);
    const float cy = track.last.box.centerY() / static_cast<float>(frame_h);
    if (session_.inside_dwell_frames == 0) {
        session_.first_cx = cx;
        session_.first_cy = cy;
    }
    session_.last_cx = cx;
    session_.last_cy = cy;
    session_.max_overlap = std::max(session_.max_overlap, track.roi_overlap);
    session_.inside_dwell_frames = inside_dwell_frames_;
}

GestureResult TrackInteractionFsm::finishSession() {
    session_.inside_dwell_frames = inside_dwell_frames_;
    return recognizer_.classifyLeave(session_);
}

TrackInteractionUpdate TrackInteractionFsm::update(const HandTrack* stable_track, int frame_w,
                                                   int frame_h) {
    TrackInteractionUpdate out;
    out.state = state_;
    out.inside_dwell_frames = inside_dwell_frames_;
    out.active_track_id = active_track_id_;

    auto overlapOf = [&](const HandTrack& t) {
        return boxOverlapFractionInRoi(t.last.box, frame_w, frame_h, cfg_.roi_inner_x_min,
                                      cfg_.roi_inner_x_max, cfg_.roi_inner_y_min,
                                      cfg_.roi_inner_y_max, cfg_.detect_roi_margin);
    };

    switch (state_) {
        case InteractionFsmState::Idle: {
            if (!stable_track) {
                inside_confirm_streak_ = 0;
                break;
            }
            const float ov = overlapOf(*stable_track);
            if (ov >= cfg_.roi_inside_overlap) {
                inside_confirm_streak_ += 1;
            } else {
                inside_confirm_streak_ = 0;
            }
            if (inside_confirm_streak_ >= cfg_.fsm_enter_inside_frames) {
                state_ = InteractionFsmState::HandInside;
                active_track_id_ = stable_track->id;
                inside_dwell_frames_ = 0;
                outside_confirm_streak_ = 0;
                beginSession(*stable_track, frame_w, frame_h);
                out.state_changed = true;
                std::cout << "[fsm] IDLE -> HAND_INSIDE id=" << active_track_id_ << "\n";
            }
            break;
        }
        case InteractionFsmState::HandInside: {
            if (!stable_track || stable_track->id != active_track_id_) {
                outside_confirm_streak_ += 1;
            } else {
                const float ov = stable_track->roi_overlap > 0.f ? stable_track->roi_overlap
                                                                 : overlapOf(*stable_track);
                if (ov <= cfg_.roi_outside_overlap) {
                    outside_confirm_streak_ += 1;
                    inside_confirm_streak_ = 0;
                } else if (ov >= cfg_.roi_inside_overlap) {
                    outside_confirm_streak_ = 0;
                    inside_dwell_frames_ += 1;
                    recordSample(*stable_track, frame_w, frame_h);
                } else {
                    outside_confirm_streak_ = 0;
                    inside_dwell_frames_ += 1;
                    recordSample(*stable_track, frame_w, frame_h);
                }
            }

            if (outside_confirm_streak_ >= cfg_.fsm_exit_outside_frames) {
                out.gesture = finishSession();
                state_ = InteractionFsmState::Idle;
                active_track_id_ = -1;
                inside_confirm_streak_ = 0;
                outside_confirm_streak_ = 0;
                inside_dwell_frames_ = 0;
                session_ = {};
                out.state_changed = true;
                if (out.gesture.type != GestureType::None) {
                    std::cout << "[fsm] HAND_INSIDE -> leave gesture="
                              << gestureTypeName(out.gesture.type)
                              << " dwell=" << out.inside_dwell_frames << "\n";
                } else {
                    std::cout << "[fsm] HAND_INSIDE -> IDLE (dwell too short)\n";
                }
            }
            break;
        }
        case InteractionFsmState::HandLeft:
            state_ = InteractionFsmState::Idle;
            out.state_changed = true;
            break;
    }

    out.state = state_;
    out.inside_dwell_frames = inside_dwell_frames_;
    out.active_track_id = active_track_id_;
    return out;
}

}  // namespace fridge
