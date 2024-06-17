#include "fridge/gesture/track_interaction_fsm.hpp"

#include "fridge/gesture/roi_geometry.hpp"

#include <algorithm>
#include <cmath>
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
        if (t.rknn_missed > cfg.rknn_state_limit) {
            continue;
        }
        const float ov = boxOverlapFractionInRoi(t.last.box, frame_w, frame_h, cfg.roi_inner_x_min,
                                                 cfg.roi_inner_x_max, cfg.roi_inner_y_min,
                                                 cfg.roi_inner_y_max, cfg.detect_roi_margin);
        if (ov < cfg.detect_roi_overlap_min) {
            continue;
        }
        if (!handCenterInRoi(t.last.box, frame_w, frame_h, cfg.roi_inner_x_min, cfg.roi_inner_x_max,
                             cfg.roi_inner_y_min, cfg.roi_inner_y_max, cfg.detect_roi_margin)) {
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

const HandTrack* pickFsmTrack(const std::vector<HandTrack>& tracks, const HandTrack* stable,
                            InteractionFsmState fsm_state, int active_track_id,
                            const AppConfig& cfg) {
    if (fsm_state == InteractionFsmState::HandInside && active_track_id >= 0) {
        for (const auto& t : tracks) {
            if (t.id != active_track_id) {
                continue;
            }
            if (t.quality == TrackQuality::Lost || t.quality == TrackQuality::Stale ||
                t.rknn_missed > cfg.rknn_state_limit) {
                break;
            }
            return &t;
        }
    }
    return stable;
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
    if (session_.inside_dwell_frames == 0 && inside_dwell_frames_ <= 1) {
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

TrackInteractionUpdate TrackInteractionFsm::update(const std::vector<HandTrack>& tracks,
                                                   int frame_w, int frame_h) {
    TrackInteractionUpdate out;
    out.prev_state = state_;
    out.state = state_;
    out.inside_dwell_frames = inside_dwell_frames_;
    out.active_track_id = active_track_id_;

    const HandTrack* stable = pickStableTrack(tracks, frame_w, frame_h, cfg_);
    const HandTrack* tr = pickFsmTrack(tracks, stable, state_, active_track_id_, cfg_);

    auto overlapOf = [&](const HandTrack& t) {
        return boxOverlapFractionInRoi(t.last.box, frame_w, frame_h, cfg_.roi_inner_x_min,
                                      cfg_.roi_inner_x_max, cfg_.roi_inner_y_min,
                                      cfg_.roi_inner_y_max, cfg_.detect_roi_margin);
    };

    switch (state_) {
        case InteractionFsmState::Idle: {
            if (!stable) {
                inside_confirm_streak_ = 0;
                break;
            }
            const float ov = overlapOf(*stable);
            const bool center_in =
                handCenterInRoi(stable->last.box, frame_w, frame_h, cfg_.roi_inner_x_min,
                                cfg_.roi_inner_x_max, cfg_.roi_inner_y_min, cfg_.roi_inner_y_max,
                                cfg_.detect_roi_margin);
            if (center_in && ov >= cfg_.roi_inside_overlap) {
                inside_confirm_streak_ += 1;
            } else {
                inside_confirm_streak_ = 0;
            }
            if (inside_confirm_streak_ >= cfg_.fsm_enter_inside_frames) {
                state_ = InteractionFsmState::HandInside;
                active_track_id_ = stable->id;
                inside_dwell_frames_ = 1;
                outside_confirm_streak_ = 0;
                beginSession(*stable, frame_w, frame_h);
                out.lifecycle = InteractionLifecycle::HandEnter;
                out.state_changed = true;
            }
            break;
        }
        case InteractionFsmState::HandInside: {
            bool outside_sample = false;
            if (!tr || tr->id != active_track_id_) {
                outside_sample = true;
            } else {
                const float ov = tr->roi_overlap > 0.f ? tr->roi_overlap : overlapOf(*tr);
                const Rect2f b = tr->has_smoothed_box ? tr->smoothed_box : tr->last.box;
                const bool center_in =
                    handCenterInRoi(b, frame_w, frame_h, cfg_.roi_inner_x_min, cfg_.roi_inner_x_max,
                                    cfg_.roi_inner_y_min, cfg_.roi_inner_y_max,
                                    cfg_.detect_roi_margin);
                if (tr->rknn_missed > cfg_.rknn_state_limit ||
                    tr->quality == TrackQuality::Stale || tr->quality == TrackQuality::Lost) {
                    outside_sample = true;
                } else if (tr->missed_frames > cfg_.track_stable_max_miss) {
                    outside_sample = true;
                } else if (!center_in || ov <= cfg_.roi_outside_overlap) {
                    outside_sample = true;
                } else if (ov >= cfg_.roi_inside_overlap) {
                    outside_confirm_streak_ = 0;
                    inside_dwell_frames_ += 1;
                    recordSample(*tr, frame_w, frame_h);
                } else {
                    outside_confirm_streak_ = 0;
                    inside_dwell_frames_ += 1;
                    recordSample(*tr, frame_w, frame_h);
                }
            }

            if (outside_sample) {
                outside_confirm_streak_ += 1;
            }

            if (outside_confirm_streak_ >= cfg_.fsm_exit_outside_frames) {
                out.gesture = finishSession();
                out.lifecycle = InteractionLifecycle::HandLeave;
                out.traj_start_cx = session_.first_cx;
                out.traj_start_cy = session_.first_cy;
                out.traj_end_cx = session_.last_cx;
                out.traj_end_cy = session_.last_cy;
                const float dx = session_.deltaCx();
                const float dy = session_.deltaCy();

                (void)dx;
                (void)dy;
                state_ = InteractionFsmState::HandLeft;
                out.state_changed = true;
            }
            break;
        }
        case InteractionFsmState::HandLeft: {
            state_ = InteractionFsmState::Idle;
            active_track_id_ = -1;
            inside_confirm_streak_ = 0;
            outside_confirm_streak_ = 0;
            inside_dwell_frames_ = 0;
            session_ = {};
            out.state_changed = true;
            break;
        }
    }

    out.state = state_;
    out.inside_dwell_frames = inside_dwell_frames_;
    out.active_track_id = active_track_id_;
    return out;
}

}  // namespace fridge
