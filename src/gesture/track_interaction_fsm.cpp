#include "fridge/gesture/track_interaction_fsm.hpp"

#include "fridge/gesture/roi_geometry.hpp"
#include "fridge/vision/hand_box_filter.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>

namespace fridge {

namespace {

bool rknnFresh(const HandTrack& t, const AppConfig& cfg) {
    if (!cfg.fsm_require_rknn_confirm) {
        return true;
    }
    return t.rknn_missed == 0 &&
           (t.quality == TrackQuality::Detected || t.quality == TrackQuality::Tracked);
}

bool motionSupportsHand(const AppConfig& cfg, const HandFsmMotionContext& motion) {
    if (motion.roi_motion_score >= cfg.fsm_static_roi_motion_max) {
        return true;
    }
    return motion.active_box_motion >= cfg.fsm_static_box_motion_min;
}

bool isStaticLowMotion(const AppConfig& cfg, const HandFsmMotionContext& motion) {
    return motion.roi_motion_score < cfg.fsm_static_roi_motion_max &&
           motion.active_box_motion < cfg.fsm_static_box_motion_min;
}

}  // namespace

const HandTrack* findTrackById(const std::vector<HandTrack>& tracks, int track_id) {
    if (track_id < 0) {
        return nullptr;
    }
    for (const auto& t : tracks) {
        if (t.id == track_id) {
            return &t;
        }
    }
    return nullptr;
}

const HandTrack* resolveInteractionHand(const std::vector<HandTrack>& tracks, int frame_w,
                                        int frame_h, int active_track_id,
                                        const HandTrack* fallback, const AppConfig& cfg) {
    if (const HandTrack* fsm = findTrackById(tracks, active_track_id)) {
        return fsm;
    }
    if (const HandTrack* stable = pickStableTrack(tracks, frame_w, frame_h, cfg)) {
        return stable;
    }
    return fallback;
}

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
        if (cfg.fsm_require_rknn_confirm && t.rknn_missed > 0) {
            continue;
        }
        if (t.quality == TrackQuality::Predicted || t.quality == TrackQuality::Stale ||
            t.quality == TrackQuality::Lost) {
            continue;
        }
        const float ov = detectRoiOverlap(t.last.box, frame_w, frame_h, cfg);
        if (ov < cfg.detect_roi_overlap_min) {
            continue;
        }
        if (!handCenterInDetectRoi(t.last.box, frame_w, frame_h, cfg)) {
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
    if (fsmStateActive(fsm_state) && active_track_id >= 0) {
        for (const auto& t : tracks) {
            if (t.id != active_track_id) continue;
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
    hand_leaving_frames_ = 0;
    rknn_confirm_streak_ = 0;
    static_low_motion_streak_ = 0;
    saw_boundary_ = false;
    approach_ref_cy_ = 0.f;
    session_ = {};
}

void TrackInteractionFsm::beginSession(const HandTrack& track, int frame_w, int frame_h) {
    session_ = {};
    session_.track_id = track.id;
    session_.first_overlap = track.roi_overlap;
    session_.max_overlap = track.roi_overlap;
    session_.saw_boundary = saw_boundary_ || track.saw_boundary;
    if (frame_w > 0 && frame_h > 0) {
        const Rect2f box = track.has_smoothed_box ? track.smoothed_box : track.last.box;
        const float cx = box.centerX() / static_cast<float>(frame_w);
        const float cy = box.centerY() / static_cast<float>(frame_h);
        session_.lockOrigin(cx, cy);
        session_.last_cx = cx;
        session_.last_cy = cy;
        session_.max_inside_overlap =
            insideRoiOverlap(box, frame_w, frame_h, cfg_);
    }
    if (track.saw_boundary) {
        session_.saw_boundary = true;
    }
}

void TrackInteractionFsm::recordApproachSample(const HandTrack& track, int frame_w, int frame_h) {
    if (frame_w <= 0 || frame_h <= 0) {
        return;
    }
    const Rect2f box = track.has_smoothed_box ? track.smoothed_box : track.last.box;
    const float cx = box.centerX() / static_cast<float>(frame_w);
    const float cy = box.centerY() / static_cast<float>(frame_h);
    session_.pushApproachSample(cx, cy);
    updateTrajectorySample(track, frame_w, frame_h);
}

void TrackInteractionFsm::updateTrajectorySample(const HandTrack& track, int frame_w,
                                                 int frame_h) {
    if (frame_w <= 0 || frame_h <= 0) {
        return;
    }
    const Rect2f box = track.has_smoothed_box ? track.smoothed_box : track.last.box;
    const float cx = box.centerX() / static_cast<float>(frame_w);
    const float cy = box.centerY() / static_cast<float>(frame_h);
    session_.last_cx = cx;
    session_.last_cy = cy;
    session_.max_overlap = std::max(session_.max_overlap, track.roi_overlap);
    session_.max_inside_overlap =
        std::max(session_.max_inside_overlap, insideRoiOverlap(box, frame_w, frame_h, cfg_));
    if (track.saw_boundary) {
        session_.saw_boundary = true;
    }
    session_.inside_dwell_frames = inside_dwell_frames_;
}

void TrackInteractionFsm::recordSample(const HandTrack& track, int frame_w, int frame_h) {
    updateTrajectorySample(track, frame_w, frame_h);
}

GestureResult TrackInteractionFsm::finishSession() {
    session_.inside_dwell_frames = inside_dwell_frames_;
    return recognizer_.classifyLeave(session_);
}

TrackInteractionUpdate TrackInteractionFsm::update(const std::vector<HandTrack>& tracks,
                                                   int frame_w, int frame_h,
                                                   const HandFsmMotionContext& motion) {
    TrackInteractionUpdate out;
    out.prev_state = state_;
    out.state = state_;
    out.inside_dwell_frames = inside_dwell_frames_;
    out.active_track_id = active_track_id_;

    const HandTrack* stable = pickStableTrack(tracks, frame_w, frame_h, cfg_);
    const HandTrack* tr = pickFsmTrack(tracks, stable, state_, active_track_id_, cfg_);

    auto trackBox = [](const HandTrack& t) -> Rect2f {
        return t.has_smoothed_box ? t.smoothed_box : t.last.box;
    };

    auto insideOverlapOf = [&](const HandTrack& t) {
        return insideRoiOverlap(trackBox(t), frame_w, frame_h, cfg_);
    };

    auto spatialZoneOf = [&](const HandTrack& t) {
        return classifyHandZone(trackBox(t), frame_w, frame_h, cfg_);
    };

    auto goodTrack = [&](const HandTrack& t) -> bool {
        if (t.quality == TrackQuality::Lost || t.quality == TrackQuality::Stale) return false;
        if (t.rknn_missed > cfg_.rknn_state_limit) return false;
        if (t.missed_frames > cfg_.track_stable_max_miss) return false;
        return true;
    };

    auto enterCandidateOk = [&](const HandTrack& t) -> bool {
        if (!goodTrack(t)) {
            return false;
        }
        if (!rknnFresh(t, cfg_)) {
            return false;
        }
        return motionSupportsHand(cfg_, motion);
    };

    switch (state_) {
        // ----- Idle: watch for hand approaching ROI -----
        case InteractionFsmState::Idle: {
            inside_confirm_streak_ = 0;
            rknn_confirm_streak_ = 0;
            static_low_motion_streak_ = 0;
            saw_boundary_ = false;
            if (!stable) break;

            const HandZone zone = spatialZoneOf(*stable);
            if (zone == HandZone::Boundary && enterCandidateOk(*stable)) {
                state_ = InteractionFsmState::HandApproach;
                active_track_id_ = stable->id;
                inside_confirm_streak_ = 1;
                rknn_confirm_streak_ = 1;
                inside_dwell_frames_ = 0;
                outside_confirm_streak_ = 0;
                static_low_motion_streak_ = 0;
                saw_boundary_ = true;
                approach_ref_cy_ = trackBox(*stable).centerY() / static_cast<float>(frame_h);
                beginSession(*stable, frame_w, frame_h);
                out.fsm_hand_box = trackBox(*stable);
                out.has_fsm_hand_box = true;
                out.state_changed = true;
            }
            break;
        }

        // ----- HandApproach: accumulating enter-streak before confirming -----
        case InteractionFsmState::HandApproach: {
            bool still_approaching = false;
            bool ready_to_enter = false;
            if (tr && tr->id == active_track_id_ && enterCandidateOk(*tr)) {
                const Rect2f b = trackBox(*tr);
                const HandZone zone = classifyHandZone(b, frame_w, frame_h, cfg_);
                const float inside_ov = insideRoiOverlap(b, frame_w, frame_h, cfg_);
                if (zone == HandZone::Boundary || tr->saw_boundary) {
                    saw_boundary_ = true;
                }
                if (zone == HandZone::Boundary) {
                    still_approaching = true;
                    approach_ref_cy_ = b.centerY() / static_cast<float>(frame_h);
                    inside_confirm_streak_ += 1;
                    rknn_confirm_streak_ += 1;
                    outside_confirm_streak_ = 0;
                    static_low_motion_streak_ = 0;
                    recordApproachSample(*tr, frame_w, frame_h);
                    out.fsm_hand_box = b;
                    out.has_fsm_hand_box = true;
                } else if (zone == HandZone::Inside && saw_boundary_ &&
                           inside_ov >= cfg_.roi_inside_overlap &&
                           handMovedInward(*tr, cfg_, approach_ref_cy_)) {
                    still_approaching = true;
                    ready_to_enter = true;
                    inside_confirm_streak_ += 1;
                    rknn_confirm_streak_ += 1;
                    outside_confirm_streak_ = 0;
                    inside_dwell_frames_ += 1;
                    static_low_motion_streak_ = 0;
                    recordSample(*tr, frame_w, frame_h);
                    out.fsm_hand_box = b;
                    out.has_fsm_hand_box = true;
                }
            }

            if (!still_approaching) {
                outside_confirm_streak_ += 1;
                rknn_confirm_streak_ = 0;
            }

            const int need_rknn = std::max(1, cfg_.fsm_enter_min_rknn_hits);
            if (ready_to_enter && inside_confirm_streak_ >= cfg_.fsm_enter_inside_frames &&
                rknn_confirm_streak_ >= need_rknn) {
                state_ = InteractionFsmState::HandInsideTracking;
                out.lifecycle = InteractionLifecycle::HandEnter;
                out.state_changed = true;
                static_low_motion_streak_ = 0;
                break;
            }
            if (outside_confirm_streak_ >= cfg_.fsm_exit_outside_frames) {
                state_ = InteractionFsmState::Idle;
                active_track_id_ = -1;
                inside_confirm_streak_ = 0;
                rknn_confirm_streak_ = 0;
                inside_dwell_frames_ = 0;
                static_low_motion_streak_ = 0;
                saw_boundary_ = false;
                approach_ref_cy_ = 0.f;
                session_ = {};
                out.state_changed = true;
                out.has_fsm_hand_box = false;
            }
            break;
        }

        // ----- HandInsideTracking: hand stably inside, recording samples -----
        case InteractionFsmState::HandInsideTracking: {
            bool outside_sample = false;
            if (!tr || tr->id != active_track_id_) {
                outside_sample = true;
            } else {
                const Rect2f b = trackBox(*tr);
                const float inside_ov = insideOverlapOf(*tr);
                const HandZone zone = spatialZoneOf(*tr);
                out.fsm_hand_box = b;
                out.has_fsm_hand_box = true;
                if (!goodTrack(*tr)) {
                    outside_sample = true;
                } else if (zone != HandZone::Inside || inside_ov < cfg_.roi_inside_overlap) {
                    outside_sample = true;
                } else if (isStaticLowMotion(cfg_, motion)) {
                    static_low_motion_streak_ += 1;
                    const int limit = std::max(1, cfg_.fsm_static_low_motion_frames);
                    const int fast_limit =
                        std::max(1, std::max(limit / 2, cfg_.fsm_static_exit_rknn_miss));
                    if (static_low_motion_streak_ >= limit ||
                        (tr->rknn_missed >= cfg_.fsm_static_exit_rknn_miss &&
                         static_low_motion_streak_ >= fast_limit)) {
                        outside_sample = true;
                    }
                } else {
                    outside_confirm_streak_ = 0;
                    static_low_motion_streak_ = 0;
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
                state_ = InteractionFsmState::HandLeaving;
                hand_leaving_frames_ = 0;
                outside_confirm_streak_ = 0;
                out.state_changed = true;
            }
            break;
        }

        // ----- HandLeaving: auto-advance after time-based window for leave samples -----
        case InteractionFsmState::HandLeaving:
            hand_leaving_frames_ += 1;
            {
                const int leave_timeout_frames =
                    std::max(15, static_cast<int>(cfg_.hand_held_leave_tail_ms) / 33 +
                                    cfg_.fsm_exit_outside_frames);
                if (hand_leaving_frames_ >= leave_timeout_frames) {
                    state_ = InteractionFsmState::AwaitAfterSnapshot;
                    out.state_changed = true;
                }
            }
            break;

        // ----- Post-processing states: auto-advance on update -----
        case InteractionFsmState::AwaitAfterSnapshot:
            state_ = InteractionFsmState::AwaitClosedConfirm;
            out.state_changed = true;
            break;
        case InteractionFsmState::AwaitClosedConfirm:
            state_ = InteractionFsmState::Done;
            out.state_changed = true;
            break;
        case InteractionFsmState::Done:
            state_ = InteractionFsmState::Idle;
            active_track_id_ = -1;
            inside_confirm_streak_ = 0;
            outside_confirm_streak_ = 0;
            inside_dwell_frames_ = 0;
            hand_leaving_frames_ = 0;
            session_ = {};
            out.state_changed = true;
            break;
    }

    out.state = state_;
    out.inside_dwell_frames = inside_dwell_frames_;
    out.active_track_id = active_track_id_;
    return out;
}

TrackInteractionUpdate TrackInteractionFsm::forceFinalizeOnDoorClose(int frame_w, int frame_h) {
    TrackInteractionUpdate out;
    out.prev_state = state_;
    out.state = state_;
    out.inside_dwell_frames = inside_dwell_frames_;
    out.active_track_id = active_track_id_;

    auto clearSession = [&]() {
        inside_confirm_streak_ = 0;
        outside_confirm_streak_ = 0;
        inside_dwell_frames_ = 0;
        hand_leaving_frames_ = 0;
        rknn_confirm_streak_ = 0;
        static_low_motion_streak_ = 0;
        saw_boundary_ = false;
        approach_ref_cy_ = 0.f;
        active_track_id_ = -1;
        session_ = {};
        state_ = InteractionFsmState::Idle;
    };

    switch (state_) {
        case InteractionFsmState::HandInsideTracking: {
            out.gesture = finishSession();
            out.lifecycle = InteractionLifecycle::HandLeave;
            out.traj_start_cx = session_.first_cx;
            out.traj_start_cy = session_.first_cy;
            out.traj_end_cx = session_.last_cx;
            out.traj_end_cy = session_.last_cy;
            if (session_.last_cx > 0.f || session_.last_cy > 0.f) {
                out.fsm_hand_box = Rect2f{session_.last_cx * static_cast<float>(frame_w),
                                          session_.last_cy * static_cast<float>(frame_h),
                                          session_.last_cx * static_cast<float>(frame_w) + 1.f,
                                          session_.last_cy * static_cast<float>(frame_h) + 1.f};
                out.has_fsm_hand_box = frame_w > 0 && frame_h > 0;
            }
            clearSession();
            out.state_changed = true;
            break;
        }
        case InteractionFsmState::HandApproach:
            out.door_close_abort = true;
            clearSession();
            out.state_changed = true;
            break;
        case InteractionFsmState::HandLeaving:
        case InteractionFsmState::AwaitAfterSnapshot:
        case InteractionFsmState::AwaitClosedConfirm:
        case InteractionFsmState::Done:
            clearSession();
            out.state_changed = true;
            break;
        default:
            break;
    }

    out.state = state_;
    out.inside_dwell_frames = inside_dwell_frames_;
    out.active_track_id = active_track_id_;
    return out;
}

}  // namespace fridge
