#pragma once

#include <cstdint>
#include <vector>

#include "fridge/core/config.hpp"
#include "fridge/core/types.hpp"
#include "fridge/gesture/gesture_recognizer.hpp"
#include "fridge/gesture/hand_tracker.hpp"

namespace fridge {

/** Per-frame motion context for static false-positive rejection (cups, background). */
struct HandFsmMotionContext {
    float roi_motion_score = 0.f;
    float active_box_motion = 0.f;
};

const HandTrack* pickStableTrack(const std::vector<HandTrack>& tracks, int frame_w, int frame_h,
                                 const AppConfig& cfg);

/** True when FSM actively tracks a hand (approach | inside | leaving). */
inline bool fsmStateActive(InteractionFsmState s) {
    return s == InteractionFsmState::HandApproach ||
           s == InteractionFsmState::HandInsideTracking ||
           s == InteractionFsmState::HandLeaving;
}

/** FSM active track, else stable ROI track, else fallback (e.g. HUD primary). */
const HandTrack* resolveInteractionHand(const std::vector<HandTrack>& tracks, int frame_w,
                                        int frame_h, int active_track_id,
                                        const HandTrack* fallback, const AppConfig& cfg);

struct TrackInteractionUpdate {
    InteractionFsmState state = InteractionFsmState::Idle;
    InteractionFsmState prev_state = InteractionFsmState::Idle;
    bool state_changed = false;
    InteractionLifecycle lifecycle = InteractionLifecycle::None;
    GestureResult gesture;
    int inside_dwell_frames = 0;
    int active_track_id = -1;
    float traj_start_cx = 0.f;
    float traj_start_cy = 0.f;
    float traj_end_cx = 0.f;
    float traj_end_cy = 0.f;
    Rect2f fsm_hand_box;
    bool has_fsm_hand_box = false;
    /** Door closed during HandApproach — no hand_leave, caller may log interference. */
    bool door_close_abort = false;
};

const HandTrack* pickFsmTrack(const std::vector<HandTrack>& tracks, const HandTrack* stable,
                            InteractionFsmState fsm_state, int active_track_id,
                            const AppConfig& cfg);

class TrackInteractionFsm {
public:
    explicit TrackInteractionFsm(const AppConfig& cfg, const GestureRecognizer& recognizer);

    TrackInteractionUpdate update(const std::vector<HandTrack>& tracks, int frame_w, int frame_h,
                                  const HandFsmMotionContext& motion = {});

    void reset();
    /** Force end active hand session when door closes (before global reset). */
    TrackInteractionUpdate forceFinalizeOnDoorClose(int frame_w, int frame_h);
    InteractionFsmState state() const { return state_; }
    int activeTrackId() const { return active_track_id_; }
    int insideDwellFrames() const { return inside_dwell_frames_; }

private:
    void beginSession(const HandTrack& track, int frame_w, int frame_h);
    void recordSample(const HandTrack& track, int frame_w, int frame_h);
    void recordApproachSample(const HandTrack& track, int frame_w, int frame_h);
    void updateTrajectorySample(const HandTrack& track, int frame_w, int frame_h);
    GestureResult finishSession();

    AppConfig cfg_;
    const GestureRecognizer& recognizer_;
    InteractionFsmState state_ = InteractionFsmState::Idle;
    int inside_confirm_streak_ = 0;
    int outside_confirm_streak_ = 0;
    int inside_dwell_frames_ = 0;
    int active_track_id_ = -1;
    int hand_leaving_frames_ = 0;
    int rknn_confirm_streak_ = 0;
    int static_low_motion_streak_ = 0;
    bool saw_boundary_ = false;
    float approach_ref_cy_ = 0.f;
    TrackLeaveSession session_;
};

}  // namespace fridge
