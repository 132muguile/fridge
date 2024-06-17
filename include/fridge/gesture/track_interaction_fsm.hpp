#pragma once

#include <cstdint>
#include <vector>

#include "fridge/core/config.hpp"
#include "fridge/core/types.hpp"
#include "fridge/gesture/gesture_recognizer.hpp"
#include "fridge/gesture/hand_tracker.hpp"

namespace fridge {

const HandTrack* pickStableTrack(const std::vector<HandTrack>& tracks, int frame_w, int frame_h,
                               const AppConfig& cfg);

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
};

const HandTrack* pickFsmTrack(const std::vector<HandTrack>& tracks, const HandTrack* stable,
                            InteractionFsmState fsm_state, int active_track_id,
                            const AppConfig& cfg);

class TrackInteractionFsm {
public:
    explicit TrackInteractionFsm(const AppConfig& cfg, const GestureRecognizer& recognizer);

    TrackInteractionUpdate update(const std::vector<HandTrack>& tracks, int frame_w, int frame_h);

    void reset();
    InteractionFsmState state() const { return state_; }
    int insideDwellFrames() const { return inside_dwell_frames_; }

private:
    void beginSession(const HandTrack& track, int frame_w, int frame_h);
    void recordSample(const HandTrack& track, int frame_w, int frame_h);
    GestureResult finishSession();

    AppConfig cfg_;
    const GestureRecognizer& recognizer_;
    InteractionFsmState state_ = InteractionFsmState::Idle;
    int inside_confirm_streak_ = 0;
    int outside_confirm_streak_ = 0;
    int inside_dwell_frames_ = 0;
    int active_track_id_ = -1;
    TrackLeaveSession session_;
};

}  // namespace fridge
