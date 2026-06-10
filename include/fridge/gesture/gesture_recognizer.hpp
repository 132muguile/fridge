#pragma once

#include "fridge/core/config.hpp"
#include "fridge/core/types.hpp"

namespace fridge {

struct TrackLeaveSession {
    static constexpr int kMaxApproachSamples = 32;

    int track_id = -1;
    int inside_dwell_frames = 0;
    float first_overlap = 0.f;
    float max_overlap = 0.f;
    float max_inside_overlap = 0.f;
    bool saw_boundary = false;
    /** Locked at boundary contact; never overwritten after beginSession. */
    float first_cx = 0.f;
    float first_cy = 0.f;
    float last_cx = 0.f;
    float last_cy = 0.f;
    bool origin_locked = false;
    int approach_sample_count = 0;
    float approach_sum_cx = 0.f;
    float approach_sum_cy = 0.f;

    void lockOrigin(float cx, float cy) {
        if (origin_locked) {
            return;
        }
        first_cx = cx;
        first_cy = cy;
        origin_locked = true;
        pushApproachSample(cx, cy);
    }

    void pushApproachSample(float cx, float cy) {
        if (approach_sample_count >= kMaxApproachSamples) {
            return;
        }
        approach_sum_cx += cx;
        approach_sum_cy += cy;
        ++approach_sample_count;
    }

    float trajOriginCx() const {
        if (approach_sample_count > 0) {
            return approach_sum_cx / static_cast<float>(approach_sample_count);
        }
        return first_cx;
    }

    float trajOriginCy() const {
        if (approach_sample_count > 0) {
            return approach_sum_cy / static_cast<float>(approach_sample_count);
        }
        return first_cy;
    }

    float deltaCx() const { return last_cx - trajOriginCx(); }
    float deltaCy() const { return last_cy - trajOriginCy(); }
};

class GestureRecognizer {
public:
    explicit GestureRecognizer(const AppConfig& cfg);

    GestureResult classifyLeave(const TrackLeaveSession& session) const;

private:
    AppConfig cfg_;
};

}  // namespace fridge
