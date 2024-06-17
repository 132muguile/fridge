#pragma once

#include "fridge/core/config.hpp"
#include "fridge/core/types.hpp"

namespace fridge {

struct TrackLeaveSession {
    int track_id = -1;
    int inside_dwell_frames = 0;
    float first_overlap = 0.f;
    float max_overlap = 0.f;
    float max_inside_overlap = 0.f;
    bool saw_boundary = false;
    float first_cx = 0.f;
    float first_cy = 0.f;
    float last_cx = 0.f;
    float last_cy = 0.f;

    float deltaCx() const { return last_cx - first_cx; }
    float deltaCy() const { return last_cy - first_cy; }
};

class GestureRecognizer {
public:
    explicit GestureRecognizer(const AppConfig& cfg);

    GestureResult classifyLeave(const TrackLeaveSession& session) const;

private:
    AppConfig cfg_;
};

}  // namespace fridge
