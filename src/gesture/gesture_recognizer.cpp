#include "fridge/gesture/gesture_recognizer.hpp"

#include <algorithm>
#include <cmath>

namespace fridge {

GestureRecognizer::GestureRecognizer(const AppConfig& cfg) : cfg_(cfg) {}

GestureResult GestureRecognizer::classifyLeave(const TrackLeaveSession& session) const {
    GestureResult out;
    out.track_id = session.track_id;

    if (session.inside_dwell_frames < cfg_.fsm_dwell_inside_frames) {
        return out;
    }

    const float dx = session.last_cx - session.trajOriginCx();
    float dy = session.last_cy - session.trajOriginCy();
    if (cfg_.invert_y_axis) {
        dy = -dy;
    }

    const float abs_dx = std::abs(dx);
    const float abs_dy = std::abs(dy);
    const float motion = std::max(abs_dx, abs_dy);

    if (motion < 0.02f) {
        out.type = GestureType::Organize;
        out.confidence = 0.55f;
        return out;
    }

    if (abs_dx > abs_dy * 1.15f && abs_dx >= 0.06f) {
        out.type = GestureType::Organize;
        out.confidence = std::min(1.f, 0.55f + abs_dx);
        return out;
    }

    const bool entered_from_outside = session.saw_boundary &&
                                      session.max_inside_overlap >= cfg_.roi_inside_overlap;
    const bool stayed_inside = session.max_inside_overlap >= cfg_.roi_inside_overlap;

    if (entered_from_outside && dy > 0.04f) {
        out.type = GestureType::PutIn;
        out.confidence = std::min(1.f, 0.6f + static_cast<float>(session.inside_dwell_frames) * 0.03f);
        return out;
    }

    if (stayed_inside && dy < -0.04f) {
        out.type = GestureType::TakeOut;
        out.confidence = std::min(1.f, 0.65f + static_cast<float>(session.inside_dwell_frames) * 0.02f);
        return out;
    }

    if (stayed_inside) {
        // Ambiguous vertical direction — never default to take_out; fusion uses item_delta.
        if (!entered_from_outside || motion < 0.05f || abs_dy < 0.04f) {
            out.type = GestureType::Organize;
            out.confidence = 0.55f;
        } else {
            out.type = GestureType::PassThrough;
            out.confidence = 0.55f;
        }
        return out;
    }

    out.type = GestureType::PassThrough;
    out.confidence = 0.6f;
    return out;
}

}  // namespace fridge
