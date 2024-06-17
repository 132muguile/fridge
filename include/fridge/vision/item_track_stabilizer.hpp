#pragma once

#include "fridge/core/config.hpp"
#include "fridge/core/types.hpp"
#include "fridge/session/session_types.hpp"

#include <vector>

namespace fridge {

/** IOU-track + EMA smoothing with ByteTrack/Hungarian association. */
class ItemTrackStabilizer {
public:
    void reset();
    std::vector<ItemDetection> update(const std::vector<ItemDetection>& raw, const AppConfig& cfg);

private:
    struct Track {
        ItemDetection det;
        int hits = 0;
        int misses = 0;
        float last_cx = 0.f;
        float last_cy = 0.f;
        float vx = 0.f;
        float vy = 0.f;
        bool has_center = false;
    };

    Rect2f predictBox(const Track& t) const;
    float matchScore(const Track& t, const ItemDetection& det, int frame_w, int frame_h) const;

    std::vector<Track> tracks_;
    int frame_w_ = 0;
    int frame_h_ = 0;
};

}  // namespace fridge
