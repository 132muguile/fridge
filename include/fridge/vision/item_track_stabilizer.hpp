#pragma once

#include "fridge/core/config.hpp"
#include "fridge/session/session_types.hpp"

#include <vector>

namespace fridge {

/** IOU-track + EMA box smoothing; hold tracks across missed frames. */
class ItemTrackStabilizer {
public:
    void reset();
    std::vector<ItemDetection> update(const std::vector<ItemDetection>& raw, const AppConfig& cfg);

private:
    struct Track {
        ItemDetection det;
        int hits = 0;
        int misses = 0;
    };

    std::vector<Track> tracks_;
};

}  // namespace fridge
