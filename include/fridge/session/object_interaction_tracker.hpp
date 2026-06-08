#pragma once

#include "fridge/core/config.hpp"
#include "fridge/core/types.hpp"
#include "fridge/session/session_types.hpp"

#include <string>
#include <vector>

namespace fridge {

enum class ItemZone {
    Unknown = 0,
    OutsideRoi,
    InsideRoi,
    NearHand
};

enum class ObjectTrajectoryAction {
    Unknown = 0,
    None,
    PutIn,
    TakeOut,
    Ambiguous
};

/** Best-effort object track summary for one hand interaction. */
struct ObjectTrajectoryEvidence {
    bool valid = false;
    ObjectTrajectoryAction action = ObjectTrajectoryAction::Unknown;
    std::string class_name;
    float confidence = 0.f;
    int track_id = -1;
    ItemZone first_zone = ItemZone::Unknown;
    ItemZone last_zone = ItemZone::Unknown;
    int hit_count = 0;
    int near_hand_count = 0;
};

/** Lightweight tracking-by-detection during a hand session (AICAS-style min-hit filter). */
class ObjectInteractionTracker {
public:
    explicit ObjectInteractionTracker(const AppConfig& cfg);

    void reset();
    void update(const std::vector<ItemDetection>& items, const Rect2f& hand_box, int frame_w,
                int frame_h);
    ObjectTrajectoryEvidence summarize() const;

private:
    struct Track {
        int id = -1;
        ItemDetection det;
        int hits = 0;
        int misses = 0;
        ItemZone first_zone = ItemZone::Unknown;
        ItemZone last_zone = ItemZone::Unknown;
        int near_hand_count = 0;
        int moving_with_hand_count = 0;
    };

    ItemZone classifyZone(const Rect2f& item_box, const Rect2f& hand_box, int frame_w,
                          int frame_h) const;
    void pruneTracks();

    AppConfig cfg_;
    std::vector<Track> tracks_;
    int next_id_ = 1;
    Rect2f last_hand_box_{};
    bool has_hand_box_ = false;
};

const char* itemZoneName(ItemZone z);
const char* objectTrajectoryActionName(ObjectTrajectoryAction a);

}  // namespace fridge
