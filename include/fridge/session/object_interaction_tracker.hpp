#pragma once

#include "fridge/core/config.hpp"
#include "fridge/core/types.hpp"
#include "fridge/session/session_types.hpp"

#include <string>
#include <vector>

namespace fridge {

enum class ItemZone {
    Unknown = 0,
    Outside,
    DoorBoundary,
    ShelfInside,
    NearHandOutside,
    NearHandInside,
    OccludedNearHand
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
    int hand_track_id = -1;
    ItemZone first_zone = ItemZone::Unknown;
    ItemZone last_zone = ItemZone::Unknown;
    int hit_count = 0;
    int near_hand_count = 0;
    int near_hand_streak = 0;
    int boundary_cross_count = 0;
    float same_motion_score = 0.f;
    float motion_vx = 0.f;
    float motion_vy = 0.f;
    int low_score_hits = 0;
    int occluded_streak = 0;
};

/** Lightweight tracking-by-detection during a hand session (AICAS-style min-hit filter). */
class ObjectInteractionTracker {
public:
    explicit ObjectInteractionTracker(const AppConfig& cfg);

    void reset();
    void update(const std::vector<ItemDetection>& items, const Rect2f& hand_box, int hand_track_id,
                int frame_w, int frame_h);
    ObjectTrajectoryEvidence summarize() const;
    int maxNearHandStreak() const;

private:
    struct Track {
        int id = -1;
        int hand_track_id = -1;
        ItemDetection det;
        Rect2f predicted_box;
        bool has_predicted_box = false;
        int hits = 0;
        int misses = 0;
        int low_score_hits = 0;
        ItemZone first_zone = ItemZone::Unknown;
        ItemZone last_zone = ItemZone::Unknown;
        float first_cx = 0.f;
        float first_cy = 0.f;
        float last_cx = 0.f;
        float last_cy = 0.f;
        float vx = 0.f;
        float vy = 0.f;
        int near_hand_count = 0;
        int near_hand_streak = 0;
        int occluded_streak = 0;
        int boundary_cross_count = 0;
        int lost_after_near_hand = 0;
        int same_motion_hits = 0;
        bool has_center = false;
    };

    ItemZone classifyZone(const Rect2f& item_box, const Rect2f& hand_box, int frame_w,
                          int frame_h) const;
    void pruneTracks();
    Rect2f predictBox(const Track& t) const;
    float compoundMatchScore(const Track& t, const ItemDetection& det, const Rect2f& hand_box,
                             int frame_w, int frame_h) const;

    AppConfig cfg_;
    std::vector<Track> tracks_;
    int next_id_ = 1;
    Rect2f last_hand_box_{};
    bool has_hand_box_ = false;
    float last_hand_cx_ = 0.f;
    float last_hand_cy_ = 0.f;
    bool has_hand_center_ = false;
    float hand_vx_ = 0.f;
    float hand_vy_ = 0.f;
    int bound_hand_track_id_ = -1;
};

const char* itemZoneName(ItemZone z);
const char* objectTrajectoryActionName(ObjectTrajectoryAction a);

}  // namespace fridge
