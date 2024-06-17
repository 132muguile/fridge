#include "fridge/event/event_log.hpp"

#include "fridge/session/interaction_types.hpp"
#include "fridge/session/object_interaction_tracker.hpp"

#include <fstream>
#include <sstream>

namespace fridge {

namespace {

void appendBoxArray(std::ostringstream& os, const Rect2f& b) {
    os << "[" << b.x1 << "," << b.y1 << "," << b.x2 << "," << b.y2 << "]";
}

void appendItemsArray(std::ostringstream& os, const std::vector<ItemDetection>& items) {
    os << "[";
    for (size_t i = 0; i < items.size(); ++i) {
        if (i > 0) {
            os << ",";
        }
        const auto& it = items[i];
        os << "{\"class\":\"" << it.class_name << "\",\"score\":" << it.score << ",\"box\":";
        appendBoxArray(os, it.box);
        os << ",\"track_id\":-1}";
    }
    os << "]";
}

void appendDeltaArray(std::ostringstream& os, const std::vector<ItemCountDelta>& deltas) {
    os << "[";
    for (size_t i = 0; i < deltas.size(); ++i) {
        if (i > 0) {
            os << ",";
        }
        os << "{\"class\":\"" << deltas[i].class_name << "\",\"delta\":" << deltas[i].delta << "}";
    }
    os << "]";
}

}  // namespace

std::string fridgeEventToJsonl(const FridgeEvent& e) {
    std::ostringstream os;
    os << "{\"ts\":" << e.timestamp_ms << ",\"session_id\":" << e.session_id << ",\"type\":\""
       << fridgeEventTypeName(e.type) << "\"";
    if (e.gesture != GestureType::None) {
        os << ",\"gesture\":\"" << gestureTypeName(e.gesture) << "\"";
    }
    os << ",\"track_id\":" << e.track_id << ",\"confidence\":" << e.confidence;
    if (!e.reason.empty()) {
        os << ",\"reason\":\"" << e.reason << "\"";
    }
    os << "}";
    return os.str();
}

std::string sessionEventToJsonl(const SessionEvent& e) {
    std::ostringstream os;
    os << "{\"ts\":" << e.timestamp_ms << ",\"session_id\":" << e.session_id << ",\"type\":\""
       << sessionEventTypeName(e.type) << "\",\"reason\":\"" << e.reason << "\"}";
    return os.str();
}

std::string itemSnapshotToJsonl(int session_id, int64_t ts_ms, const char* tag,
                                const std::vector<ItemDetection>& items) {
    std::ostringstream os;
    os << "{\"ts\":" << ts_ms << ",\"session_id\":" << session_id << ",\"type\":\"item_snapshot\""
       << ",\"tag\":\"" << tag << "\",\"items\":";
    appendItemsArray(os, items);
    os << "}";
    return os.str();
}

std::string interactionRecordToJsonl(const InteractionRecord& r) {
    std::ostringstream os;
    os << "{\"session_id\":" << r.session_id << ",\"ts\":" << r.timestamp_ms
       << ",\"active_hand_id\":" << r.active_hand_id;
    if (r.candidate) {
        os << ",\"candidate\":{\"type\":\"" << fridgeEventTypeName(r.candidate->type)
           << "\",\"track_id\":" << r.candidate->track_id << ",\"gesture\":\""
           << gestureTypeName(r.candidate->gesture) << "\",\"confidence\":"
           << r.candidate->confidence << "}";
    }
    os << ",\"before_items\":";
    appendItemsArray(os, r.before_items);
    os << ",\"after_items\":";
    appendItemsArray(os, r.after_items);
    os << ",\"item_delta\":";
    appendDeltaArray(os, r.item_delta);

    os << ",\"hand_held_scores\":{"
       << "\"enter\":[";
    for (size_t i = 0; i < r.hand_held_enter_samples.size(); ++i) {
        if (i > 0) os << ",";
        const auto& s = r.hand_held_enter_samples[i];
        os << "{\"holding\":" << (s.holding ? "true" : "false")
           << ",\"cls\":\"" << s.dominant_class << "\""
           << ",\"det_score\":" << s.best_score
           << ",\"overlap\":" << s.overlap_score
           << ",\"distance\":" << s.distance_score
           << ",\"temporal\":" << s.temporal_near_hand_score
           << ",\"motion\":" << s.same_motion_score
           << ",\"persistence\":" << s.object_persistence_score
           << ",\"held\":" << s.held_score
           << ",\"contact\":" << s.contact_score
           << ",\"occluded\":" << (s.occlusion_flag ? "true" : "false")
           << "}";
    }
    os << "],\"leave\":[";
    for (size_t i = 0; i < r.hand_held_leave_samples.size(); ++i) {
        if (i > 0) os << ",";
        const auto& s = r.hand_held_leave_samples[i];
        os << "{\"holding\":" << (s.holding ? "true" : "false")
           << ",\"cls\":\"" << s.dominant_class << "\""
           << ",\"det_score\":" << s.best_score
           << ",\"overlap\":" << s.overlap_score
           << ",\"distance\":" << s.distance_score
           << ",\"temporal\":" << s.temporal_near_hand_score
           << ",\"motion\":" << s.same_motion_score
           << ",\"persistence\":" << s.object_persistence_score
           << ",\"held\":" << s.held_score
           << ",\"contact\":" << s.contact_score
           << ",\"occluded\":" << (s.occlusion_flag ? "true" : "false")
           << "}";
    }
    os << "}";

    if (r.hand_held) {
        const auto& h = *r.hand_held;
        os << ",\"hand_held\":{\"enter_valid\":" << (h.enter_valid ? "true" : "false")
           << ",\"leave_valid\":" << (h.leave_valid ? "true" : "false")
           << ",\"holding_on_enter\":" << (h.holding_on_enter ? "true" : "false")
           << ",\"holding_on_leave\":" << (h.holding_on_leave ? "true" : "false")
           << ",\"class_on_enter\":\"" << h.class_on_enter << "\""
           << ",\"class_on_leave\":\"" << h.class_on_leave << "\""
           << ",\"enter_samples\":" << h.enter_sample_count
           << ",\"leave_samples\":" << h.leave_sample_count << "}";
    }
    if (r.object_trajectory) {
        const auto& t = *r.object_trajectory;
        os << ",\"object_track\":{\"valid\":" << (t.valid ? "true" : "false")
           << ",\"action\":\"" << objectTrajectoryActionName(t.action) << "\""
           << ",\"id\":" << t.track_id
           << ",\"class\":\"" << t.class_name << "\""
           << ",\"hand_track_id\":" << t.hand_track_id
           << ",\"first_zone\":\"" << itemZoneName(t.first_zone) << "\""
           << ",\"last_zone\":\"" << itemZoneName(t.last_zone) << "\""
           << ",\"confidence\":" << t.confidence
           << ",\"hits\":" << t.hit_count
           << ",\"low_hits\":" << t.low_score_hits
           << ",\"near_hand_count\":" << t.near_hand_count
           << ",\"near_hand_streak\":" << t.near_hand_streak
           << ",\"boundary_cross\":" << t.boundary_cross_count
           << ",\"occluded_streak\":" << t.occluded_streak
           << ",\"motion_vx\":" << t.motion_vx
           << ",\"motion_vy\":" << t.motion_vy
           << ",\"same_motion_score\":" << t.same_motion_score
           << "}";
    }

    os << ",\"fusion_scores\":{\"put\":" << r.fusion_put_score
       << ",\"take\":" << r.fusion_take_score << "}";

    if (r.confirmed) {
        os << ",\"confirmed_event\":{\"type\":\"" << fridgeEventTypeName(r.confirmed->type)
           << "\",\"class\":\"" << r.confirmed->class_name << "\",\"quantity\":"
           << r.confirmed->quantity << ",\"confidence\":" << r.confirmed->confidence << "}";
    }
    os << ",\"inventory_delta\":";
    appendDeltaArray(os, r.inventory_delta);
    os << "}";
    return os.str();
}

void appendJsonlLine(const std::string& path, const std::string& line) {
    if (path.empty() || line.empty()) {
        return;
    }
    std::ofstream out(path, std::ios::app);
    if (out) {
        out << line << "\n";
    }
}

}  // namespace fridge
