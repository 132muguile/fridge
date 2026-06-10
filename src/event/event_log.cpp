#include "fridge/event/event_log.hpp"

#include "fridge/session/baseline_trust.hpp"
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

void appendBaselineMeta(std::ostringstream& os, const char* key, const BaselineMeta& m) {
    os << ",\"" << key << "\":{\"observed\":" << (m.observed ? "true" : "false")
       << ",\"stable\":" << (m.stable ? "true" : "false") << ",\"inventory_safe\":"
       << (m.inventory_safe ? "true" : "false") << ",\"manual_verified\":"
       << (m.manual_verified ? "true" : "false") << ",\"quality_score\":" << m.quality_score
       << ",\"max_score\":" << m.max_score << ",\"frame_count\":" << m.frame_count
       << ",\"item_count\":" << m.item_count << ",\"age_ms\":" << m.age_ms << ",\"source\":\""
       << m.source << "\"}";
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
    os << "{\"record_type\":\"event_fusion\""
       << ",\"session_id\":" << r.session_id << ",\"ts\":" << r.timestamp_ms;
    os << ",\"candidate_event\":";
    if (r.candidate) {
        os << "{\"type\":\"" << fridgeEventTypeName(r.candidate->type)
           << "\",\"track_id\":" << r.candidate->track_id << ",\"gesture\":\""
           << gestureTypeName(r.candidate->gesture) << "\",\"confidence\":"
           << r.candidate->confidence << "}";
    } else {
        os << "null";
    }
    os << ",\"before_items\":";
    appendItemsArray(os, r.before_items);
    os << ",\"after_items\":";
    appendItemsArray(os, r.after_items);
    os << ",\"during_items\":";
    appendItemsArray(os, r.during_items);
    os << ",\"item_delta\":";
    appendDeltaArray(os, r.item_delta);
    os << ",\"confirmed_event\":";
    if (r.confirmed) {
        os << "{\"type\":\"" << fridgeEventTypeName(r.confirmed->type) << "\",\"class\":\""
           << r.confirmed->class_name << "\",\"quantity\":" << r.confirmed->quantity
           << ",\"confidence\":" << r.confirmed->confidence << "}";
    } else {
        os << "null";
    }
    os << ",\"inventory_delta\":";
    appendDeltaArray(os, r.inventory_delta);
    if (!r.fusion_decision_tier.empty()) {
        os << ",\"decision_tier\":\"" << r.fusion_decision_tier << "\"";
    }
    if (!r.fusion_review_reason.empty()) {
        os << ",\"review_reason\":\"" << r.fusion_review_reason << "\"";
    }
    appendBaselineMeta(os, "before_baseline", r.before_baseline);
    appendBaselineMeta(os, "after_baseline", r.after_baseline);

    if (r.active_hand_id >= 0) {
        os << ",\"active_hand_id\":" << r.active_hand_id;
    }
    if (r.fusion_final_score > 0.f || r.fusion_gesture_score > 0.f) {
        os << ",\"fusion_scores\":{\"gesture\":" << r.fusion_gesture_score
           << ",\"item\":" << r.fusion_item_score << ",\"final\":" << r.fusion_final_score
           << "}";
    }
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
