#pragma once

#include <cstdint>
#include <string>

namespace fridge {

/** Per-frame vote: item detection overlapping the hand box. */
struct HandHeldFrameSample {
    bool holding = false;
    std::string dominant_class;
    float best_score = 0.f;
    float held_score = 0.f;
};

/** Aggregated enter-window vs leave-window hand-held state. */
struct HandHeldEvidence {
    bool enter_valid = false;
    bool leave_valid = false;
    bool holding_on_enter = false;
    bool holding_on_leave = false;
    std::string class_on_enter;
    std::string class_on_leave;
    float confidence_enter = 0.f;
    float confidence_leave = 0.f;
    int enter_sample_count = 0;
    int leave_sample_count = 0;
};

enum class HandHeldInferredAction {
    Unknown = 0,
    None,
    PutIn,
    TakeOut,
    Ambiguous
};

/** enter 持物 + leave 空手 → 放入；enter 空手 + leave 持物 → 取出。 */
HandHeldInferredAction inferHandHeldAction(const HandHeldEvidence& evidence);

}  // namespace fridge
