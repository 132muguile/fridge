#pragma once

#include "fridge/core/config.hpp"
#include "fridge/core/types.hpp"
#include "fridge/session/hand_held_types.hpp"
#include "fridge/session/session_types.hpp"

#include <vector>

namespace fridge {

HandHeldFrameSample detectHandHeldOnFrame(const AppConfig& cfg, const Rect2f& hand_box,
                                          const std::vector<ItemDetection>& items,
                                          HandHeldMotionState* motion = nullptr);

HandHeldEvidence aggregateHandHeldSamples(const AppConfig& cfg,
                                          const std::vector<HandHeldFrameSample>& enter_samples,
                                          const std::vector<HandHeldFrameSample>& leave_samples);

}  // namespace fridge
