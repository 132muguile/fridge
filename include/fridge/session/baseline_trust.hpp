#pragma once

#include "fridge/core/config.hpp"
#include "fridge/session/session_types.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace fridge {

/** Tiered baseline permissions — observed/stable/inventory_safe are independent tiers. */
struct BaselineMeta {
    bool observed = false;
    bool stable = false;
    bool inventory_safe = false;
    bool manual_verified = false;
    float quality_score = 0.f;
    float max_score = 0.f;
    int frame_count = 0;
    int item_count = 0;
    int64_t age_ms = -1;
    /** closed_scan | open_snapshot | manual | init | recovery */
    std::string source;
};

void assessBaselinePermissions(const std::vector<ItemDetection>& items, int frame_count,
                               const AppConfig& cfg, bool manual_verified, BaselineMeta& meta);

BaselineMeta makeBaselineMeta(const std::vector<ItemDetection>& items, int frame_count,
                              int64_t age_ms, const AppConfig& cfg,
                              const std::string& source = "closed_scan",
                              bool manual_verified = false);

/** Both sides must be inventory-safe (or manually verified) for auto inventory. */
bool baselineCanAutoInventory(const BaselineMeta& before, const BaselineMeta& after);

/** Diff / fusion requires stable baselines on both sides. */
bool baselineCanDiff(const BaselineMeta& before, const BaselineMeta& after);

}  // namespace fridge
