#include "fridge/session/baseline_trust.hpp"

#include "fridge/inventory/item_diff.hpp"

#include <algorithm>

namespace fridge {
namespace {

float maxItemScore(const std::vector<ItemDetection>& items) {
    float mx = 0.f;
    for (const auto& it : items) {
        mx = std::max(mx, it.score);
    }
    return mx;
}

}  // namespace

void assessBaselinePermissions(const std::vector<ItemDetection>& items, int frame_count,
                               const AppConfig& cfg, bool manual_verified, BaselineMeta& meta) {
    meta.observed = false;
    meta.stable = false;
    meta.inventory_safe = false;
    meta.manual_verified = manual_verified;

    if (manual_verified) {
        meta.observed = true;
        meta.stable = true;
        meta.inventory_safe = true;
        return;
    }

    const int min_frames = std::max(1, cfg.session_before_min_aggregate_frames);
    if (frame_count < min_frames) {
        return;
    }

    meta.observed = true;

    if (items.empty()) {
        meta.stable = true;
        meta.inventory_safe = true;
        return;
    }

    const float max_sc = maxItemScore(items);

    ItemSnapshotQualityGate stable_gate;
    stable_gate.min_items = 1;
    stable_gate.min_avg_conf = cfg.baseline_stable_min_avg_conf;
    stable_gate.low_conf_threshold = cfg.baseline_stable_min_avg_conf;
    const ItemSnapshotQuality stable_q = assessItemSnapshotQuality(items, stable_gate);
    meta.stable = stable_q.acceptable && max_sc >= cfg.baseline_stable_min_max_conf;

    ItemSnapshotQualityGate safe_gate;
    safe_gate.min_items = std::max(1, cfg.baseline_inventory_safe_min_items);
    safe_gate.min_avg_conf = cfg.baseline_inventory_safe_min_avg_conf;
    safe_gate.low_conf_threshold = cfg.baseline_inventory_safe_min_avg_conf;
    const ItemSnapshotQuality safe_q = assessItemSnapshotQuality(items, safe_gate);
    meta.inventory_safe =
        meta.stable && safe_q.acceptable && max_sc >= cfg.baseline_inventory_safe_min_max_conf;
}

BaselineMeta makeBaselineMeta(const std::vector<ItemDetection>& items, int frame_count,
                            int64_t age_ms, const AppConfig& cfg, const std::string& source,
                            bool manual_verified) {
    BaselineMeta meta;
    meta.frame_count = frame_count;
    meta.age_ms = age_ms;
    meta.item_count = static_cast<int>(items.size());
    meta.max_score = items.empty() ? 0.f : maxItemScore(items);
    meta.source = source;
    meta.quality_score = 0.f;
    if (!items.empty()) {
        ItemSnapshotQualityGate gate;
        gate.min_items = 1;
        gate.min_avg_conf = cfg.baseline_stable_min_avg_conf;
        gate.low_conf_threshold = cfg.baseline_stable_min_avg_conf;
        meta.quality_score = assessItemSnapshotQuality(items, gate).avg_conf;
    }
    assessBaselinePermissions(items, frame_count, cfg, manual_verified, meta);
    return meta;
}

bool baselineCanAutoInventory(const BaselineMeta& before, const BaselineMeta& after) {
    const bool before_ok = before.inventory_safe || before.manual_verified;
    const bool after_ok = after.inventory_safe || after.manual_verified;
    return before_ok && after_ok;
}

bool baselineCanDiff(const BaselineMeta& before, const BaselineMeta& after) {
    return before.stable && after.stable;
}

}  // namespace fridge
