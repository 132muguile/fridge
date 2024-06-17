#include "fridge/core/detect_quality.hpp"

#include <algorithm>

namespace fridge {

namespace {

const std::vector<DetectQualityPresetDef> kPresets = {
    {"eco", "省电", 640, 800},
    {"balanced", "平衡", 800, 960},
    {"high", "高清", 960, 1120},
};

}  // namespace

const std::vector<DetectQualityPresetDef>& detectQualityPresets() { return kPresets; }

const DetectQualityPresetDef* findDetectQualityPreset(const std::string& preset_id) {
    for (const auto& p : kPresets) {
        if (preset_id == p.id) {
            return &p;
        }
    }
    return nullptr;
}

bool applyDetectQualityPreset(AppConfig& cfg, const std::string& preset_id) {
    const DetectQualityPresetDef* p = findDetectQualityPreset(preset_id);
    if (!p) {
        return false;
    }
    cfg.detect_quality_preset = preset_id;
    cfg.detect_max_width = p->detect_max_width;
    cfg.item_detect_max_width = p->item_detect_max_width;
    return true;
}

}  // namespace fridge
