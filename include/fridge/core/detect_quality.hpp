#pragma once

#include "fridge/core/config.hpp"

#include <string>
#include <vector>

namespace fridge {

struct DetectQualityPresetDef {
    const char* id;
    const char* label;
    int detect_max_width;
    int item_detect_max_width;
};

const std::vector<DetectQualityPresetDef>& detectQualityPresets();

/** Apply named preset to cfg (updates detect_max_width + item_detect_max_width). Returns false if unknown id. */
bool applyDetectQualityPreset(AppConfig& cfg, const std::string& preset_id);

const DetectQualityPresetDef* findDetectQualityPreset(const std::string& preset_id);

}  // namespace fridge
