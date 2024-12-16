#pragma once

#include "fridge/core/config.hpp"
#include "fridge/core/types.hpp"

namespace fridge {

Rect2f roiRectPixels(int frame_w, int frame_h, float roi_x_min, float roi_x_max, float roi_y_min,
                      float roi_y_max, float margin_norm);

float rectIntersectionArea(const Rect2f& a, const Rect2f& b);

// overlap_area / box_area (0 if box empty)
float boxOverlapFractionInRoi(const Rect2f& box, int frame_w, int frame_h, float roi_x_min,
                              float roi_x_max, float roi_y_min, float roi_y_max,
                              float margin_norm);

bool boxOverlapsRoi(const Rect2f& box, int frame_w, int frame_h, const AppConfig& cfg,
                    float margin_norm = -1.f, float min_overlap = -1.f);

// Drop boxes whose center is above min_norm_y (normalized frame height).
void filterDetectionsByCenterY(std::vector<HandDetection>& dets, int frame_h, float min_norm_y);

bool handCenterInRoi(const Rect2f& box, int frame_w, int frame_h, float roi_x_min, float roi_x_max,
                     float roi_y_min, float roi_y_max, float margin_norm = 0.f);

void clampBoxMaxSize(Rect2f& box, int frame_w, int frame_h, float max_width_ratio,
                    float max_height_ratio);

}  // namespace fridge
