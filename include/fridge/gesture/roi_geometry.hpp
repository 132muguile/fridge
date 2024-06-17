#pragma once

#include "fridge/core/config.hpp"
#include "fridge/core/types.hpp"

namespace fridge {

struct HandTrack;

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

float detectRoiOverlap(const Rect2f& box, int frame_w, int frame_h, const AppConfig& cfg);
float insideRoiOverlap(const Rect2f& box, int frame_w, int frame_h, const AppConfig& cfg);
float entryBoundaryOverlap(const Rect2f& box, int frame_w, int frame_h, const AppConfig& cfg);

bool handCenterInDetectRoi(const Rect2f& box, int frame_w, int frame_h, const AppConfig& cfg);
bool handCenterInEntryBoundary(const Rect2f& box, int frame_w, int frame_h, const AppConfig& cfg);
bool handCenterInInsideRoi(const Rect2f& box, int frame_w, int frame_h, const AppConfig& cfg);

/** Outside | Boundary (door band) | Inside (fridge cavity); detect-only counts as Outside. */
HandZone classifyHandZone(const Rect2f& box, int frame_w, int frame_h, const AppConfig& cfg);

bool handMovedInward(const HandTrack& track, const AppConfig& cfg, float ref_cy_norm);

float itemRoiOverlap(const Rect2f& box, int frame_w, int frame_h, const AppConfig& cfg);
float inventoryRoiOverlap(const Rect2f& box, int frame_w, int frame_h, const AppConfig& cfg);
bool boxInInventoryRoi(const Rect2f& box, int frame_w, int frame_h, const AppConfig& cfg);
bool itemCenterInInventoryRoi(const Rect2f& box, int frame_w, int frame_h, const AppConfig& cfg);

struct ItemDetection;
std::vector<ItemDetection> filterItemsInInventoryRoi(const std::vector<ItemDetection>& items,
                                                     int frame_w, int frame_h,
                                                     const AppConfig& cfg);

}  // namespace fridge
