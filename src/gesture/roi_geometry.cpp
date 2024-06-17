#include "fridge/gesture/roi_geometry.hpp"

#include "fridge/gesture/hand_tracker.hpp"

#include "fridge/session/session_types.hpp"

#include <algorithm>
#include <cmath>

namespace fridge {

namespace {

float overlapInNormRoi(const Rect2f& box, int frame_w, int frame_h, float x0, float x1, float y0,
                       float y1, float margin) {
    return boxOverlapFractionInRoi(box, frame_w, frame_h, x0, x1, y0, y1, margin);
}

}  // namespace

Rect2f roiRectPixels(int frame_w, int frame_h, float roi_x_min, float roi_x_max, float roi_y_min,
                      float roi_y_max, float margin_norm) {
    const float m = std::max(0.f, margin_norm);
    const float x1n = std::max(0.f, roi_x_min - m);
    const float y1n = std::max(0.f, roi_y_min - m);
    const float x2n = std::min(1.f, roi_x_max + m);
    const float y2n = std::min(1.f, roi_y_max + m);
    return {x1n * static_cast<float>(frame_w), y1n * static_cast<float>(frame_h),
            x2n * static_cast<float>(frame_w), y2n * static_cast<float>(frame_h)};
}

float rectIntersectionArea(const Rect2f& a, const Rect2f& b) {
    const float x1 = std::max(a.x1, b.x1);
    const float y1 = std::max(a.y1, b.y1);
    const float x2 = std::min(a.x2, b.x2);
    const float y2 = std::min(a.y2, b.y2);
    const float w = std::max(0.f, x2 - x1);
    const float h = std::max(0.f, y2 - y1);
    return w * h;
}

float boxOverlapFractionInRoi(const Rect2f& box, int frame_w, int frame_h, float roi_x_min,
                              float roi_x_max, float roi_y_min, float roi_y_max,
                              float margin_norm) {
    if (frame_w <= 0 || frame_h <= 0) {
        return 0.f;
    }
    const float box_area = box.area();
    if (box_area <= 0.f) {
        return 0.f;
    }
    const Rect2f roi =
        roiRectPixels(frame_w, frame_h, roi_x_min, roi_x_max, roi_y_min, roi_y_max, margin_norm);
    return rectIntersectionArea(box, roi) / box_area;
}

float detectRoiOverlap(const Rect2f& box, int frame_w, int frame_h, const AppConfig& cfg) {
    return overlapInNormRoi(box, frame_w, frame_h, cfg.detect_roi_x_min, cfg.detect_roi_x_max,
                            cfg.detect_roi_y_min, cfg.detect_roi_y_max, cfg.detect_roi_margin);
}

float insideRoiOverlap(const Rect2f& box, int frame_w, int frame_h, const AppConfig& cfg) {
    return overlapInNormRoi(box, frame_w, frame_h, cfg.inside_roi_x_min, cfg.inside_roi_x_max,
                            cfg.inside_roi_y_min, cfg.inside_roi_y_max, 0.f);
}

float entryBoundaryOverlap(const Rect2f& box, int frame_w, int frame_h, const AppConfig& cfg) {
    return overlapInNormRoi(box, frame_w, frame_h, cfg.entry_boundary_x_min,
                            cfg.entry_boundary_x_max, cfg.entry_boundary_y_min,
                            cfg.entry_boundary_y_max, 0.f);
}

bool handCenterInDetectRoi(const Rect2f& box, int frame_w, int frame_h, const AppConfig& cfg) {
    return handCenterInRoi(box, frame_w, frame_h, cfg.detect_roi_x_min, cfg.detect_roi_x_max,
                           cfg.detect_roi_y_min, cfg.detect_roi_y_max, cfg.detect_roi_margin);
}

bool handCenterInEntryBoundary(const Rect2f& box, int frame_w, int frame_h, const AppConfig& cfg) {
    return handCenterInRoi(box, frame_w, frame_h, cfg.entry_boundary_x_min,
                           cfg.entry_boundary_x_max, cfg.entry_boundary_y_min,
                           cfg.entry_boundary_y_max, 0.f);
}

bool handCenterInInsideRoi(const Rect2f& box, int frame_w, int frame_h, const AppConfig& cfg) {
    return handCenterInRoi(box, frame_w, frame_h, cfg.inside_roi_x_min, cfg.inside_roi_x_max,
                           cfg.inside_roi_y_min, cfg.inside_roi_y_max, 0.f);
}

HandZone classifyHandZone(const Rect2f& box, int frame_w, int frame_h, const AppConfig& cfg) {
    if (handCenterInInsideRoi(box, frame_w, frame_h, cfg) &&
        insideRoiOverlap(box, frame_w, frame_h, cfg) >= cfg.roi_inside_overlap) {
        return HandZone::Inside;
    }
    if (handCenterInEntryBoundary(box, frame_w, frame_h, cfg)) {
        return HandZone::Boundary;
    }
    return HandZone::Outside;
}

bool boxOverlapsRoi(const Rect2f& box, int frame_w, int frame_h, const AppConfig& cfg,
                    float margin_norm, float min_overlap) {
    const float thr = min_overlap >= 0.f ? min_overlap : cfg.detect_roi_overlap_min;
    if (margin_norm >= 0.f && std::abs(margin_norm - cfg.detect_roi_margin) > 1e-4f) {
        return overlapInNormRoi(box, frame_w, frame_h, cfg.detect_roi_x_min, cfg.detect_roi_x_max,
                                cfg.detect_roi_y_min, cfg.detect_roi_y_max, margin_norm) >= thr;
    }
    return detectRoiOverlap(box, frame_w, frame_h, cfg) >= thr;
}

bool handMovedInward(const HandTrack& track, const AppConfig& cfg, float ref_cy_norm) {
    if (track.cy_history.size() < 2) {
        return false;
    }
    const float cy = track.cy_history.back();
    float dy = cy - ref_cy_norm;
    if (cfg.invert_y_axis) {
        dy = -dy;
    }
    return dy >= cfg.fsm_cross_inward_dy_min;
}

float itemRoiOverlap(const Rect2f& box, int frame_w, int frame_h, const AppConfig& cfg) {
    return overlapInNormRoi(box, frame_w, frame_h, cfg.item_roi_x_min, cfg.item_roi_x_max,
                            cfg.item_roi_y_min, cfg.item_roi_y_max, cfg.item_roi_margin);
}

float inventoryRoiOverlap(const Rect2f& box, int frame_w, int frame_h, const AppConfig& cfg) {
    return overlapInNormRoi(box, frame_w, frame_h, cfg.inventory_roi_x_min,
                            cfg.inventory_roi_x_max, cfg.inventory_roi_y_min,
                            cfg.inventory_roi_y_max, 0.f);
}

bool boxInInventoryRoi(const Rect2f& box, int frame_w, int frame_h, const AppConfig& cfg) {
    return inventoryRoiOverlap(box, frame_w, frame_h, cfg) >= cfg.inventory_roi_overlap_min;
}

bool itemCenterInInventoryRoi(const Rect2f& box, int frame_w, int frame_h, const AppConfig& cfg) {
    return handCenterInRoi(box, frame_w, frame_h, cfg.inventory_roi_x_min, cfg.inventory_roi_x_max,
                           cfg.inventory_roi_y_min, cfg.inventory_roi_y_max, 0.f);
}

std::vector<ItemDetection> filterItemsInInventoryRoi(const std::vector<ItemDetection>& items,
                                                     int frame_w, int frame_h,
                                                     const AppConfig& cfg) {
    std::vector<ItemDetection> out;
    out.reserve(items.size());
    for (const auto& it : items) {
        if (boxInInventoryRoi(it.box, frame_w, frame_h, cfg)) {
            out.push_back(it);
        }
    }
    return out;
}

bool handCenterInRoi(const Rect2f& box, int frame_w, int frame_h, float roi_x_min, float roi_x_max,
                     float roi_y_min, float roi_y_max, float margin_norm) {
    if (frame_w <= 0 || frame_h <= 0) {
        return false;
    }
    const float m = std::max(0.f, margin_norm);
    const float cx = box.centerX() / static_cast<float>(frame_w);
    const float cy = box.centerY() / static_cast<float>(frame_h);
    return cx >= roi_x_min - m && cx <= roi_x_max + m && cy >= roi_y_min - m &&
           cy <= roi_y_max + m;
}

void clampBoxMaxSize(Rect2f& box, int frame_w, int frame_h, float max_width_ratio,
                    float max_height_ratio) {
    if (frame_w <= 0 || frame_h <= 0) {
        return;
    }
    const float max_w = std::max(8.f, max_width_ratio * static_cast<float>(frame_w));
    const float max_h = std::max(8.f, max_height_ratio * static_cast<float>(frame_h));
    float w = box.width();
    float h = box.height();
    if (w <= max_w && h <= max_h) {
        return;
    }
    const float sx = w > max_w ? max_w / w : 1.f;
    const float sy = h > max_h ? max_h / h : 1.f;
    const float s = std::min(sx, sy);
    const float cx = box.centerX();
    const float cy = box.centerY();
    w *= s;
    h *= s;
    box = {cx - w * 0.5f, cy - h * 0.5f, cx + w * 0.5f, cy + h * 0.5f};
    box.x1 = std::max(0.f, box.x1);
    box.y1 = std::max(0.f, box.y1);
    box.x2 = std::min(static_cast<float>(frame_w - 1), box.x2);
    box.y2 = std::min(static_cast<float>(frame_h - 1), box.y2);
}

void filterDetectionsByCenterY(std::vector<HandDetection>& dets, int frame_h, float min_norm_y) {
    if (frame_h <= 0 || min_norm_y <= 0.f) {
        return;
    }
    const float min_y = min_norm_y * static_cast<float>(frame_h);
    dets.erase(std::remove_if(dets.begin(), dets.end(),
                              [min_y](const HandDetection& d) {
                                  return d.box.centerY() < min_y;
                              }),
               dets.end());
}

}  // namespace fridge
