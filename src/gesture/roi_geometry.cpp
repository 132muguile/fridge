#include "fridge/gesture/roi_geometry.hpp"

#include <algorithm>

namespace fridge {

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

bool boxOverlapsRoi(const Rect2f& box, int frame_w, int frame_h, const AppConfig& cfg,
                    float margin_norm, float min_overlap) {
    const float m = margin_norm >= 0.f ? margin_norm : cfg.detect_roi_margin;
    const float thr = min_overlap >= 0.f ? min_overlap : cfg.detect_roi_overlap_min;
    return boxOverlapFractionInRoi(box, frame_w, frame_h, cfg.roi_inner_x_min, cfg.roi_inner_x_max,
                                   cfg.roi_inner_y_min, cfg.roi_inner_y_max, m) >= thr;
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
