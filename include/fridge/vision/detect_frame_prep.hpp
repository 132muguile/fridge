#pragma once

#include <opencv2/core.hpp>

#include "fridge/core/config.hpp"
#include "fridge/core/types.hpp"
#include "fridge/session/session_types.hpp"

namespace fridge {

struct DetectFramePrep {
    cv::Mat bgr;
    // ROI crop (or full frame) size before resize to detect_w x detect_h.
    int map_w = 0;
    int map_h = 0;
    int detect_w = 0;
    int detect_h = 0;
    float to_map_x = 1.f;
    float to_map_y = 1.f;
    int offset_x = 0;
    int offset_y = 0;
};

/** ROI rectangle in pixel coords from AppConfig (with detect_roi_margin). */
inline Rect2f roiRectFromConfig(int frame_w, int frame_h, const AppConfig& cfg) {
    const float m = cfg.detect_roi_margin;
    return {static_cast<float>(std::max(0, static_cast<int>((cfg.roi_inner_x_min - m) * frame_w))),
            static_cast<float>(std::max(0, static_cast<int>((cfg.roi_inner_y_min - m) * frame_h))),
            static_cast<float>(
                std::min(frame_w, static_cast<int>((cfg.roi_inner_x_max + m) * frame_w))),
            static_cast<float>(
                std::min(frame_h, static_cast<int>((cfg.roi_inner_y_max + m) * frame_h)))};
}

/** 可选 ROI 裁剪 + 缩放到 detect_max_width，供 RKNN 与坐标还原。 */
DetectFramePrep buildDetectFramePrep(const cv::Mat& frame_bgr, const AppConfig& cfg);

/** 物品检测专用：使用 item_detect_max_width（通常高于手部 detect_max_width）。 */
DetectFramePrep buildItemDetectFramePrep(const cv::Mat& frame_bgr, const AppConfig& cfg);

/** Downscale BGR frame so width <= max_width (returns input if already small enough). */
cv::Mat resizeBgrMaxWidth(const cv::Mat& frame, int max_width);

/** Fill to_map_x/y from map and detect dimensions. */
void finalizeDetectPrepGeometry(DetectFramePrep& prep);

/** Map one detection-space box back to full-frame coordinates. */
void mapRectToFullFrame(Rect2f& box, const DetectFramePrep& prep, int full_w, int full_h);

void mapDetectionsToFullFrame(std::vector<HandDetection>& dets, const DetectFramePrep& prep,
                              int full_w, int full_h);

void mapItemDetectionsToFullFrame(std::vector<ItemDetection>& items, const DetectFramePrep& prep,
                                  int full_w, int full_h);

}  // namespace fridge
