#pragma once

#include <opencv2/core.hpp>

#include "fridge/core/config.hpp"
#include "fridge/core/types.hpp"

namespace fridge {

struct RoiMotionState {
    cv::Mat prev_roi_gray;
    cv::Mat motion_mask;
    int roi_x = 0;
    int roi_y = 0;
};

/** ROI 灰度差分，更新 motion_mask（与 cfg.roi 对齐，尺寸为 ROI）。 */
void updateRoiMotionMask(const cv::Mat& frame_bgr, const AppConfig& cfg, RoiMotionState& state);

/** 检测框与 ROI 运动 mask 的重叠比例（相对框面积）。 */
float boxMotionOverlap(const Rect2f& box, int frame_w, int frame_h, const RoiMotionState& state);

bool isPlausibleHandBox(const Rect2f& box, int frame_w, int frame_h, const AppConfig& cfg,
                        const RoiMotionState* motion = nullptr);

void filterHandDetections(std::vector<HandDetection>& dets, int frame_w, int frame_h,
                          const AppConfig& cfg, const RoiMotionState* motion = nullptr);

}  // namespace fridge
