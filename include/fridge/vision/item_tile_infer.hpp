#pragma once

#include <opencv2/core.hpp>
#include <vector>

#include "fridge/core/config.hpp"
#include "fridge/session/session_types.hpp"
#include "fridge/vision/detect_frame_prep.hpp"

namespace fridge {

struct ItemTile {
    cv::Mat bgr;
    DetectFramePrep prep;
};

/** ROI 2×2（可配置）分块，带 overlap；prep 将 tile 坐标映射到全帧。 */
std::vector<ItemTile> buildItemRoiTiles(const cv::Mat& full_bgr, const AppConfig& cfg);

/** 全帧坐标的跨 tile 去重。 */
std::vector<ItemDetection> nmsItemDetections(std::vector<ItemDetection> items, float nms_thresh);

DetectFramePrep makeFullFrameDetectPrep(int full_w, int full_h);

}  // namespace fridge
