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
    int grid_row = -1;
    int grid_col = -1;
    Rect2f abs_rect{};
};

/** ROI 2×2（可配置）分块，带 overlap；prep 将 tile 坐标映射到全帧。 */
std::vector<ItemTile> buildItemRoiTiles(const cv::Mat& full_bgr, const AppConfig& cfg);

/** 全帧坐标的跨 tile 去重。 */
std::vector<ItemDetection> nmsItemDetections(std::vector<ItemDetection> items, float nms_thresh);

/** 合并同类别、空间邻近的框（tile 切块常把同一物体拆成多段，IoU 很低）。 */
std::vector<ItemDetection> clusterMergeItemDetections(std::vector<ItemDetection> items,
                                                    float expand_ratio);

/** SAHI GREEDYNMM + IOS：合并 tile 边界重复框（并集 + 最高分）。 */
std::vector<ItemDetection> nmmMergeItemDetectionsByIos(std::vector<ItemDetection> items,
                                                       float ios_thresh);

/** Tile 去重管线：IOS-NMM → 邻近聚类（用于检测、HUD、扫描窗口）。 */
std::vector<ItemDetection> dedupeTileItemDetections(std::vector<ItemDetection> items,
                                                    const AppConfig& cfg);

DetectFramePrep makeFullFrameDetectPrep(int full_w, int full_h);

}  // namespace fridge
