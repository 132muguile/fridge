#include "fridge/vision/item_tile_infer.hpp"

#include "fridge/vision/detect_frame_prep.hpp"
#include "fridge/vision/nms_utils.hpp"

#include <algorithm>
#include <cmath>

namespace fridge {
namespace {

ItemTile makeTile(const cv::Mat& full_bgr, int abs_x1, int abs_y1, int abs_x2, int abs_y2,
                  int max_width, bool prefer_rga) {
    ItemTile tile;
    const int w = full_bgr.cols;
    const int h = full_bgr.rows;
    abs_x1 = std::max(0, abs_x1);
    abs_y1 = std::max(0, abs_y1);
    abs_x2 = std::min(w, abs_x2);
    abs_y2 = std::min(h, abs_y2);
    if (abs_x2 <= abs_x1 + 32 || abs_y2 <= abs_y1 + 32) {
        return tile;
    }

    const int crop_w = abs_x2 - abs_x1;
    const int crop_h = abs_y2 - abs_y1;
    tile.prep.map_w = crop_w;
    tile.prep.map_h = crop_h;
    tile.prep.offset_x = abs_x1;
    tile.prep.offset_y = abs_y1;
    tile.bgr = cropResizeBgrMaxWidth(full_bgr, abs_x1, abs_y1, crop_w, crop_h, max_width,
                                     prefer_rga);
    tile.prep.detect_w = tile.bgr.cols;
    tile.prep.detect_h = tile.bgr.rows;
    finalizeDetectPrepGeometry(tile.prep);
    return tile;
}

}  // namespace

DetectFramePrep makeFullFrameDetectPrep(int full_w, int full_h) {
    DetectFramePrep prep;
    prep.map_w = prep.detect_w = full_w;
    prep.map_h = prep.detect_h = full_h;
    prep.to_map_x = prep.to_map_y = 1.f;
    prep.offset_x = prep.offset_y = 0;
    return prep;
}

std::vector<ItemTile> buildItemRoiTiles(const cv::Mat& full_bgr, const AppConfig& cfg) {
    std::vector<ItemTile> tiles;
    if (full_bgr.empty()) {
        return tiles;
    }

    const Rect2f roi = itemDetectRoiRectFromConfig(full_bgr.cols, full_bgr.rows, cfg);
    const int roi_x1 = static_cast<int>(roi.x1);
    const int roi_y1 = static_cast<int>(roi.y1);
    const int roi_x2 = static_cast<int>(roi.x2);
    const int roi_y2 = static_cast<int>(roi.y2);
    const int roi_w = roi_x2 - roi_x1;
    const int roi_h = roi_y2 - roi_y1;
    if (roi_w <= 64 || roi_h <= 64) {
        return tiles;
    }

    const int cols = std::max(1, cfg.item_tile_cols);
    const int rows = std::max(1, cfg.item_tile_rows);
    const float overlap = std::max(0.f, std::min(0.5f, cfg.item_tile_overlap));
    const int max_width =
        cfg.item_detect_max_width > 0 ? cfg.item_detect_max_width : cfg.detect_max_width;

    const int base_tw = roi_w / cols;
    const int base_th = roi_h / rows;
    const int ow = static_cast<int>(std::round(base_tw * overlap));
    const int oh = static_cast<int>(std::round(base_th * overlap));

    tiles.reserve(static_cast<size_t>(cols * rows));
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            const int local_x1 = c * base_tw - (c > 0 ? ow / 2 : 0);
            const int local_y1 = r * base_th - (r > 0 ? oh / 2 : 0);
            const int local_x2 = (c + 1) * base_tw + (c < cols - 1 ? ow / 2 : 0);
            const int local_y2 = (r + 1) * base_th + (r < rows - 1 ? oh / 2 : 0);

            ItemTile tile = makeTile(full_bgr, roi_x1 + local_x1, roi_y1 + local_y1,
                                     roi_x1 + local_x2, roi_y1 + local_y2, max_width,
                                     cfg.rknn_rga_preprocess);
            if (!tile.bgr.empty()) {
                tiles.push_back(std::move(tile));
            }
        }
    }
    return tiles;
}

std::vector<ItemDetection> nmsItemDetections(std::vector<ItemDetection> items, float nms_thresh) {
    return nmsGreedy(
        std::move(items), nms_thresh,
        [](const ItemDetection& a, const ItemDetection& b) { return rectIou(a.box, b.box); },
        [](const ItemDetection& a, const ItemDetection& b) { return a.class_name == b.class_name; });
}

}  // namespace fridge
