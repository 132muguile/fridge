#include "fridge/vision/item_tile_infer.hpp"

#include <algorithm>
#include <cmath>

#include <opencv2/imgproc.hpp>

namespace fridge {
namespace {

cv::Mat resizeMaxWidth(const cv::Mat& frame, int max_width) {
    if (frame.empty() || max_width <= 0 || frame.cols <= max_width) {
        return frame;
    }
    const double scale = static_cast<double>(max_width) / static_cast<double>(frame.cols);
    cv::Mat out;
    cv::resize(frame, out, cv::Size(), scale, scale, cv::INTER_AREA);
    return out;
}

void roiRectPixels(const cv::Mat& frame, const AppConfig& cfg, int& x1, int& y1, int& x2, int& y2) {
    const int w = frame.cols;
    const int h = frame.rows;
    const float m = cfg.detect_roi_margin;
    x1 = std::max(0, static_cast<int>((cfg.roi_inner_x_min - m) * w));
    y1 = std::max(0, static_cast<int>((cfg.roi_inner_y_min - m) * h));
    x2 = std::min(w, static_cast<int>((cfg.roi_inner_x_max + m) * w));
    y2 = std::min(h, static_cast<int>((cfg.roi_inner_y_max + m) * h));
}

float boxIou(const Rect2f& a, const Rect2f& b) {
    const float x1 = std::max(a.x1, b.x1);
    const float y1 = std::max(a.y1, b.y1);
    const float x2 = std::min(a.x2, b.x2);
    const float y2 = std::min(a.y2, b.y2);
    const float inter = std::max(0.f, x2 - x1) * std::max(0.f, y2 - y1);
    const float area_a = std::max(0.f, a.x2 - a.x1) * std::max(0.f, a.y2 - a.y1);
    const float area_b = std::max(0.f, b.x2 - b.x1) * std::max(0.f, b.y2 - b.y1);
    const float uni = area_a + area_b - inter;
    return uni > 0.f ? inter / uni : 0.f;
}

ItemTile makeTile(const cv::Mat& full_bgr, int abs_x1, int abs_y1, int abs_x2, int abs_y2,
                  int max_width) {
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

    const cv::Mat crop = full_bgr(cv::Rect(abs_x1, abs_y1, abs_x2 - abs_x1, abs_y2 - abs_y1));
    tile.prep.map_w = crop.cols;
    tile.prep.map_h = crop.rows;
    tile.prep.offset_x = abs_x1;
    tile.prep.offset_y = abs_y1;
    tile.bgr = resizeMaxWidth(crop, max_width);
    tile.prep.detect_w = tile.bgr.cols;
    tile.prep.detect_h = tile.bgr.rows;
    tile.prep.to_map_x = tile.prep.map_w > 0 && tile.prep.detect_w > 0
                             ? static_cast<float>(tile.prep.map_w) /
                                   static_cast<float>(tile.prep.detect_w)
                             : 1.f;
    tile.prep.to_map_y = tile.prep.map_h > 0 && tile.prep.detect_h > 0
                             ? static_cast<float>(tile.prep.map_h) /
                                   static_cast<float>(tile.prep.detect_h)
                             : 1.f;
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

    int roi_x1 = 0;
    int roi_y1 = 0;
    int roi_x2 = full_bgr.cols;
    int roi_y2 = full_bgr.rows;
    roiRectPixels(full_bgr, cfg, roi_x1, roi_y1, roi_x2, roi_y2);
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
                                     roi_x1 + local_x2, roi_y1 + local_y2, max_width);
            if (!tile.bgr.empty()) {
                tiles.push_back(std::move(tile));
            }
        }
    }
    return tiles;
}

std::vector<ItemDetection> nmsItemDetections(std::vector<ItemDetection> items, float nms_thresh) {
    if (items.size() <= 1) {
        return items;
    }
    nms_thresh = std::max(0.05f, std::min(0.95f, nms_thresh));
    std::sort(items.begin(), items.end(),
              [](const ItemDetection& a, const ItemDetection& b) { return a.score > b.score; });

    std::vector<ItemDetection> kept;
    std::vector<bool> removed(items.size(), false);
    for (size_t i = 0; i < items.size(); ++i) {
        if (removed[i]) {
            continue;
        }
        kept.push_back(items[i]);
        for (size_t j = i + 1; j < items.size(); ++j) {
            if (removed[j]) {
                continue;
            }
            if (items[i].class_name == items[j].class_name &&
                boxIou(items[i].box, items[j].box) > nms_thresh) {
                removed[j] = true;
            }
        }
    }
    return kept;
}

}  // namespace fridge
