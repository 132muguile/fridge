#include "fridge/vision/item_tile_infer.hpp"

#include "fridge/vision/detect_frame_prep.hpp"
#include "fridge/vision/nms_utils.hpp"
#include "fridge/vision/tile_selector.hpp"

#include <algorithm>
#include <cmath>

namespace fridge {
namespace {

Rect2f unionRect(const Rect2f& a, const Rect2f& b) {
    return {std::min(a.x1, b.x1), std::min(a.y1, b.y1), std::max(a.x2, b.x2),
            std::max(a.y2, b.y2)};
}

bool sameClassCluster(const ItemDetection& a, const ItemDetection& b, float expand_ratio) {
    if (a.class_name != b.class_name) {
        return false;
    }
    if (rectIou(a.box, b.box) > 0.05f) {
        return true;
    }
    const Rect2f ea = expandRect(a.box, expand_ratio);
    const Rect2f eb = expandRect(b.box, expand_ratio);
    if (rectIou(ea, eb) > 0.08f) {
        return true;
    }
    const float dx = a.box.centerX() - b.box.centerX();
    const float dy = a.box.centerY() - b.box.centerY();
    const float span = std::max({a.box.width(), a.box.height(), b.box.width(), b.box.height()});
    const float dist = std::sqrt(dx * dx + dy * dy);
    return dist < span * (0.85f + expand_ratio);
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
    if (full_bgr.empty()) {
        return {};
    }
    const auto cells = buildTileGridCells(full_bgr.cols, full_bgr.rows, cfg);
    return buildItemTilesFromCells(full_bgr, cfg, cells);
}

std::vector<ItemDetection> nmsItemDetections(std::vector<ItemDetection> items, float nms_thresh) {
    return nmsGreedy(
        std::move(items), nms_thresh,
        [](const ItemDetection& a, const ItemDetection& b) { return rectIou(a.box, b.box); },
        [](const ItemDetection& a, const ItemDetection& b) { return a.class_name == b.class_name; });
}

std::vector<ItemDetection> nmmMergeItemDetectionsByIos(std::vector<ItemDetection> items,
                                                       float ios_thresh) {
    return greedyNmm(
        std::move(items), ios_thresh,
        [](const ItemDetection& a, const ItemDetection& b) { return rectIos(a.box, b.box); },
        [](const ItemDetection& a, const ItemDetection& b) { return a.class_name == b.class_name; },
        [](ItemDetection& dst, const ItemDetection& src) {
            dst.box = unionRect(dst.box, src.box);
            dst.score = std::max(dst.score, src.score);
        });
}

std::vector<ItemDetection> dedupeTileItemDetections(std::vector<ItemDetection> items,
                                                    const AppConfig& cfg) {
    if (!cfg.item_tile_enabled || items.size() <= 1) {
        return items;
    }
    const float ios =
        cfg.item_tile_ios_threshold > 0.f ? cfg.item_tile_ios_threshold : 0.50f;
    items = nmmMergeItemDetectionsByIos(std::move(items), ios);
    const float expand =
        cfg.item_tile_cluster_expand > 0.f ? cfg.item_tile_cluster_expand : 0.45f;
    return clusterMergeItemDetections(std::move(items), expand);
}

std::vector<ItemDetection> clusterMergeItemDetections(std::vector<ItemDetection> items,
                                                      float expand_ratio) {
    if (items.size() <= 1) {
        return items;
    }
    expand_ratio = std::max(0.1f, std::min(1.5f, expand_ratio));
    std::sort(items.begin(), items.end(),
              [](const ItemDetection& a, const ItemDetection& b) { return a.score > b.score; });

    std::vector<ItemDetection> clusters;
    clusters.reserve(items.size());
    for (const ItemDetection& det : items) {
        bool merged = false;
        for (ItemDetection& cluster : clusters) {
            if (!sameClassCluster(cluster, det, expand_ratio)) {
                continue;
            }
            cluster.box = unionRect(cluster.box, det.box);
            cluster.score = std::max(cluster.score, det.score);
            merged = true;
            break;
        }
        if (!merged) {
            clusters.push_back(det);
        }
    }
    return clusters;
}

}  // namespace fridge
