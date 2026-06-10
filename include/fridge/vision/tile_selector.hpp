#pragma once

#include <opencv2/core.hpp>
#include <utility>
#include <vector>

#include "fridge/core/config.hpp"
#include "fridge/session/session_types.hpp"
#include "fridge/vision/item_tile_infer.hpp"

namespace fridge {

/** Grid cell in full-frame coordinates (no resize yet). */
struct TileGridCell {
    int row = 0;
    int col = 0;
    int abs_x1 = 0;
    int abs_y1 = 0;
    int abs_x2 = 0;
    int abs_y2 = 0;

    Rect2f absRect() const {
        return {static_cast<float>(abs_x1), static_cast<float>(abs_y1),
                static_cast<float>(abs_x2), static_cast<float>(abs_y2)};
    }
};

/** Context for coarse tile selection (CPU-only phase). */
struct ItemTileSelectContext {
    cv::Mat baseline_bgr;
    std::vector<ItemDetection> history_items;
    std::vector<std::pair<int, int>> touched_cells;
    int closed_scan_index = 0;
};

struct TileSelectResult {
    std::vector<TileGridCell> selected;
    int candidate_count = 0;
    bool full_fallback = false;
};

std::vector<TileGridCell> buildTileGridCells(int frame_w, int frame_h, const AppConfig& cfg);

/** Cheap CPU scoring; high-recall selection before RKNN on selected tiles only. */
TileSelectResult selectTilesForInfer(const cv::Mat& current_bgr, const ItemTileSelectContext& ctx,
                                     const AppConfig& cfg);

std::vector<ItemTile> buildItemTilesFromCells(const cv::Mat& full_bgr, const AppConfig& cfg,
                                              const std::vector<TileGridCell>& cells);

/** Resolve tiles: full grid, selected subset, or periodic full fallback. */
std::vector<ItemTile> resolveItemTilesForInfer(const cv::Mat& full_bgr, const AppConfig& cfg,
                                               const ItemTileSelectContext* ctx);

}  // namespace fridge
