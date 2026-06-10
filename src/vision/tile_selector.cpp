#include "fridge/vision/tile_selector.hpp"

#include "fridge/vision/detect_frame_prep.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <opencv2/imgproc.hpp>
#include <unordered_set>

namespace fridge {
namespace {

constexpr int kAnalyzeMaxWidth = 128;

float clamp01(float v) { return std::max(0.f, std::min(1.f, v)); }

struct CellKey {
    int row;
    int col;
    bool operator==(const CellKey& o) const { return row == o.row && col == o.col; }
};

struct CellKeyHash {
    size_t operator()(const CellKey& k) const {
        return static_cast<size_t>(k.row * 997 + k.col);
    }
};

bool isTouchedCell(int row, int col, const std::vector<std::pair<int, int>>& touched) {
    for (const auto& t : touched) {
        if (t.first == row && t.second == col) {
            return true;
        }
    }
    return false;
}

cv::Mat cropAnalyzeBgr(const cv::Mat& full_bgr, const TileGridCell& cell) {
    const int w = full_bgr.cols;
    const int h = full_bgr.rows;
    const int x1 = std::max(0, cell.abs_x1);
    const int y1 = std::max(0, cell.abs_y1);
    const int x2 = std::min(w, cell.abs_x2);
    const int y2 = std::min(h, cell.abs_y2);
    if (x2 <= x1 + 8 || y2 <= y1 + 8) {
        return {};
    }
    cv::Mat crop = full_bgr(cv::Rect(x1, y1, x2 - x1, y2 - y1));
    if (crop.cols <= kAnalyzeMaxWidth) {
        return crop;
    }
    cv::Mat small;
    const double scale = static_cast<double>(kAnalyzeMaxWidth) / static_cast<double>(crop.cols);
    cv::resize(crop, small, cv::Size(), scale, scale, cv::INTER_AREA);
    return small;
}

float scoreDiffFromBaseline(const cv::Mat& cur_gray, const cv::Mat& base_gray) {
    if (cur_gray.empty() || base_gray.empty() || cur_gray.size() != base_gray.size()) {
        return 0.35f;
    }
    cv::Mat diff;
    cv::absdiff(cur_gray, base_gray, diff);
    const cv::Scalar mean = cv::mean(diff);
    return clamp01(static_cast<float>(mean[0]) / 64.f);
}

float scoreEdgeDensity(const cv::Mat& gray) {
    if (gray.empty()) {
        return 0.f;
    }
    cv::Mat gx;
    cv::Mat gy;
    cv::Sobel(gray, gx, CV_32F, 1, 0, 3);
    cv::Sobel(gray, gy, CV_32F, 0, 1, 3);
    cv::Mat mag;
    cv::magnitude(gx, gy, mag);
    const cv::Scalar mean = cv::mean(mag);
    return clamp01(static_cast<float>(mean[0]) / 80.f);
}

float scoreSaturationTexture(const cv::Mat& bgr) {
    if (bgr.empty()) {
        return 0.f;
    }
    cv::Mat hsv;
    cv::cvtColor(bgr, hsv, cv::COLOR_BGR2HSV);
    std::vector<cv::Mat> ch;
    cv::split(hsv, ch);
    cv::Scalar mean;
    cv::Scalar stddev;
    cv::meanStdDev(ch[1], mean, stddev);
    return clamp01(static_cast<float>(stddev[0]) / 64.f);
}

float scoreHistoryPrior(const TileGridCell& cell, const std::vector<ItemDetection>& history) {
    if (history.empty()) {
        return 0.f;
    }
    const Rect2f tile_rect = cell.absRect();
    float best = 0.f;
    for (const ItemDetection& det : history) {
        best = std::max(best, rectIou(tile_rect, det.box));
        if (rectCenterInside(det.box, tile_rect) || rectCenterInside(tile_rect, det.box)) {
            best = std::max(best, 0.5f);
        }
    }
    return clamp01(best);
}

struct ScoredCell {
    TileGridCell cell;
    float score = 0.f;
    bool forced = false;
};

float computeTileScore(const cv::Mat& current_bgr, const cv::Mat& baseline_bgr,
                       const TileGridCell& cell, const ItemTileSelectContext& ctx) {
    const cv::Mat cur_bgr = cropAnalyzeBgr(current_bgr, cell);
    if (cur_bgr.empty()) {
        return 0.f;
    }
    cv::Mat cur_gray;
    cv::cvtColor(cur_bgr, cur_gray, cv::COLOR_BGR2GRAY);

    cv::Mat base_gray;
    if (!baseline_bgr.empty()) {
        const cv::Mat base_bgr = cropAnalyzeBgr(baseline_bgr, cell);
        if (!base_bgr.empty() && base_bgr.size() == cur_bgr.size()) {
            cv::cvtColor(base_bgr, base_gray, cv::COLOR_BGR2GRAY);
        }
    }

    const float diff = scoreDiffFromBaseline(cur_gray, base_gray);
    const float edge = scoreEdgeDensity(cur_gray);
    const float sat = scoreSaturationTexture(cur_bgr);
    const float touched =
        isTouchedCell(cell.row, cell.col, ctx.touched_cells) ? 1.f : 0.f;
    const float history = scoreHistoryPrior(cell, ctx.history_items);

    return clamp01(0.35f * diff + 0.20f * edge + 0.20f * sat + 0.15f * touched +
                   0.10f * history);
}

}  // namespace

std::vector<TileGridCell> buildTileGridCells(int frame_w, int frame_h, const AppConfig& cfg) {
    std::vector<TileGridCell> cells;
    if (frame_w <= 0 || frame_h <= 0) {
        return cells;
    }

    const Rect2f roi = itemDetectRoiRectFromConfig(frame_w, frame_h, cfg);
    const int roi_x1 = static_cast<int>(roi.x1);
    const int roi_y1 = static_cast<int>(roi.y1);
    const int roi_x2 = static_cast<int>(roi.x2);
    const int roi_y2 = static_cast<int>(roi.y2);
    const int roi_w = roi_x2 - roi_x1;
    const int roi_h = roi_y2 - roi_y1;
    if (roi_w <= 64 || roi_h <= 64) {
        return cells;
    }

    const int cols = std::max(1, cfg.item_tile_cols);
    const int rows = std::max(1, cfg.item_tile_rows);
    const float overlap = std::max(0.f, std::min(0.5f, cfg.item_tile_overlap));

    const int base_tw = roi_w / cols;
    const int base_th = roi_h / rows;
    const int ow = static_cast<int>(std::round(base_tw * overlap));
    const int oh = static_cast<int>(std::round(base_th * overlap));

    cells.reserve(static_cast<size_t>(cols * rows));
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            const int local_x1 = c * base_tw - (c > 0 ? ow / 2 : 0);
            const int local_y1 = r * base_th - (r > 0 ? oh / 2 : 0);
            const int local_x2 = (c + 1) * base_tw + (c < cols - 1 ? ow / 2 : 0);
            const int local_y2 = (r + 1) * base_th + (r < rows - 1 ? oh / 2 : 0);

            TileGridCell cell;
            cell.row = r;
            cell.col = c;
            cell.abs_x1 = roi_x1 + local_x1;
            cell.abs_y1 = roi_y1 + local_y1;
            cell.abs_x2 = roi_x1 + local_x2;
            cell.abs_y2 = roi_y1 + local_y2;
            if (cell.abs_x2 > cell.abs_x1 + 32 && cell.abs_y2 > cell.abs_y1 + 32) {
                cells.push_back(cell);
            }
        }
    }
    return cells;
}

TileSelectResult selectTilesForInfer(const cv::Mat& current_bgr, const ItemTileSelectContext& ctx,
                                     const AppConfig& cfg) {
    TileSelectResult result;
    if (current_bgr.empty()) {
        return result;
    }

    const auto candidates = buildTileGridCells(current_bgr.cols, current_bgr.rows, cfg);
    result.candidate_count = static_cast<int>(candidates.size());
    if (candidates.empty()) {
        return result;
    }

    if (cfg.item_tile_full_fallback_every > 0 && ctx.closed_scan_index > 0 &&
        ctx.closed_scan_index % cfg.item_tile_full_fallback_every == 0) {
        result.full_fallback = true;
        result.selected = candidates;
        return result;
    }

    const int top_k = std::max(1, cfg.item_tile_select_top_k);
    const float min_score = cfg.item_tile_select_min_score;

    std::vector<ScoredCell> scored;
    scored.reserve(candidates.size());
    for (const TileGridCell& cell : candidates) {
        ScoredCell sc;
        sc.cell = cell;
        sc.score = computeTileScore(current_bgr, ctx.baseline_bgr, cell, ctx);
        sc.forced = cfg.item_tile_force_touched &&
                    isTouchedCell(cell.row, cell.col, ctx.touched_cells);
        scored.push_back(sc);
    }

    std::sort(scored.begin(), scored.end(),
              [](const ScoredCell& a, const ScoredCell& b) { return a.score > b.score; });

    std::unordered_set<CellKey, CellKeyHash> picked;
    auto pick = [&](const ScoredCell& sc) {
        const CellKey key{sc.cell.row, sc.cell.col};
        if (picked.insert(key).second) {
            result.selected.push_back(sc.cell);
        }
    };

    for (const ScoredCell& sc : scored) {
        if (sc.forced) {
            pick(sc);
        }
    }
    for (int i = 0; i < top_k && i < static_cast<int>(scored.size()); ++i) {
        pick(scored[static_cast<size_t>(i)]);
    }
    for (const ScoredCell& sc : scored) {
        if (sc.score >= min_score) {
            pick(sc);
        }
    }

    if (result.selected.empty()) {
        for (int i = 0; i < top_k && i < static_cast<int>(scored.size()); ++i) {
            pick(scored[static_cast<size_t>(i)]);
        }
    }

    static int log_count = 0;
    if (++log_count <= 5 || log_count % 20 == 0) {
        std::cout << "[TileSelector] candidates=" << result.candidate_count
                  << " selected=" << result.selected.size()
                  << " top_k=" << top_k << " min=" << min_score
                  << " fallback=" << (result.full_fallback ? 1 : 0);
        if (!scored.empty()) {
            std::cout << " best=" << scored.front().score;
        }
        std::cout << "\n";
    }

    return result;
}

std::vector<ItemTile> buildItemTilesFromCells(const cv::Mat& full_bgr, const AppConfig& cfg,
                                              const std::vector<TileGridCell>& cells) {
    std::vector<ItemTile> tiles;
    tiles.reserve(cells.size());
    const int max_width =
        cfg.item_detect_max_width > 0 ? cfg.item_detect_max_width : cfg.detect_max_width;

    for (const TileGridCell& cell : cells) {
        ItemTile tile;
        const int w = full_bgr.cols;
        const int h = full_bgr.rows;
        const int x1 = std::max(0, cell.abs_x1);
        const int y1 = std::max(0, cell.abs_y1);
        const int x2 = std::min(w, cell.abs_x2);
        const int y2 = std::min(h, cell.abs_y2);
        if (x2 <= x1 + 32 || y2 <= y1 + 32) {
            continue;
        }

        const int crop_w = x2 - x1;
        const int crop_h = y2 - y1;
        tile.grid_row = cell.row;
        tile.grid_col = cell.col;
        tile.abs_rect = cell.absRect();
        tile.prep.map_w = crop_w;
        tile.prep.map_h = crop_h;
        tile.prep.offset_x = x1;
        tile.prep.offset_y = y1;
        tile.bgr = cropResizeBgrMaxWidth(full_bgr, x1, y1, crop_w, crop_h, max_width,
                                         cfg.rknn_rga_preprocess);
        tile.prep.detect_w = tile.bgr.cols;
        tile.prep.detect_h = tile.bgr.rows;
        finalizeDetectPrepGeometry(tile.prep);
        if (!tile.bgr.empty()) {
            tiles.push_back(std::move(tile));
        }
    }
    return tiles;
}

std::vector<ItemTile> resolveItemTilesForInfer(const cv::Mat& full_bgr, const AppConfig& cfg,
                                               const ItemTileSelectContext* ctx) {
    if (full_bgr.empty()) {
        return {};
    }

    const bool single_tile =
        cfg.item_tile_rows <= 1 && cfg.item_tile_cols <= 1;
    if (!cfg.item_tile_select_enabled || single_tile || ctx == nullptr) {
        return buildItemRoiTiles(full_bgr, cfg);
    }

    const TileSelectResult sel = selectTilesForInfer(full_bgr, *ctx, cfg);
    if (sel.full_fallback || sel.selected.empty()) {
        return buildItemRoiTiles(full_bgr, cfg);
    }
    return buildItemTilesFromCells(full_bgr, cfg, sel.selected);
}

}  // namespace fridge
