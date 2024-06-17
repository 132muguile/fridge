#include "fridge/vision/item_detector.hpp"

#include <algorithm>
#include <fstream>
#include <iostream>

#include "fridge/runtime/rknn/rknn_engine.hpp"
#include "fridge/vision/item_tile_infer.hpp"
#include "fridge/vision/yolo_v8_decoder.hpp"

namespace fridge {
namespace {

bool layoutFromConfig(const std::string& mode, bool model_box_major, bool& box_major_out) {
    if (mode == "box-major" || mode == "box_major") {
        box_major_out = true;
        return true;
    }
    if (mode == "ch-major" || mode == "ch_major") {
        box_major_out = false;
        return true;
    }
    if (mode == "model" || mode.empty()) {
        box_major_out = model_box_major;
        return true;
    }
    std::cerr << "[ItemDetector] unknown item_rknn_output_layout=" << mode
              << " use box-major or ch-major\n";
    return false;
}

void applyOutputLayoutOverride(InferOutput& output, const std::string& layout_mode) {
    bool box_major = output.yolo.box_major_layout;
    if (layoutFromConfig(layout_mode, output.yolo.box_major_layout, box_major)) {
        output.yolo.box_major_layout = box_major;
    }
}

bool classificationChannelsDead(const LayoutScoreProbe& probe) {
    return probe.ch_major_max <= 1e-6f && probe.tensor_max > 1.5f;
}

bool bogusBoxMajorScores(const LayoutScoreProbe& probe) {
    return probe.ch_major_max <= 1e-6f && probe.box_major_max > 0.5f;
}

std::string trimCopy(const std::string& s) {
    size_t start = 0;
    while (start < s.size() && (s[start] == ' ' || s[start] == '\t' || s[start] == '\r')) {
        ++start;
    }
    size_t end = s.size();
    while (end > start && (s[end - 1] == ' ' || s[end - 1] == '\t' || s[end - 1] == '\r')) {
        --end;
    }
    return s.substr(start, end - start);
}

std::string unquoteToken(std::string token) {
    token = trimCopy(token);
    if (token.size() >= 2 &&
        ((token.front() == '\'' && token.back() == '\'') ||
         (token.front() == '"' && token.back() == '"'))) {
        token = token.substr(1, token.size() - 2);
    }
    return token;
}

std::vector<std::string> parseYamlNamesLine(const std::string& line) {
    const size_t bracket = line.find('[');
    const size_t close = line.rfind(']');
    if (bracket == std::string::npos || close == std::string::npos || close <= bracket) {
        return {};
    }
    std::vector<std::string> names;
    std::string body = line.substr(bracket + 1, close - bracket - 1);
    size_t pos = 0;
    while (pos < body.size()) {
        const size_t comma = body.find(',', pos);
        const std::string token = body.substr(pos, comma == std::string::npos ? std::string::npos
                                                                              : comma - pos);
        const std::string name = unquoteToken(token);
        if (!name.empty()) {
            names.push_back(name);
        }
        if (comma == std::string::npos) {
            break;
        }
        pos = comma + 1;
    }
    return names;
}

std::vector<std::string> loadClassNames(const std::string& path) {
    std::vector<std::string> names;
    if (path.empty()) {
        return names;
    }
    std::ifstream file(path);
    if (!file) {
        std::cerr << "[ItemDetector] class names file not found: " << path << "\n";
        return names;
    }

    std::string line;
    while (std::getline(file, line)) {
        const std::string trimmed = trimCopy(line);
        if (trimmed.empty() || trimmed[0] == '#') {
            continue;
        }
        if (trimmed.rfind("names:", 0) == 0) {
            names = parseYamlNamesLine(trimmed);
            if (!names.empty()) {
                break;
            }
        }
    }

    if (names.empty()) {
        file.clear();
        file.seekg(0, std::ios::beg);
        while (std::getline(file, line)) {
            const std::string trimmed = trimCopy(line);
            if (!trimmed.empty() && trimmed[0] != '#') {
                names.push_back(trimmed);
            }
        }
    }

    if (!names.empty()) {
        std::cout << "[ItemDetector] loaded " << names.size() << " class names from " << path
                  << " (first=" << names.front() << " last=" << names.back() << ")\n";
    }
    return names;
}

}  // namespace

bool ItemDetector::init(const AppConfig& cfg) {
    cfg_ = cfg;
    enabled_ = cfg.item_detector_enabled;
    ready_ = false;
    class_names_ = loadClassNames(cfg.item_class_names_path);

    if (!enabled_) {
        return true;
    }
    if (cfg.item_model_path.empty()) {
        std::cerr << "[ItemDetector] item_model_path is empty\n";
        return false;
    }

    engine_ = createRknnEngine(cfg.item_model_path, cfg_);
    ready_ = engine_ && engine_->init();
    if (ready_) {
        const auto shape = engine_->inputShape();
        bool box_major = false;
        layoutFromConfig(cfg.item_rknn_output_layout, false, box_major);
        std::cout << "[ItemDetector] ready model=" << cfg.item_model_path << " input="
                  << shape.width << "x" << shape.height << " conf>=" << cfg.item_conf_threshold
                  << " nms=" << cfg.item_nms_threshold
                  << " letterbox=" << (cfg.rknn_letterbox ? "on" : "stretch")
                  << " rgb=" << (cfg.rknn_input_rgb ? "on" : "bgr")
                  << " decode_layout=" << (box_major ? "box-major" : "ch-major") << "\n";
    } else {
        std::cerr << "[ItemDetector] init failed for " << cfg.item_model_path << "\n";
    }
    return ready_;
}

std::string ItemDetector::className(int class_id) const {
    if (class_id >= 0 && class_id < static_cast<int>(class_names_.size()) &&
        !class_names_[static_cast<size_t>(class_id)].empty()) {
        return class_names_[static_cast<size_t>(class_id)];
    }
    return "class_" + std::to_string(class_id);
}

std::vector<ItemDetection> ItemDetector::detect(const cv::Mat& bgr) {
    return detectOnMat(bgr, true);
}

std::vector<ItemDetection> ItemDetector::detectOnMat(const cv::Mat& bgr, bool count_infer) {
    last_det_count_ = 0;
    last_max_score_ = 0.f;
    if (!enabled_ || !ready_ || bgr.empty()) {
        return {};
    }

    InferOutput output;
    if (!engine_->run(bgr, output)) {
        std::cerr << "[ItemDetector] inference failed infer#" << (infer_count_ + 1) << "\n";
        return {};
    }

    applyOutputLayoutOverride(output, cfg_.item_rknn_output_layout);
    const LayoutScoreProbe probe = decoder_.probeLayoutScores(output);

    if (classificationChannelsDead(probe) || bogusBoxMajorScores(probe)) {
        if (!warned_dead_conf_) {
            warned_dead_conf_ = true;
            std::cerr << "[ItemDetector] *** RKNN classification channels are ALL ZERO (ch4+) "
                         "while box channels have data (tensor_max=" << probe.tensor_max
                         << "). The model '" << cfg_.item_model_path
                         << "' is mis-converted: do NOT use box-major (it reads coords as scores "
                         "and causes fake apple 1.00). Re-export the .rknn with classification "
                         "branch intact; verify ONNX class scores with onnxruntime first.\n";
        }
        if (count_infer) {
            ++infer_count_;
        }
        return {};
    }

    output.yolo.box_major_layout = false;
    last_max_score_ = probe.ch_major_max;

    const float max_area = std::min(cfg_.yolo_max_area_ratio, cfg_.box_max_area_ratio);
    const int min_box_px = cfg_.item_min_box_px > 0 ? cfg_.item_min_box_px : cfg_.yolo_min_box_px;
    const auto dets = decoder_.decode(output, bgr.cols, bgr.rows, cfg_.item_conf_threshold,
                                      cfg_.item_nms_threshold, min_box_px,
                                      cfg_.yolo_min_area_ratio, max_area, cfg_.item_rknn_bbox_format,
                                      cfg_.item_max_detections);

    std::vector<ItemDetection> items;
    items.reserve(dets.size());
    for (const auto& d : dets) {
        ItemDetection item;
        item.class_name = className(d.class_id);
        item.score = d.score;
        item.box = {d.x1, d.y1, d.x2, d.y2};
        items.push_back(std::move(item));
    }

    if (count_infer) {
        ++infer_count_;
        if (infer_count_ <= 5 || infer_count_ % 30 == 0) {
            std::cout << "[ItemDetector] infer#" << infer_count_ << " layout=ch-major"
                      << " max=" << last_max_score_ << " dets=" << items.size() << "\n";
        }
    }

    last_det_count_ = static_cast<int>(items.size());
    return items;
}

std::vector<ItemDetection> ItemDetector::detectTiled(const cv::Mat& full_bgr) {
    last_det_count_ = 0;
    last_max_score_ = 0.f;
    if (!enabled_ || !ready_ || full_bgr.empty()) {
        return {};
    }

    const auto tiles = buildItemRoiTiles(full_bgr, cfg_);
    if (tiles.empty()) {
        return {};
    }

    std::vector<ItemDetection> merged;
    merged.reserve(static_cast<size_t>(cfg_.item_max_detections) * tiles.size());
    float batch_max = 0.f;
    for (const ItemTile& tile : tiles) {
        std::vector<ItemDetection> part = detectOnMat(tile.bgr, false);
        batch_max = std::max(batch_max, last_max_score_);
        mapItemDetectionsToFullFrame(part, tile.prep, full_bgr.cols, full_bgr.rows);
        merged.insert(merged.end(), part.begin(), part.end());
    }

    merged = nmsItemDetections(std::move(merged), cfg_.item_nms_threshold);
    if (static_cast<int>(merged.size()) > cfg_.item_max_detections) {
        std::sort(merged.begin(), merged.end(),
                  [](const ItemDetection& a, const ItemDetection& b) { return a.score > b.score; });
        merged.resize(static_cast<size_t>(cfg_.item_max_detections));
    }

    ++infer_count_;
    last_max_score_ = batch_max;
    last_det_count_ = static_cast<int>(merged.size());

    if (infer_count_ <= 5 || infer_count_ % 15 == 0) {
        std::cout << "[ItemDetector] tiled " << cfg_.item_tile_cols << "x" << cfg_.item_tile_rows
                  << " overlap=" << cfg_.item_tile_overlap << " tiles=" << tiles.size()
                  << " batch#" << infer_count_ << " max=" << last_max_score_
                  << " dets=" << last_det_count_ << "\n";
    }

    return merged;
}

}  // namespace fridge
