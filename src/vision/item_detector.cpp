#include "fridge/vision/item_detector.hpp"

#include <algorithm>
#include <chrono>
#include <fstream>
#include <iostream>

#include "fridge/runtime/npu_executor.hpp"
#include "fridge/runtime/rknn/rknn_engine.hpp"
#include "fridge/runtime/rknn_preprocess.hpp"

#include <future>
#include "fridge/vision/item_tile_infer.hpp"
#include "fridge/vision/rknn_layout_utils.hpp"
#include "fridge/vision/yolo_v8_decoder.hpp"

namespace fridge {
namespace {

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

    engine_ = createRknnEngine(cfg.item_model_path, cfg_, NpuExecutor::Priority::Item);
    ready_ = engine_ && engine_->init();
    if (ready_) {
        const auto shape = engine_->inputShape();
        bool box_major = false;
        resolveRknnBoxMajorLayout(cfg.item_rknn_output_layout, false, box_major, "ItemDetector",
                                  RknnModelLayoutFallback::FromTensor);
        std::cout << "[ItemDetector] ready model=" << cfg.item_model_path << " input="
                  << shape.width << "x" << shape.height << " classes="
                  << engine_->yoloNumClasses() << " conf>=" << cfg.item_conf_threshold
                  << " nms=" << cfg.item_nms_threshold
                  << " letterbox=" << (cfg.rknn_letterbox ? "on" : "stretch")
                  << " rgb=" << (cfg.rknn_input_rgb ? "on" : "bgr")
                  << " decode_layout=" << (box_major ? "box-major" : "ch-major") << "\n";
        const int model_nc = engine_->yoloNumClasses();
        if (model_nc > 0 && static_cast<int>(class_names_.size()) != model_nc) {
            std::cerr << "[ItemDetector] WARNING: label file has " << class_names_.size()
                      << " names but model has " << model_nc
                      << " classes — fix item_class_names_path (e.g. config/new_box_data.yaml)\n";
        }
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

bool ItemDetector::runInfer(const cv::Mat& bgr, InferOutput& output) {
    if (!enabled_ || !ready_ || bgr.empty()) {
        return false;
    }
    RknnPreprocessResult prep;
    LetterboxMeta letterbox;
    if (!preprocessFrame(bgr, prep, letterbox)) {
        return false;
    }
    auto* eng = dynamic_cast<RknnEngine*>(engine_.get());
    return eng && eng->runNpu(prep, letterbox, output);
}

bool ItemDetector::preprocessFrame(const cv::Mat& bgr, RknnPreprocessResult& prep,
                                   LetterboxMeta& letterbox) {
    if (!enabled_ || !ready_ || bgr.empty()) {
        return false;
    }
    auto* eng = dynamic_cast<RknnEngine*>(engine_.get());
    return eng && eng->preprocess(bgr, prep, letterbox);
}

std::future<bool> ItemDetector::runNpuAsync(const RknnPreprocessResult& prep,
                                            const LetterboxMeta& letterbox, InferOutput& output) {
    std::promise<bool> broken;
    broken.set_value(false);
    if (!enabled_ || !ready_) {
        return broken.get_future();
    }
    auto* eng = dynamic_cast<RknnEngine*>(engine_.get());
    if (!eng) {
        return broken.get_future();
    }
    return eng->runNpuAsync(prep, letterbox, output);
}

std::vector<ItemDetection> ItemDetector::decodeOutput(InferOutput output, int cols, int rows,
                                                       bool count_infer) {
    last_det_count_ = 0;
    last_max_score_ = 0.f;
    if (!enabled_ || !ready_) {
        return {};
    }

    std::lock_guard<std::mutex> lock(mutex_);

    applyRknnOutputLayout(output, cfg_.item_rknn_output_layout, output.yolo.box_major_layout,
                          "ItemDetector", RknnModelLayoutFallback::FromTensor);
    const LayoutScoreProbe probe = decoder_.probeLayoutScores(output);

    if (classificationChannelsDead(probe)) {
        warnRknnLayoutIssueOnce(warned_dead_conf_, "ItemDetector", cfg_.item_model_path, probe,
                                RknnLayoutIssue::DeadClassification);
        // #region agent log
        {
            std::ofstream _df("/home/cat/fridge1/logs/debug-38b5c6.log", std::ios::app);
            _df << "{\"sessionId\":\"38b5c6\",\"hypothesisId\":\"B\",\"location\":\"item_detector.cpp:dead_classification\","
                << "\"message\":\"decode skipped dead classification\",\"data\":{\"ch_major_max\":"
                << probe.ch_major_max << ",\"tensor_max\":" << probe.tensor_max << "},\"timestamp\":"
                << std::chrono::duration_cast<std::chrono::milliseconds>(
                       std::chrono::system_clock::now().time_since_epoch())
                       .count()
                << "}\n";
        }
        // #endregion
        if (count_infer) {
            ++infer_count_;
        }
        return {};
    }
    if (bogusBoxMajorScores(probe)) {
        warnRknnLayoutIssueOnce(warned_dead_conf_, "ItemDetector", cfg_.item_model_path, probe,
                                RknnLayoutIssue::BogusBoxMajor);
        // #region agent log
        {
            std::ofstream _df("/home/cat/fridge1/logs/debug-38b5c6.log", std::ios::app);
            _df << "{\"sessionId\":\"38b5c6\",\"hypothesisId\":\"B\",\"location\":\"item_detector.cpp:bogus_box_major\","
                << "\"message\":\"decode skipped bogus box-major\",\"data\":{\"ch_major_max\":"
                << probe.ch_major_max << ",\"box_major_max\":" << probe.box_major_max
                << "},\"timestamp\":"
                << std::chrono::duration_cast<std::chrono::milliseconds>(
                       std::chrono::system_clock::now().time_since_epoch())
                       .count()
                << "}\n";
        }
        // #endregion
        if (count_infer) {
            ++infer_count_;
        }
        return {};
    }

    output.yolo.box_major_layout = false;
    last_max_score_ = probe.ch_major_max;

    const float max_area = std::min(cfg_.yolo_max_area_ratio, cfg_.box_max_area_ratio);
    const int min_box_px = cfg_.item_min_box_px > 0 ? cfg_.item_min_box_px : cfg_.yolo_min_box_px;
    const auto dets = decoder_.decode(output, cols, rows, cfg_.item_conf_threshold,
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
    // #region agent log
    {
        std::ofstream _df("/home/cat/fridge1/logs/debug-38b5c6.log", std::ios::app);
        float bx1 = items.empty() ? -1.f : items.front().box.x1;
        float by1 = items.empty() ? -1.f : items.front().box.y1;
        _df << "{\"sessionId\":\"38b5c6\",\"hypothesisId\":\"B\",\"location\":\"item_detector.cpp:decodeOutput\","
            << "\"message\":\"item decode result\",\"data\":{\"cols\":" << cols << ",\"rows\":" << rows
            << ",\"max_score\":" << last_max_score_ << ",\"det_count\":" << items.size()
            << ",\"first_x1\":" << bx1 << ",\"first_y1\":" << by1 << "},\"timestamp\":"
            << std::chrono::duration_cast<std::chrono::milliseconds>(
                   std::chrono::system_clock::now().time_since_epoch())
                   .count()
            << "}\n";
    }
    // #endregion
    return items;
}

std::vector<ItemDetection> ItemDetector::detectOnMat(const cv::Mat& bgr, bool count_infer) {
    if (!enabled_ || !ready_ || bgr.empty()) {
        return {};
    }
    InferOutput output;
    if (!runInfer(bgr, output)) {
        std::cerr << "[ItemDetector] inference failed infer#" << (infer_count_ + 1) << "\n";
        return {};
    }
    return decodeOutput(std::move(output), bgr.cols, bgr.rows, count_infer);
}

bool ItemDetector::beginTiledInfer(const cv::Mat& full_bgr, TiledInferBatch& batch) {
    batch = {};
    if (!enabled_ || !ready_ || full_bgr.empty()) {
        return false;
    }

    auto* eng = dynamic_cast<RknnEngine*>(engine_.get());
    if (!eng) {
        return false;
    }

    const auto tiles = buildItemRoiTiles(full_bgr, cfg_);
    if (tiles.empty()) {
        return false;
    }

    batch.full_w = full_bgr.cols;
    batch.full_h = full_bgr.rows;
    batch.stages.reserve(tiles.size());
    for (const ItemTile& tile : tiles) {
        batch.stages.emplace_back();
        TiledInferStage& stage = batch.stages.back();
        stage.tile = tile;
        RknnPreprocessResult prep;
        LetterboxMeta letterbox;
        if (!eng->preprocess(stage.tile.bgr, prep, letterbox)) {
            batch.stages.pop_back();
            continue;
        }
        // output must live in batch.stages before runNpuAsync stores its address in the NPU queue.
        stage.npu_future = eng->runNpuAsync(prep, letterbox, stage.output);
    }
    return !batch.stages.empty();
}

std::vector<ItemDetection> ItemDetector::finishTiledDecode(TiledInferBatch& batch,
                                                             bool count_infer) {
    last_det_count_ = 0;
    last_max_score_ = 0.f;
    if (batch.stages.empty()) {
        return {};
    }

    std::vector<ItemDetection> merged;
    merged.reserve(static_cast<size_t>(cfg_.item_max_detections) * batch.stages.size());
    float batch_max = 0.f;
    int tiles_ok = 0;
    for (TiledInferStage& stage : batch.stages) {
        if (!stage.npu_future.valid() || !stage.npu_future.get()) {
            continue;
        }
        ++tiles_ok;
        auto part = decodeOutput(std::move(stage.output), stage.tile.bgr.cols, stage.tile.bgr.rows,
                                 false);
        batch_max = std::max(batch_max, last_max_score_);
        mapItemDetectionsToFullFrame(part, stage.tile.prep, batch.full_w, batch.full_h);
        merged.insert(merged.end(), part.begin(), part.end());
    }

    merged = nmsItemDetections(std::move(merged), cfg_.item_nms_threshold);
    if (static_cast<int>(merged.size()) > cfg_.item_max_detections) {
        std::sort(merged.begin(), merged.end(),
                  [](const ItemDetection& a, const ItemDetection& b) { return a.score > b.score; });
        merged.resize(static_cast<size_t>(cfg_.item_max_detections));
    }

    if (count_infer) {
        ++infer_count_;
        if (infer_count_ <= 5 || infer_count_ % 15 == 0) {
            std::cout << "[ItemDetector] tiled " << cfg_.item_tile_cols << "x" << cfg_.item_tile_rows
                      << " overlap=" << cfg_.item_tile_overlap << " tiles=" << batch.stages.size()
                      << " npu_ok=" << tiles_ok << " queued=async batch#" << infer_count_
                      << " max=" << batch_max << " dets=" << merged.size() << "\n";
        }
    }

    last_max_score_ = batch_max;
    last_det_count_ = static_cast<int>(merged.size());
    batch.stages.clear();
    return merged;
}

std::vector<ItemDetection> ItemDetector::detectTiled(const cv::Mat& full_bgr) {
    TiledInferBatch batch;
    if (!beginTiledInfer(full_bgr, batch)) {
        return {};
    }
    return finishTiledDecode(batch, true);
}

}  // namespace fridge
