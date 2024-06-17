#pragma once

#include <future>
#include <vector>

#include <opencv2/core.hpp>

#include "fridge/runtime/infer_output.hpp"
#include "fridge/vision/item_tile_infer.hpp"

namespace fridge {

struct TiledInferStage {
    ItemTile tile;
    InferOutput output;
    std::future<bool> npu_future;
};

/** NPU jobs queued; decode pending until finishTiledDecode(). */
struct TiledInferBatch {
    std::vector<TiledInferStage> stages;
    int full_w = 0;
    int full_h = 0;
};

}  // namespace fridge
