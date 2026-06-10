#pragma once

#include "fridge/core/config.hpp"
#include "fridge/session/session_types.hpp"

#include <map>
#include <string>
#include <vector>

namespace fridge {

/** Multi-frame item scan aggregator: spatial IoU/IOS clusters + class vote, hit/avg/max gates. */
class ItemScanWindowBuffer {
public:
    explicit ItemScanWindowBuffer(const AppConfig& cfg);

    void reset();
    void pushFrame(const std::vector<ItemDetection>& items);
    std::vector<ItemDetection> finalizeStable() const;

    int frameCount() const { return frame_count_; }
    int clusterCount() const { return static_cast<int>(clusters_.size()); }

private:
    struct Cluster {
        std::string class_name;
        Rect2f box{};
        int hit_count = 0;
        float score_sum = 0.f;
        float max_score = 0.f;
        std::map<std::string, float> class_weight_sum;
        std::map<std::string, int> class_hit_count;
    };

    AppConfig cfg_;
    std::vector<Cluster> clusters_;
    int frame_count_ = 0;

    static bool matchesCluster(const Cluster& cluster, const ItemDetection& det,
                               float iou_thresh, float ios_thresh);
    static void absorb(Cluster& cluster, const ItemDetection& det);
    static std::string pickWinningClass(const Cluster& cluster);
    static ItemDetection toDetection(const Cluster& cluster);
};

}  // namespace fridge
