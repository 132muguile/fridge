#include "fridge/inventory/item_scan_aggregate.hpp"

#include "fridge/inventory/item_diff.hpp"

#include <algorithm>
#include <iostream>

namespace fridge {

ItemScanWindowBuffer::ItemScanWindowBuffer(const AppConfig& cfg) : cfg_(cfg) {}

void ItemScanWindowBuffer::reset() {
    clusters_.clear();
    frame_count_ = 0;
}

bool ItemScanWindowBuffer::matchesCluster(const Cluster& cluster, const ItemDetection& det,
                                        float iou_thresh, float ios_thresh) {
    return rectIou(cluster.box, det.box) >= iou_thresh ||
           rectIos(cluster.box, det.box) >= ios_thresh;
}

std::string ItemScanWindowBuffer::pickWinningClass(const Cluster& cluster) {
    std::string winner;
    float best_weight = -1.f;
    int best_hits = -1;
    for (const auto& [cls, weight] : cluster.class_weight_sum) {
        const int hits = cluster.class_hit_count.count(cls) ? cluster.class_hit_count.at(cls) : 0;
        if (weight > best_weight || (weight == best_weight && hits > best_hits) ||
            (weight == best_weight && hits == best_hits && cls < winner)) {
            best_weight = weight;
            best_hits = hits;
            winner = cls;
        }
    }
    return winner.empty() ? sanitizeItemClass(cluster.class_name) : winner;
}

void ItemScanWindowBuffer::absorb(Cluster& cluster, const ItemDetection& det) {
    cluster.hit_count += 1;
    cluster.score_sum += det.score;
    cluster.max_score = std::max(cluster.max_score, det.score);
    const std::string cls = sanitizeItemClass(det.class_name);
    cluster.class_weight_sum[cls] += det.score;
    cluster.class_hit_count[cls] += 1;
    cluster.class_name = pickWinningClass(cluster);
    if (cluster.hit_count <= 1) {
        cluster.box = det.box;
        return;
    }
    const float w = det.score / std::max(0.01f, cluster.score_sum);
    cluster.box.x1 = cluster.box.x1 * (1.f - w) + det.box.x1 * w;
    cluster.box.y1 = cluster.box.y1 * (1.f - w) + det.box.y1 * w;
    cluster.box.x2 = cluster.box.x2 * (1.f - w) + det.box.x2 * w;
    cluster.box.y2 = cluster.box.y2 * (1.f - w) + det.box.y2 * w;
}

ItemDetection ItemScanWindowBuffer::toDetection(const Cluster& cluster) {
    ItemDetection det;
    det.class_name = cluster.class_name;
    det.box = cluster.box;
    det.score = cluster.hit_count > 0 ? cluster.score_sum / static_cast<float>(cluster.hit_count)
                                        : cluster.max_score;
    return det;
}

void ItemScanWindowBuffer::pushFrame(const std::vector<ItemDetection>& items) {
    ++frame_count_;
    const float iou = cfg_.item_diff_iou_thresh;
    const float ios = cfg_.item_scan_match_ios_thresh > 0.f ? cfg_.item_scan_match_ios_thresh
                                                            : cfg_.item_tile_ios_threshold;
    for (const auto& det : items) {
        if (det.class_name.empty() || det.score < cfg_.item_draw_min_score) {
            continue;
        }
        int best = -1;
        float best_ov = 0.f;
        for (size_t i = 0; i < clusters_.size(); ++i) {
            if (!matchesCluster(clusters_[i], det, iou, ios)) {
                continue;
            }
            const float ov = std::max(rectIou(clusters_[i].box, det.box),
                                      rectIos(clusters_[i].box, det.box));
            if (ov > best_ov) {
                best_ov = ov;
                best = static_cast<int>(i);
            }
        }
        if (best >= 0) {
            absorb(clusters_[static_cast<size_t>(best)], det);
            continue;
        }
        Cluster c;
        c.box = det.box;
        c.hit_count = 1;
        c.score_sum = det.score;
        c.max_score = det.score;
        const std::string cls = sanitizeItemClass(det.class_name);
        c.class_weight_sum[cls] = det.score;
        c.class_hit_count[cls] = 1;
        c.class_name = pickWinningClass(c);
        clusters_.push_back(std::move(c));
    }
}

std::vector<ItemDetection> ItemScanWindowBuffer::finalizeStable() const {
    std::vector<ItemDetection> out;
    out.reserve(clusters_.size());
    const int min_hits = std::max(1, cfg_.item_scan_cluster_min_hits);
    const float min_avg = cfg_.item_scan_cluster_min_avg_conf;
    const float min_max = cfg_.item_scan_cluster_min_max_conf;

    int kept = 0;
    int rejected = 0;
    for (const auto& cluster : clusters_) {
        const float avg =
            cluster.hit_count > 0 ? cluster.score_sum / static_cast<float>(cluster.hit_count) : 0.f;
        if (cluster.hit_count < min_hits || avg < min_avg || cluster.max_score < min_max) {
            ++rejected;
            continue;
        }
        out.push_back(toDetection(cluster));
        ++kept;
    }

    std::sort(out.begin(), out.end(), [](const ItemDetection& a, const ItemDetection& b) {
        if (a.class_name != b.class_name) {
            return a.class_name < b.class_name;
        }
        return a.score > b.score;
    });

    std::cout << "[item_scan_agg] frames=" << frame_count_ << " clusters=" << clusters_.size()
              << " stable=" << kept << " rejected=" << rejected << " min_hits=" << min_hits
              << " min_avg=" << min_avg << " min_max=" << min_max << "\n";
    return out;
}

}  // namespace fridge
