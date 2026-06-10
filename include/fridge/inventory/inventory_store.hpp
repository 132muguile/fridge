#pragma once

#include "fridge/core/config.hpp"
#include "fridge/session/interaction_types.hpp"

#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace fridge {

struct PendingAction {
    FridgeEventType intent = FridgeEventType::None;
    std::string class_name;
    int quantity = 1;
    int session_id = 0;
    int64_t timestamp_ms = 0;
};

struct ClosedBaselineResult {
    std::vector<ConfirmedInfo> confirmed_from_pending;
    std::vector<ItemCountDelta> observation_deltas;
    int pending_remaining = 0;
    bool session_had_hand = false;
};

struct ConfirmedEventSummary {
    FridgeEventType type = FridgeEventType::None;
    std::string class_name;
    int quantity = 0;
    float confidence = 0.f;
    int64_t timestamp_ms = 0;
    int64_t wall_ts_ms = 0;
    int session_id = 0;
};

class InventoryStore {
public:
    explicit InventoryStore(const AppConfig& cfg);

    bool load(const std::string& path);
    bool save() const;

    /** Returns false if take would drive quantity negative (caller should queue review). */
    bool tryApplyConfirmed(const ConfirmedInfo& confirmed, int64_t timestamp_ms, int session_id,
                           std::vector<ItemCountDelta>& inventory_delta_out);
    void applyConfirmed(const ConfirmedInfo& confirmed, int64_t timestamp_ms, int session_id,
                        std::vector<ItemCountDelta>& inventory_delta_out);
    void addNeedsReview(const InteractionRecord& record);
    void dropPendingReview(int session_id, int64_t timestamp_ms);
    void addPendingAction(int session_id, int64_t timestamp_ms, const ConfirmedInfo& pending);

    /** Conservative closed-door observation confirmation-only (no deduction). */
    ClosedBaselineResult applyClosedObservation(const std::vector<ItemDetection>& scan,
                                                int64_t timestamp_ms, bool session_had_hand);

    /** Visual baseline only — never mutates confirmed inventory quantities. */
    void updateVisualBaseline(const std::vector<ItemDetection>& scan);

    /** Lightweight: only confirm pending actions from scan, no inventory mutations. */
    void confirmPendingFromClosedScanOnly(const std::vector<ItemDetection>& scan);

    std::vector<InventoryItem> list() const;
    const std::vector<InteractionRecord>& pendingReview() const { return pending_review_; }
    const std::vector<PendingAction>& pendingActions() const { return pending_actions_; }
    const std::vector<ConfirmedEventSummary>& recentConfirmed() const {
        return recent_confirmed_;
    }
    int pendingReviewCount() const { return static_cast<int>(pending_review_.size()); }
    int pendingActionCount() const { return static_cast<int>(pending_actions_.size()); }
    int totalPendingCount() const {
        return pendingReviewCount() + pendingActionCount();
    }
    std::string itemsJson() const;
    std::string recentConfirmedJson() const;

private:
    InventoryItem* findItem(const std::string& category);
    const InventoryItem* findItem(const std::string& category) const;
    void touchItem(const std::string& category, int delta, int64_t timestamp_ms,
                   std::vector<ItemCountDelta>& inventory_delta_out, float confidence_after,
                   const char* source);
    void pushRecentConfirmed(const ConfirmedInfo& confirmed, int64_t timestamp_ms, int session_id);
    void confirmPendingFromObservation(const std::map<std::string, int>& prev_counts,
                                       const std::map<std::string, int>& observed,
                                       int64_t timestamp_ms, ClosedBaselineResult& out);
    void applyPositiveObservation(const std::string& cls, int observed_qty, int64_t timestamp_ms,
                                  std::vector<ItemCountDelta>& deltas);
    void applyNegativeObservation(InventoryItem& it, bool session_had_hand, int64_t timestamp_ms,
                                  std::vector<ItemCountDelta>& deltas);
    void syncItemQuantity(const std::string& cls, int observed_qty, int64_t timestamp_ms,
                          std::vector<ItemCountDelta>& deltas);

    const AppConfig& cfg_;
    std::string path_;
    std::vector<InventoryItem> items_;
    std::vector<InteractionRecord> pending_review_;
    std::vector<PendingAction> pending_actions_;
    std::vector<ItemDetection> last_closed_baseline_;
    std::map<std::string, int> new_class_seen_streak_;
    std::vector<ConfirmedEventSummary> recent_confirmed_;
    static constexpr size_t kMaxRecentConfirmed = 12;
};

}  // namespace fridge
