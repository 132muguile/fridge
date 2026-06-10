#pragma once

#include "fridge/inventory/review_queue.hpp"
#include "fridge/session/interaction_types.hpp"
#include "fridge/session/session_types.hpp"

#include <optional>
#include <string>
#include <vector>

namespace fridge {

/** Typed manual commit actions — each implies distinct write permissions. */
enum class ManualCommitAction {
    Unknown = 0,
    ConfirmPutIn,
    ConfirmTakeOut,
    ConfirmNoChange,
    ConfirmBaselineInit,
    Reject,
    SyncInventory,
};

const char* manualCommitActionName(ManualCommitAction action);
ManualCommitAction manualCommitActionFromName(const std::string& name);

struct InventoryCommitPermission {
    bool may_update_confirmed_inventory = false;
    bool may_update_visual_baseline = false;
    ManualCommitAction manual_action = ManualCommitAction::Unknown;
    std::string deny_reason;
};

InventoryCommitPermission permissionForManualAction(ManualCommitAction action);
InventoryCommitPermission permissionForFusionRecord(const InteractionRecord& record);

struct ManualCommitResult {
    ManualCommitAction action = ManualCommitAction::Unknown;
    std::optional<ConfirmedInfo> confirmed;
    bool ok = false;
    std::string error;
};

/** Map UI action (confirm/put_in/take_out/reject) + queue entry → typed commit. */
ManualCommitResult resolveManualCommit(const ReviewQueueEntry& entry, const std::string& ui_action);

std::string manualCommitJsonl(ManualCommitAction action, const ReviewQueueEntry& entry,
                              const ConfirmedInfo* applied);

}  // namespace fridge
