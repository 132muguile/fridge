#include "fridge/inventory/inventory_commit.hpp"

#include <chrono>
#include <sstream>

namespace fridge {
namespace {

FridgeEventType eventTypeFromName(const std::string& name) {
    if (name == "put_in_confirmed" || name == "put_in") {
        return FridgeEventType::PutInConfirmed;
    }
    if (name == "take_out_confirmed" || name == "take_out") {
        return FridgeEventType::TakeOutConfirmed;
    }
    if (name == "baseline_initialized" || name == "baseline_init") {
        return FridgeEventType::BaselineInitialized;
    }
    if (name == "no_change") {
        return FridgeEventType::NoChange;
    }
    if (name == "scan_empty") {
        return FridgeEventType::ScanEmpty;
    }
    if (name == "scan_uncertain") {
        return FridgeEventType::ScanUncertain;
    }
    if (name == "needs_review") {
        return FridgeEventType::NeedsReview;
    }
    return FridgeEventType::None;
}

bool isNeutralConfirmedType(FridgeEventType t) {
    return t == FridgeEventType::BaselineInitialized || t == FridgeEventType::NoChange ||
           t == FridgeEventType::ScanEmpty || t == FridgeEventType::ScanUncertain;
}

ConfirmedInfo makeConfirmed(FridgeEventType type, const ReviewQueueEntry& entry, float conf) {
    ConfirmedInfo out;
    out.type = type;
    out.class_name = entry.class_name;
    out.quantity = entry.quantity > 0 ? entry.quantity : 1;
    out.confidence = conf;
    return out;
}

}  // namespace

const char* manualCommitActionName(ManualCommitAction action) {
    switch (action) {
        case ManualCommitAction::ConfirmPutIn:
            return "manual_confirm_put_in";
        case ManualCommitAction::ConfirmTakeOut:
            return "manual_confirm_take_out";
        case ManualCommitAction::ConfirmNoChange:
            return "manual_confirm_no_change";
        case ManualCommitAction::ConfirmBaselineInit:
            return "manual_confirm_baseline_init";
        case ManualCommitAction::Reject:
            return "manual_reject";
        case ManualCommitAction::SyncInventory:
            return "manual_sync_inventory";
        default:
            return "manual_unknown";
    }
}

ManualCommitAction manualCommitActionFromName(const std::string& name) {
    if (name == "manual_confirm_put_in" || name == "put_in" || name == "put") {
        return ManualCommitAction::ConfirmPutIn;
    }
    if (name == "manual_confirm_take_out" || name == "take_out" || name == "take") {
        return ManualCommitAction::ConfirmTakeOut;
    }
    if (name == "manual_confirm_no_change" || name == "no_change") {
        return ManualCommitAction::ConfirmNoChange;
    }
    if (name == "manual_confirm_baseline_init" || name == "baseline_init" ||
        name == "baseline_initialized") {
        return ManualCommitAction::ConfirmBaselineInit;
    }
    if (name == "manual_reject" || name == "reject") {
        return ManualCommitAction::Reject;
    }
    if (name == "manual_sync_inventory" || name == "sync_inventory") {
        return ManualCommitAction::SyncInventory;
    }
    return ManualCommitAction::Unknown;
}

InventoryCommitPermission permissionForManualAction(ManualCommitAction action) {
    InventoryCommitPermission perm;
    perm.manual_action = action;
    switch (action) {
        case ManualCommitAction::ConfirmPutIn:
        case ManualCommitAction::ConfirmTakeOut:
        case ManualCommitAction::SyncInventory:
            perm.may_update_confirmed_inventory = true;
            break;
        case ManualCommitAction::ConfirmBaselineInit:
        case ManualCommitAction::ConfirmNoChange:
        case ManualCommitAction::Reject:
            break;
        default:
            perm.deny_reason = "unknown_manual_action";
            break;
    }
    return perm;
}

InventoryCommitPermission permissionForFusionRecord(const InteractionRecord& record) {
    InventoryCommitPermission perm;
    if (!record.confirmed) {
        perm.deny_reason = "no_confirmed_event";
        return perm;
    }

    const FridgeEventType t = record.confirmed->type;
    if (record.fusion_decision_tier == "ignore" || isNeutralConfirmedType(t) ||
        t == FridgeEventType::OrganizeConfirmed || t == FridgeEventType::HandInterference) {
        perm.deny_reason = "neutral_fusion_outcome";
        return perm;
    }

    if (record.fusion_decision_tier == "needs_review" || t == FridgeEventType::NeedsReview) {
        perm.deny_reason = "pending_review";
        return perm;
    }

    if (record.fusion_decision_tier != "auto_confirm") {
        perm.deny_reason = "not_auto_confirm";
        return perm;
    }

    if (t == FridgeEventType::PutInConfirmed || t == FridgeEventType::TakeOutConfirmed) {
        perm.may_update_confirmed_inventory = true;
        return perm;
    }

    perm.deny_reason = "non_inventory_confirmed_type";
    return perm;
}

ManualCommitResult resolveManualCommit(const ReviewQueueEntry& entry, const std::string& ui_action) {
    ManualCommitResult result;
    if (ui_action.empty()) {
        result.error = "empty_action";
        return result;
    }

    if (ui_action == "reject") {
        result.action = ManualCommitAction::Reject;
        result.ok = true;
        return result;
    }

    if (ui_action == "put_in" || ui_action == "put") {
        if (entry.class_name.empty()) {
            result.error = "missing_class_for_put_in";
            return result;
        }
        result.action = ManualCommitAction::ConfirmPutIn;
        result.confirmed = makeConfirmed(FridgeEventType::PutInConfirmed, entry, 0.92f);
        result.ok = true;
        return result;
    }

    if (ui_action == "take_out" || ui_action == "take") {
        if (entry.class_name.empty()) {
            result.error = "missing_class_for_take_out";
            return result;
        }
        result.action = ManualCommitAction::ConfirmTakeOut;
        result.confirmed = makeConfirmed(FridgeEventType::TakeOutConfirmed, entry, 0.92f);
        result.ok = true;
        return result;
    }

    if (ui_action == "baseline_init" || ui_action == "baseline_initialized") {
        result.action = ManualCommitAction::ConfirmBaselineInit;
        result.ok = true;
        return result;
    }

    if (ui_action == "no_change") {
        result.action = ManualCommitAction::ConfirmNoChange;
        result.ok = true;
        return result;
    }

    if (ui_action != "confirm") {
        result.error = "unsupported_action";
        return result;
    }

    const FridgeEventType hinted = eventTypeFromName(entry.confirmed_type);
    if (hinted == FridgeEventType::PutInConfirmed) {
        if (entry.class_name.empty()) {
            result.error = "missing_class_for_put_in";
            return result;
        }
        result.action = ManualCommitAction::ConfirmPutIn;
        result.confirmed = makeConfirmed(FridgeEventType::PutInConfirmed, entry, 0.90f);
        result.ok = true;
        return result;
    }
    if (hinted == FridgeEventType::TakeOutConfirmed) {
        if (entry.class_name.empty()) {
            result.error = "missing_class_for_take_out";
            return result;
        }
        result.action = ManualCommitAction::ConfirmTakeOut;
        result.confirmed = makeConfirmed(FridgeEventType::TakeOutConfirmed, entry, 0.90f);
        result.ok = true;
        return result;
    }
    if (hinted == FridgeEventType::BaselineInitialized) {
        result.action = ManualCommitAction::ConfirmBaselineInit;
        result.ok = true;
        return result;
    }
    if (isNeutralConfirmedType(hinted)) {
        result.action = ManualCommitAction::ConfirmNoChange;
        result.ok = true;
        return result;
    }

    result.error = "confirm_requires_explicit_put_or_take";
    return result;
}

std::string manualCommitJsonl(ManualCommitAction action, const ReviewQueueEntry& entry,
                              const ConfirmedInfo* applied) {
    const auto now = std::chrono::system_clock::now();
    const int64_t wall_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                now.time_since_epoch())
                                .count();
    const char* type_name = manualCommitActionName(action);
    std::ostringstream os;
    os << "{\"record_type\":\"manual_review\""
       << ",\"type\":\"" << type_name << "\""
       << ",\"action\":\"" << type_name << "\""
       << ",\"queue_id\":" << entry.id << ",\"reason\":\"" << entry.reason << "\""
       << ",\"session_id\":" << entry.session_id << ",\"ts\":" << entry.timestamp_ms
       << ",\"wall_ts\":" << wall_ms;
    if (applied) {
        os << ",\"applied\":{\"type\":\"" << fridgeEventTypeName(applied->type) << "\",\"class\":\""
           << applied->class_name << "\",\"quantity\":" << applied->quantity << "}";
    }
    os << "}";
    return os.str();
}

}  // namespace fridge
