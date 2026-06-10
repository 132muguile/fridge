#include "fridge/inventory/manual_review.hpp"

#include "fridge/inventory/inventory_commit.hpp"

namespace fridge {

bool resolveManualConfirmed(const ReviewQueueEntry& entry, const std::string& action,
                            ConfirmedInfo& out) {
    const ManualCommitResult commit = resolveManualCommit(entry, action);
    if (!commit.ok || !commit.confirmed) {
        return false;
    }
    out = *commit.confirmed;
    return true;
}

std::string manualReviewJsonl(const std::string& action, const ReviewQueueEntry& entry,
                              const ConfirmedInfo* applied) {
    const ManualCommitAction typed = manualCommitActionFromName(action);
    if (typed != ManualCommitAction::Unknown) {
        return manualCommitJsonl(typed, entry, applied);
    }
    if (action == "confirm") {
        return manualCommitJsonl(ManualCommitAction::ConfirmPutIn, entry, applied);
    }
    if (action == "manual_rejected" || action == "reject") {
        return manualCommitJsonl(ManualCommitAction::Reject, entry, applied);
    }
    return manualCommitJsonl(ManualCommitAction::Unknown, entry, applied);
}

}  // namespace fridge
