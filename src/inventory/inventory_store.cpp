#include "fridge/inventory/inventory_store.hpp"

#include <algorithm>

namespace fridge {

void InventoryStore::applyPutInCandidate(const std::string& category, int delta) {
    for (auto& it : items_) {
        if (it.category == category) {
            it.quantity += delta;
            return;
        }
    }
    items_.push_back({category, category, delta});
}

void InventoryStore::applyTakeOutCandidate(const std::string& category, int delta) {
    for (auto& it : items_) {
        if (it.category == category) {
            it.quantity = std::max(0, it.quantity - delta);
            return;
        }
    }
}

std::vector<InventoryItem> InventoryStore::list() const { return items_; }

}  // namespace fridge
