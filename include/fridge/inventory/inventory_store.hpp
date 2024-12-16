#pragma once

#include <string>
#include <vector>

namespace fridge {

struct InventoryItem {
    std::string category;
    std::string name;
    int quantity = 0;
};

class InventoryStore {
public:
    void applyPutInCandidate(const std::string& category, int delta = 1);
    void applyTakeOutCandidate(const std::string& category, int delta = 1);
    std::vector<InventoryItem> list() const;

private:
    std::vector<InventoryItem> items_;
};

}  // namespace fridge
