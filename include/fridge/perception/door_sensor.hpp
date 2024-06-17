#pragma once

#include "fridge/core/config.hpp"
#include "fridge/session/session_types.hpp"

#include <cstdint>
#include <optional>

struct gpiod_chip;
struct gpiod_line;

namespace fridge {

/** GPIO door magnet reader (active-high input + pull-up: low = closed). */
class DoorSensor {
public:
    explicit DoorSensor(const AppConfig& cfg);
    ~DoorSensor();

    DoorSensor(const DoorSensor&) = delete;
    DoorSensor& operator=(const DoorSensor&) = delete;

    bool init();
    bool enabled() const { return cfg_.door_sensor_enabled; }
    bool active() const { return active_; }
    DoorState state() const { return state_; }

    /** Poll hardware; returns door edge when debounced state changes. */
    std::optional<DoorState> poll(int64_t timestamp_ms);

private:
    bool readClosedRaw() const;
    void release();

    AppConfig cfg_;
    gpiod_chip* chip_ = nullptr;
    gpiod_line* line_ = nullptr;
    bool active_ = false;
    DoorState state_ = DoorState::Unknown;
    bool pending_closed_ = false;
    bool pending_valid_ = false;
    int64_t pending_since_ms_ = 0;
};

}  // namespace fridge
