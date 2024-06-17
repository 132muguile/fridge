#include "fridge/perception/door_sensor.hpp"

#include <gpiod.h>

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <iostream>
#include <sstream>

namespace fridge {

DoorSensor::DoorSensor(const AppConfig& cfg) : cfg_(cfg) {}

DoorSensor::~DoorSensor() { release(); }

bool DoorSensor::init() {
    if (!cfg_.door_sensor_enabled) {
        return true;
    }

    release();

    std::string dev_path = cfg_.door_gpio_device;
    if (dev_path.empty()) {
        dev_path = "/dev/gpiochip" + std::to_string(cfg_.door_gpio_chip);
    }

    auto* chip = gpiod_chip_open(dev_path.c_str());
    if (!chip) {
        std::cerr << "[door] open " << dev_path << " failed: " << std::strerror(errno) << "\n"
                  << "[door] fix: sudo " << cfg_.door_gpio_setup_script
                  << "  (or run app as root)\n";
        return false;
    }

    auto* line = gpiod_chip_get_line(chip, cfg_.door_gpio_line);
    if (!line) {
        std::cerr << "[door] gpiod line " << cfg_.door_gpio_line << " unavailable\n";
        gpiod_chip_close(chip);
        return false;
    }

#ifdef GPIOD_LINE_REQUEST_FLAG_BIAS_PULL_UP
    const int flags = GPIOD_LINE_REQUEST_FLAG_BIAS_PULL_UP;
    if (gpiod_line_request_input_flags(line, "fridge_door", flags) < 0) {
#else
    if (gpiod_line_request_input(line, "fridge_door") < 0) {
#endif
        std::cerr << "[door] request input failed chip=" << cfg_.door_gpio_chip << " line="
                  << cfg_.door_gpio_line << " (busy or unavailable)\n";
        gpiod_chip_close(chip);
        return false;
    }

    chip_ = chip;
    line_ = line;
    active_ = true;

    pending_closed_ = readClosedRaw();
    pending_valid_ = true;
    pending_since_ms_ = 0;
    state_ = pending_closed_ ? DoorState::Closed : DoorState::Open;

    std::cout << "[door] GPIO" << cfg_.door_gpio_chip << " line " << cfg_.door_gpio_line
              << " debounce=" << cfg_.door_debounce_ms << "ms"
              << " initial=" << (pending_closed_ ? "closed" : "open") << "\n";
    return true;
}

bool DoorSensor::readClosedRaw() const {
    if (!line_) {
        return false;
    }
    const int v = gpiod_line_get_value(static_cast<gpiod_line*>(line_));
    if (v < 0) {
        return false;
    }
    // Pull-up input, active-high: 0 = short to GND = door closed.
    return v == 0;
}

std::optional<DoorState> DoorSensor::poll(int64_t timestamp_ms) {
    if (!active_) {
        return std::nullopt;
    }

    const bool raw_closed = readClosedRaw();
    if (!pending_valid_ || raw_closed != pending_closed_) {
        pending_closed_ = raw_closed;
        pending_valid_ = true;
        pending_since_ms_ = timestamp_ms;
        return std::nullopt;
    }

    const int debounce = std::max(0, cfg_.door_debounce_ms);
    if (timestamp_ms - pending_since_ms_ < debounce) {
        return std::nullopt;
    }

    const DoorState new_state = pending_closed_ ? DoorState::Closed : DoorState::Open;
    if (new_state == state_) {
        return std::nullopt;
    }

    state_ = new_state;
    return new_state;
}

void DoorSensor::release() {
    if (line_) {
        gpiod_line_release(static_cast<gpiod_line*>(line_));
        line_ = nullptr;
    }
    if (chip_) {
        gpiod_chip_close(static_cast<gpiod_chip*>(chip_));
        chip_ = nullptr;
    }
    active_ = false;
}

}  // namespace fridge
