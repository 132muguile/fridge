// 推流 + 手部检测 + 出入状态（与 hand_fridge 流程一致）
// 推荐：../tools/fridge_run.sh fridge_gesture --config ../config/default.json --stream

#include "fridge/application/gesture_app.hpp"
#include "fridge/core/config.hpp"
#include "fridge/core/types.hpp"

#include <iostream>

#include <opencv2/core.hpp>

namespace {
bool parseIntArg(const std::string& s, int& out) {
    try {
        size_t n = 0;
        const int v = std::stoi(s, &n);
        if (n != s.size()) {
            return false;
        }
        out = v;
        return true;
    } catch (...) {
        return false;
    }
}
}  // namespace

int main(int argc, char** argv) {
    fridge::AppConfig cfg;
    std::string config_path = "config/default.json";
    std::string cli_device;
    int cli_camera = -1;
    std::string cli_model;
    bool cli_stream = false;
    int cli_http_port = -1;
    bool cli_no_display = false;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--config" && i + 1 < argc) {
            config_path = argv[++i];
        } else if (arg == "--device" && i + 1 < argc) {
            cli_device = argv[++i];
        } else if (arg == "--camera" && i + 1 < argc) {
            if (!parseIntArg(argv[++i], cli_camera)) {
                std::cerr << "[error] invalid --camera\n";
                return 1;
            }
        } else if (arg == "--model" && i + 1 < argc) {
            cli_model = argv[++i];
        } else if (arg == "--stream") {
            cli_stream = true;
        } else if (arg == "--http-port" && i + 1 < argc) {
            if (!parseIntArg(argv[++i], cli_http_port)) {
                std::cerr << "[error] invalid --http-port\n";
                return 1;
            }
        } else if (arg == "--no-display") {
            cli_no_display = true;
        }
    }

    if (!fridge::loadAppConfig(config_path, cfg)) {
        std::cerr << "[warn] config not loaded: " << config_path << "\n";
    } else {
        fridge::logLoadedConfig(config_path, cfg);
    }
    if (!cli_device.empty()) cfg.camera_device = cli_device;
    if (cli_camera >= 0) {
        cfg.camera_index = cli_camera;
        cfg.camera_id = cli_camera;
    }
    if (!cli_model.empty()) cfg.model_path = cli_model;
    if (cli_stream) cfg.stream_enabled = true;
    if (cli_http_port > 0) cfg.stream_http_port = cli_http_port;
    if (cli_no_display) cfg.show_window = false;

    cfg.infer_enabled = true;
    if (cfg.stream_enabled) {
        cfg.show_window = false;
    }

    fridge::GestureApp app(cfg);
    if (!app.init()) {
        std::cerr << "[error] init failed (camera + RKNN model)\n";
        return 1;
    }

    app.setEventCallback([](const fridge::FridgeEvent& e) {
        std::cout << "[event] " << fridge::fridgeEventTypeName(e.type) << " gesture="
                  << fridge::gestureTypeName(e.gesture) << " conf=" << e.confidence
                  << " track=" << e.track_id << std::endl;
    });

    std::cout << "[preview] HTTP stream only (no local window). Browser: http://<ip>:"
              << cfg.stream_http_port << "/\n";

    cv::Mat vis;
    while (true) {
        if (!app.runOnce(vis)) {
            break;
        }
    }

    app.shutdown();
    return 0;
}
