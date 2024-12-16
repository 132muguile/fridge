#include "fridge/vision/debug_image_save.hpp"

#include <fstream>
#include <iostream>

#include <opencv2/imgproc.hpp>

namespace fridge {
namespace {

std::string ppmPathFor(const std::string& path) {
    if (path.size() >= 4 && path.compare(path.size() - 4, 4, ".jpg") == 0) {
        return path.substr(0, path.size() - 4) + ".ppm";
    }
    if (path.size() >= 5 && path.compare(path.size() - 5, 5, ".jpeg") == 0) {
        return path.substr(0, path.size() - 5) + ".ppm";
    }
    if (path.size() >= 4 && path.compare(path.size() - 4, 4, ".png") == 0) {
        return path.substr(0, path.size() - 4) + ".ppm";
    }
    if (path.size() >= 4 && path.compare(path.size() - 4, 4, ".ppm") == 0) {
        return path;
    }
    return path + ".ppm";
}

}  // namespace

bool saveDebugImage(const std::string& path, const cv::Mat& image, bool input_is_rgb) {
    if (path.empty() || image.empty() || image.type() != CV_8UC3) {
        return false;
    }

    cv::Mat rgb;
    if (input_is_rgb) {
        rgb = image.isContinuous() ? image : image.clone();
    } else {
        cv::cvtColor(image, rgb, cv::COLOR_BGR2RGB);
    }
    if (!rgb.isContinuous()) {
        rgb = rgb.clone();
    }

    const std::string out = ppmPathFor(path);
    std::ofstream f(out, std::ios::binary);
    if (!f) {
        std::cerr << "[saveDebugImage] open failed: " << out << "\n";
        return false;
    }
    f << "P6\n" << rgb.cols << " " << rgb.rows << "\n255\n";
    f.write(reinterpret_cast<const char*>(rgb.data),
            static_cast<std::streamsize>(rgb.cols * rgb.rows * 3));
    if (!f) {
        std::cerr << "[saveDebugImage] write failed: " << out << "\n";
        return false;
    }
    if (out != path) {
        std::cout << "[saveDebugImage] " << path << " -> " << out << " (PPM, no imgcodecs)\n";
    }
    return true;
}

}  // namespace fridge
