cmake_minimum_required(VERSION 3.16)
project(fridge VERSION 0.2.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

list(APPEND CMAKE_MODULE_PATH "${CMAKE_SOURCE_DIR}/cmake")
include(FridgeDeps)

# ---------------------------------------------------------------------------
# Layer 1: core (types, config)
# ---------------------------------------------------------------------------
add_library(fridge_core
    src/core/config.cpp
    src/core/detect_quality.cpp
    src/core/track_associator.cpp
)
target_include_directories(fridge_core PUBLIC ${CMAKE_SOURCE_DIR}/include)

# ---------------------------------------------------------------------------
# Layer 2: runtime (RKNN NPU inference, engine abstraction)
# ---------------------------------------------------------------------------
add_library(fridge_runtime
    src/runtime/rknn/rknn_model.cpp
    src/runtime/rknn/rknn_engine.cpp
    src/runtime/npu_executor.cpp
    src/runtime/infer_pipeline_benchmark.cpp
    src/runtime/preprocess_buffer_pool.cpp
    src/runtime/postprocess_executor.cpp
    src/runtime/preprocess_executor.cpp
    src/runtime/rga_preprocess.cpp
    src/vision/debug_image_save.cpp
)
target_include_directories(fridge_runtime
    PUBLIC ${CMAKE_SOURCE_DIR}/include ${OpenCV_INCLUDE_DIRS}
)
target_link_libraries(fridge_runtime PUBLIC fridge_core ${FRIDGE_OPENCV_CORE_LIBS})
fridge_link_rknn(fridge_runtime)
fridge_link_rga(fridge_runtime)

# ---------------------------------------------------------------------------
# Layer 3: vision (decoders + detectors, depends on runtime)
# ---------------------------------------------------------------------------
add_library(fridge_vision
    src/vision/yolo_v8_decoder.cpp
    src/vision/rknn_layout_utils.cpp
    src/vision/hand_detector.cpp
    src/vision/async_hand_detector.cpp
    src/vision/async_item_detector.cpp
    src/vision/hand_box_filter.cpp
    src/vision/detect_frame_prep.cpp
    src/vision/item_detector.cpp
    src/vision/item_track_stabilizer.cpp
    src/vision/item_tile_infer.cpp
    src/vision/tile_selector.cpp
)
target_include_directories(fridge_vision PUBLIC ${CMAKE_SOURCE_DIR}/include)
target_link_libraries(fridge_vision PUBLIC fridge_runtime pthread)

# ---------------------------------------------------------------------------
# Layer 4: perception / gesture / event / inventory
# ---------------------------------------------------------------------------
add_library(fridge_perception
    src/perception/camera_source.cpp
    src/perception/http_mjpeg_server.cpp
    src/perception/jpeg_encode.cpp
    src/perception/door_sensor.cpp
)

add_library(fridge_perception_video src/perception/video_source.cpp)
target_link_libraries(fridge_perception_video PUBLIC
    fridge_perception
    ${FRIDGE_OPENCV_VIDEOIO_PATCHED}
)
add_dependencies(fridge_perception_video fridge_runtime_deps)
target_link_options(fridge_perception_video PRIVATE -Wl,--allow-shlib-undefined)
target_include_directories(fridge_perception PUBLIC ${CMAKE_SOURCE_DIR}/include ${OpenCV_INCLUDE_DIRS})
target_link_libraries(fridge_perception PUBLIC
    fridge_core
    pthread
    gpiod
    ${FRIDGE_OPENCV_CORE_LIBS}
)
fridge_link_jpeg(fridge_perception)

add_library(fridge_perception_udp src/perception/host_stream_publisher.cpp)
target_include_directories(fridge_perception_udp PUBLIC ${CMAKE_SOURCE_DIR}/include ${OpenCV_INCLUDE_DIRS})
target_link_libraries(fridge_perception_udp PUBLIC
    fridge_perception
    ${FRIDGE_OPENCV_VIDEOIO_PATCHED}
)
add_dependencies(fridge_perception_udp fridge_runtime_deps)
target_link_options(fridge_perception_udp PRIVATE -Wl,--allow-shlib-undefined)

add_library(fridge_gesture_logic
    src/gesture/hand_tracker.cpp
    src/gesture/gesture_recognizer.cpp
    src/gesture/roi_geometry.cpp
    src/gesture/track_interaction_fsm.cpp
)
target_include_directories(fridge_gesture_logic PUBLIC ${CMAKE_SOURCE_DIR}/include ${OpenCV_INCLUDE_DIRS})
target_link_libraries(fridge_gesture_logic PUBLIC fridge_core ${FRIDGE_OPENCV_CORE_LIBS}
    ${FRIDGE_OPENCV_VIDEO_LIB}
    ${FRIDGE_OPENCV_TRACKING_LIB})

add_library(fridge_inventory
    src/inventory/inventory_store.cpp
    src/inventory/item_diff.cpp
    src/inventory/item_scan_aggregate.cpp
    src/inventory/review_queue.cpp
    src/inventory/inventory_review.cpp
    src/inventory/inventory_commit.cpp
    src/inventory/manual_review.cpp
)
target_include_directories(fridge_inventory PUBLIC ${CMAKE_SOURCE_DIR}/include)
target_link_libraries(fridge_inventory PUBLIC fridge_core)

add_library(fridge_session
    src/session/hand_contact_classifier.cpp
    src/session/hand_held_infer.cpp
    src/session/hand_held_sampler.cpp
    src/session/object_interaction_tracker.cpp
    src/session/session_controller.cpp
    src/session/baseline_trust.cpp
    src/session/event_fusion.cpp
    src/session/session_event_fusion.cpp
    src/session/interaction_orchestrator.cpp
    src/session/interaction_evidence_buffer.cpp
    src/session/item_scan_scheduler.cpp
)
target_include_directories(fridge_session PUBLIC ${CMAKE_SOURCE_DIR}/include ${OpenCV_INCLUDE_DIRS})
target_link_libraries(fridge_session PUBLIC fridge_core fridge_inventory fridge_gesture_logic
    ${FRIDGE_OPENCV_CORE_LIBS})

add_library(fridge_event
    src/event/event_gate.cpp
    src/event/event_log.cpp
)
target_include_directories(fridge_event PUBLIC ${CMAKE_SOURCE_DIR}/include)
target_link_libraries(fridge_event PUBLIC fridge_core)

# removed duplicate inventory block

# ---------------------------------------------------------------------------
# Layer 5: application (business orchestration)
# ---------------------------------------------------------------------------
add_library(fridge_application
    src/application/gesture_app.cpp
    src/application/session_replay.cpp
)
target_include_directories(fridge_application PUBLIC ${CMAKE_SOURCE_DIR}/include)
target_link_libraries(fridge_application PUBLIC
    fridge_vision
    fridge_perception
    fridge_perception_video
    fridge_perception_udp
    fridge_gesture_logic
    fridge_event
    fridge_session
    fridge_inventory
    ${FRIDGE_OPENCV_CORE_LIBS}
)

# ---------------------------------------------------------------------------
# Executable
# ---------------------------------------------------------------------------
add_executable(fridge_gesture apps/fridge_gesture_main.cpp)
target_link_libraries(fridge_gesture PRIVATE fridge_application pthread)
fridge_link_opencv_display(fridge_gesture)
add_dependencies(fridge_gesture fridge_runtime_deps)

add_executable(fridge_camera_preview apps/fridge_camera_preview.cpp)
target_link_libraries(fridge_camera_preview PRIVATE fridge_application pthread)
target_link_options(fridge_camera_preview PRIVATE -Wl,--allow-shlib-undefined)
set_target_properties(fridge_camera_preview PROPERTIES
    BUILD_RPATH "${CMAKE_BINARY_DIR}/deps;${FRIDGE_OPENCV_LIB_DIR};${FRIDGE_RKNN_ROOT}/lib"
)
add_dependencies(fridge_camera_preview fridge_runtime_deps)

install(TARGETS fridge_gesture fridge_camera_preview RUNTIME DESTINATION bin)
install(DIRECTORY config/ DESTINATION share/fridge/config)
