# Third-party paths for RK3566 edge build
set(FRIDGE_RKNN_ROOT "${CMAKE_SOURCE_DIR}/third_party/rknn" CACHE PATH "RKNN SDK")
set(FRIDGE_RGA_ROOT "" CACHE PATH "librga SDK root (include + lib)")
set(FRIDGE_OPENCV_ROOT "${CMAKE_SOURCE_DIR}/third_party/opencv" CACHE PATH "OpenCV SDK")

if(NOT EXISTS "${FRIDGE_RKNN_ROOT}/include/rknn_api.h")
    set(FRIDGE_RKNN_ROOT "${CMAKE_SOURCE_DIR}/../my_rk_demo/third_party/rknn")
endif()
if(NOT EXISTS "${FRIDGE_OPENCV_ROOT}/lib/cmake/opencv4/OpenCVConfig.cmake")
    set(FRIDGE_OPENCV_ROOT "${CMAKE_SOURCE_DIR}/../my_rk_demo/third_party/opencv4-1")
endif()

set(OpenCV_DIR "${FRIDGE_OPENCV_ROOT}/lib/cmake/opencv4")
find_package(OpenCV REQUIRED)
set(FRIDGE_OPENCV_LIB_DIR "${FRIDGE_OPENCV_ROOT}/lib")
set(FRIDGE_OPENCV_CORE_LIBS
    ${FRIDGE_OPENCV_LIB_DIR}/libopencv_core.so
    ${FRIDGE_OPENCV_LIB_DIR}/libopencv_imgproc.so
)
set(FRIDGE_OPENCV_VIDEO_LIB ${FRIDGE_OPENCV_LIB_DIR}/libopencv_video.so)
set(FRIDGE_OPENCV_TRACKING_LIB "")
if(EXISTS "${FRIDGE_OPENCV_LIB_DIR}/libopencv_tracking.so")
    set(FRIDGE_OPENCV_TRACKING_LIB "${FRIDGE_OPENCV_LIB_DIR}/libopencv_tracking.so")
endif()
set(FRIDGE_OPENCV_VIDEOIO_PATCHED "${CMAKE_BINARY_DIR}/deps/libopencv_videoio.so")
set(FRIDGE_OPENCV_HIGHGUI_PATCHED "${CMAKE_BINARY_DIR}/deps/libopencv_highgui.so")
set(FRIDGE_OPENCV_UI_LIBS
    ${FRIDGE_OPENCV_VIDEOIO_PATCHED}
    ${FRIDGE_OPENCV_HIGHGUI_PATCHED}
    ${FRIDGE_OPENCV_CORE_LIBS}
)
set(FRIDGE_OPENCV_CAPTURE_LIBS
    ${FRIDGE_OPENCV_VIDEOIO_PATCHED}
    ${FRIDGE_OPENCV_HIGHGUI_PATCHED}
    ${FRIDGE_OPENCV_CORE_LIBS}
)

function(fridge_link_rknn target)
    target_include_directories(${target} PUBLIC ${FRIDGE_RKNN_ROOT}/include)
    target_link_libraries(${target} PUBLIC ${FRIDGE_RKNN_ROOT}/lib/librknnrt.so)
    set_target_properties(${target} PROPERTIES
        BUILD_RPATH "${FRIDGE_RKNN_ROOT}/lib"
        INSTALL_RPATH "${FRIDGE_RKNN_ROOT}/lib"
    )
endfunction()

function(fridge_resolve_rga)
    if(FRIDGE_RGA_ROOT AND EXISTS "${FRIDGE_RGA_ROOT}/include/im2d.h")
        set(FRIDGE_RGA_INCLUDE "${FRIDGE_RGA_ROOT}/include" PARENT_SCOPE)
        if(EXISTS "${FRIDGE_RGA_ROOT}/lib/librga.so")
            set(FRIDGE_RGA_LIB "${FRIDGE_RGA_ROOT}/lib/librga.so" PARENT_SCOPE)
        else()
            set(FRIDGE_RGA_LIB "${FRIDGE_RGA_ROOT}/lib/librga.a" PARENT_SCOPE)
        endif()
        return()
    endif()
    if(EXISTS "/usr/include/rga/im2d.h")
        set(FRIDGE_RGA_INCLUDE "/usr/include/rga" PARENT_SCOPE)
        set(FRIDGE_RGA_LIB "rga" PARENT_SCOPE)
        return()
    endif()
    set(_FRIDGE_RGA_FALLBACK "${CMAKE_SOURCE_DIR}/../my_rk_demo/third_party/rga")
    if(EXISTS "${_FRIDGE_RGA_FALLBACK}/include/im2d.h")
        set(FRIDGE_RGA_INCLUDE "${_FRIDGE_RGA_FALLBACK}/include" PARENT_SCOPE)
        set(FRIDGE_RGA_LIB "${_FRIDGE_RGA_FALLBACK}/lib/librga.so" PARENT_SCOPE)
        return()
    endif()
    message(FATAL_ERROR "librga not found; set FRIDGE_RGA_ROOT")
endfunction()

function(fridge_link_rga target)
    fridge_resolve_rga()
    target_include_directories(${target} PUBLIC ${FRIDGE_RGA_INCLUDE})
    target_link_libraries(${target} PUBLIC ${FRIDGE_RGA_LIB})
endfunction()

function(fridge_link_opencv_runtime target)
    add_dependencies(${target} fridge_runtime_deps)
    target_link_libraries(${target} PRIVATE ${FRIDGE_OPENCV_VIDEOIO_PATCHED} ${FRIDGE_OPENCV_CORE_LIBS})
    target_link_options(${target} PRIVATE -Wl,--allow-shlib-undefined)
    set_target_properties(${target} PROPERTIES
        BUILD_RPATH "${CMAKE_BINARY_DIR}/deps;${FRIDGE_OPENCV_LIB_DIR};${FRIDGE_RKNN_ROOT}/lib"
    )
endfunction()

# 本地 imshow 时需要 patched highgui（已去掉 imgcodecs 依赖）
function(fridge_link_opencv_display target)
    fridge_link_opencv_runtime(${target})
    target_link_libraries(${target} PRIVATE ${FRIDGE_OPENCV_HIGHGUI_PATCHED})
endfunction()

function(fridge_link_jpeg target)
    find_package(JPEG REQUIRED)
    target_link_libraries(${target} PRIVATE JPEG::JPEG)
endfunction()

# Symlink libdc1394.so.22 / libav*.so.58 for bundled OpenCV 4.10
add_custom_target(fridge_runtime_deps ALL
    COMMAND "${CMAKE_SOURCE_DIR}/tools/setup_runtime_deps.sh" "${CMAKE_BINARY_DIR}"
    WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
    COMMENT "Preparing OpenCV runtime compatibility symlinks"
)
