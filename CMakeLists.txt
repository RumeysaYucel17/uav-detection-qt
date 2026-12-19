cmake_minimum_required(VERSION 3.21)
project(uav_detection_qt VERSION 1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_AUTOMOC ON)

find_package(Qt6 REQUIRED COMPONENTS Widgets Multimedia)

# ONNX Runtime (DirectML build from NuGet: Microsoft.ML.OnnxRuntime.DirectML)
set(ONNXRUNTIME_DIR "" CACHE PATH "Extracted Microsoft.ML.OnnxRuntime.DirectML package")
set(DIRECTML_DIR "" CACHE PATH "Extracted Microsoft.AI.DirectML package (optional, newer DirectML.dll)")
if(NOT ONNXRUNTIME_DIR)
    message(FATAL_ERROR "Set -DONNXRUNTIME_DIR=<path to extracted onnxruntime package>")
endif()
set(ORT_INCLUDE "${ONNXRUNTIME_DIR}/build/native/include")
set(ORT_BIN "${ONNXRUNTIME_DIR}/runtimes/win-x64/native")

add_library(detector STATIC src/Detector.cpp src/Detector.h)
target_include_directories(detector PUBLIC src ${ORT_INCLUDE})
target_link_libraries(detector PUBLIC Qt6::Gui "${ORT_BIN}/onnxruntime.lib")

qt_add_executable(uav_detection_qt WIN32
    src/main.cpp
    src/MainWindow.cpp src/MainWindow.h
    src/InferenceWorker.cpp src/InferenceWorker.h
)
target_link_libraries(uav_detection_qt PRIVATE detector Qt6::Widgets Qt6::Multimedia)

qt_add_executable(uav_bench src/bench_main.cpp)
target_link_libraries(uav_bench PRIVATE detector)

# Copy ONNX Runtime / DirectML DLLs and the model next to the executables
foreach(tgt uav_detection_qt uav_bench)
    add_custom_command(TARGET ${tgt} POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different "${ORT_BIN}/onnxruntime.dll" $<TARGET_FILE_DIR:${tgt}>
        COMMAND ${CMAKE_COMMAND} -E copy_if_different "${ORT_BIN}/onnxruntime_providers_shared.dll" $<TARGET_FILE_DIR:${tgt}>)
    if(DIRECTML_DIR)
        add_custom_command(TARGET ${tgt} POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different "${DIRECTML_DIR}/bin/x64-win/DirectML.dll" $<TARGET_FILE_DIR:${tgt}>)
    endif()
endforeach()
add_custom_command(TARGET uav_detection_qt POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_directory "${CMAKE_SOURCE_DIR}/models" "$<TARGET_FILE_DIR:uav_detection_qt>/models")
