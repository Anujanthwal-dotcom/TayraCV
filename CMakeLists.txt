cmake_minimum_required(VERSION 3.18)
project(tayra-cv LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

add_definitions(-DNAPI_VERSION=8 -DNAPI_CPP_EXCEPTIONS)

if(NOT DEFINED TAYRACV_OPENCV_DIR OR "${TAYRACV_OPENCV_DIR}" STREQUAL "")
  set(TAYRACV_OPENCV_DIR "${CMAKE_CURRENT_SOURCE_DIR}/.opencv/install")
endif()

set(OpenCV_STATIC ON)

find_package(OpenCV REQUIRED
  COMPONENTS core flann imgproc imgcodecs videoio features2d calib3d objdetect photo video ml stitching dnn
  OPTIONAL_COMPONENTS highgui
  PATHS "${TAYRACV_OPENCV_DIR}" NO_DEFAULT_PATH)
find_package(Threads REQUIRED)

execute_process(
  COMMAND node -p "require('node-addon-api').include"
  WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
  OUTPUT_VARIABLE NODE_ADDON_API_DIR
  OUTPUT_STRIP_TRAILING_WHITESPACE
  RESULT_VARIABLE NODE_ADDON_API_RES
)
if(NOT NODE_ADDON_API_RES EQUAL 0)
  message(FATAL_ERROR "Failed to locate node-addon-api include directory")
endif()
string(REPLACE "\"" "" NODE_ADDON_API_DIR "${NODE_ADDON_API_DIR}")

set(TAYRACV_SOURCES
  "${CMAKE_CURRENT_SOURCE_DIR}/cpp/addon.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/cpp/constants.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/cpp/common/type_convert.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/cpp/core/mat_wrap.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/cpp/core/core_ops.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/cpp/imgcodecs/imgcodecs_ops.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/cpp/imgproc/imgproc_ops.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/cpp/features2d/features2d_ops.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/cpp/calib3d/calib3d_ops.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/cpp/objdetect/objdetect_ops.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/cpp/photo/photo_ops.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/cpp/video/video_ops.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/cpp/videoio/videoio_ops.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/cpp/highgui/highgui_ops.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/cpp/ml/ml_ops.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/cpp/stitching/stitching_ops.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/cpp/dnn/dnn_ops.cpp"
)

add_library(${PROJECT_NAME} SHARED ${TAYRACV_SOURCES} ${CMAKE_JS_SRC})

set_target_properties(${PROJECT_NAME} PROPERTIES
  PREFIX ""
  SUFFIX ".node"
)

target_include_directories(${PROJECT_NAME} PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/cpp"
  "${CMAKE_JS_INC}"
  "${NODE_ADDON_API_DIR}"
  ${OpenCV_INCLUDE_DIRS}
)

if(OpenCV_highgui_FOUND)
  target_compile_definitions(${PROJECT_NAME} PRIVATE TAYRACV_HAS_HIGHGUI=1)
endif()

if(MSVC)
  target_compile_definitions(${PROJECT_NAME} PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
  target_compile_options(${PROJECT_NAME} PRIVATE /EHsc /bigobj)
  set_target_properties(${PROJECT_NAME} PROPERTIES
    MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>DLL"
  )
else()
  target_compile_options(${PROJECT_NAME} PRIVATE -fexceptions -Wall -Wextra -Wno-unused-parameter)
endif()

target_link_libraries(${PROJECT_NAME} PRIVATE
  ${CMAKE_JS_LIB}
  ${OpenCV_LIBS}
  Threads::Threads
)

if(UNIX AND NOT APPLE)
  target_link_libraries(${PROJECT_NAME} PRIVATE dl)
  target_link_options(${PROJECT_NAME} PRIVATE "-Wl,--exclude-libs=ALL")
endif()

if(MSVC AND CMAKE_JS_NODELIB_DEF AND CMAKE_JS_NODELIB_TARGET)
  execute_process(
    COMMAND ${CMAKE_AR} /def:${CMAKE_JS_NODELIB_DEF} /out:${CMAKE_JS_NODELIB_TARGET} ${CMAKE_STATIC_LINKER_FLAGS}
  )
endif()
