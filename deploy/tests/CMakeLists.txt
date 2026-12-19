cmake_minimum_required(VERSION 3.12)
project(go2_bridge_tests LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
find_package(Threads REQUIRED)
find_package(yaml-cpp REQUIRED)
find_package(spdlog REQUIRED)
enable_testing()

foreach(test IN ITEMS external_velocity policy_catalog motion_recording)
  add_executable(${test}_test ${test}_test.cpp)
  target_include_directories(${test}_test PRIVATE ../include ../thirdparty)
  target_compile_options(${test}_test PRIVATE -UNDEBUG)
  target_link_libraries(${test}_test PRIVATE Threads::Threads yaml-cpp)
  add_test(NAME ${test} COMMAND ${test}_test)
endforeach()

add_test(NAME go2_policy_catalog COMMAND policy_catalog_test
  --go2-config ${CMAKE_CURRENT_SOURCE_DIR}/../robots/go2/config/config.yaml)

add_executable(velocity_command_damper_test velocity_command_damper_test.cpp)
target_include_directories(velocity_command_damper_test PRIVATE ../include)
target_link_libraries(velocity_command_damper_test PRIVATE yaml-cpp spdlog::spdlog)
add_test(NAME velocity_command_damper COMMAND velocity_command_damper_test)

add_executable(joint_position_limit_test joint_position_limit_test.cpp)
target_include_directories(joint_position_limit_test PRIVATE ../include ../robots/go2/include)
target_compile_options(joint_position_limit_test PRIVATE -UNDEBUG)
target_link_libraries(joint_position_limit_test PRIVATE yaml-cpp spdlog::spdlog Threads::Threads)
add_test(NAME joint_position_limit COMMAND joint_position_limit_test
  --go2-config ${CMAKE_CURRENT_SOURCE_DIR}/../robots/go2/config/config.yaml)

find_package(unitree_sdk2 QUIET PATHS /opt/unitree_robotics/lib/cmake)
if(unitree_sdk2_FOUND)
  add_executable(policy_height_map_test policy_height_map_test.cpp)
  target_include_directories(policy_height_map_test PRIVATE ../include)
  target_link_libraries(policy_height_map_test PRIVATE unitree_sdk2 Threads::Threads)
  add_test(NAME policy_height_map COMMAND policy_height_map_test)

  add_executable(policy_selection_test policy_selection_test.cpp)
  target_include_directories(policy_selection_test PRIVATE ../include ../thirdparty)
  target_compile_options(policy_selection_test PRIVATE -UNDEBUG)
  target_link_libraries(policy_selection_test PRIVATE unitree_sdk2 yaml-cpp Threads::Threads)
  add_test(NAME policy_selection COMMAND policy_selection_test)

  add_executable(go2_logging_telemetry_test go2_logging_telemetry_test.cpp)
  target_include_directories(go2_logging_telemetry_test PRIVATE ../include ../thirdparty)
  target_compile_options(go2_logging_telemetry_test PRIVATE -UNDEBUG)
  target_link_libraries(go2_logging_telemetry_test PRIVATE unitree_sdk2 Threads::Threads)
  add_test(NAME go2_logging_telemetry COMMAND go2_logging_telemetry_test)
endif()

# Optional ONNX integration checks; fixture generation requires Python's onnx package.
set(ONNXRUNTIME_ROOT "" CACHE PATH "ONNX Runtime package for inference tests")
if(ONNXRUNTIME_ROOT)
  find_package(Python3 REQUIRED COMPONENTS Interpreter)
  add_executable(ort_runner_test ort_runner_test.cpp)
  target_include_directories(ort_runner_test PRIVATE ../include "${ONNXRUNTIME_ROOT}/include")
  target_compile_options(ort_runner_test PRIVATE -UNDEBUG)
  target_link_libraries(ort_runner_test PRIVATE yaml-cpp "${ONNXRUNTIME_ROOT}/lib/libonnxruntime.so")
  add_test(NAME ort_runner COMMAND ${Python3_EXECUTABLE}
    ${CMAKE_CURRENT_SOURCE_DIR}/ort_runner_test.py $<TARGET_FILE:ort_runner_test>
    ${CMAKE_CURRENT_BINARY_DIR}/ort_runner_models)
endif()

set(_RL_SAFETY_ORT_ROOT "${ONNXRUNTIME_ROOT}")
if(NOT _RL_SAFETY_ORT_ROOT)
  file(GLOB _RL_SAFETY_ORT_CANDIDATES "${CMAKE_CURRENT_SOURCE_DIR}/../thirdparty/onnxruntime-*")
  if(_RL_SAFETY_ORT_CANDIDATES)
    list(GET _RL_SAFETY_ORT_CANDIDATES 0 _RL_SAFETY_ORT_ROOT)
  endif()
endif()
if(unitree_sdk2_FOUND AND EXISTS "${_RL_SAFETY_ORT_ROOT}/include/onnxruntime_cxx_api.h")
  add_executable(rl_safety_env_test rl_safety_env_test.cpp)
  target_include_directories(rl_safety_env_test PRIVATE
    /usr/include/eigen3 ../include ../thirdparty ../robots/go2/include "${_RL_SAFETY_ORT_ROOT}/include")
  target_compile_options(rl_safety_env_test PRIVATE -UNDEBUG)
  target_link_libraries(rl_safety_env_test PRIVATE
    unitree_sdk2 yaml-cpp spdlog::spdlog Threads::Threads "${_RL_SAFETY_ORT_ROOT}/lib/libonnxruntime.so")
  add_test(NAME rl_safety_env COMMAND rl_safety_env_test
    --go2-config ${CMAKE_CURRENT_SOURCE_DIR}/../robots/go2/config/config.yaml)
endif()
