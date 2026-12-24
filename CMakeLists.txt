cmake_minimum_required(VERSION 3.20)
project(orvex LANGUAGES C CXX)

set(CMAKE_C_STANDARD 11)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

option(ORVEX_PORTABLE "Build portable binaries without -march=native/-mcpu=native" OFF)

if(APPLE)
    enable_language(OBJCXX)
    set(CMAKE_OBJCXX_STANDARD 20)
    set(CMAKE_OBJCXX_STANDARD_REQUIRED ON)
    set(ORVEX_METAL_SRC src/backend_metal.mm)
    if(ORVEX_PORTABLE)
        set(ORVEX_ARCH_FLAGS -O3 -fno-math-errno -fno-trapping-math -DACCELERATE_NEW_LAPACK)
    else()
        set(ORVEX_ARCH_FLAGS -O3 -fno-math-errno -fno-trapping-math -mcpu=native -DACCELERATE_NEW_LAPACK)
    endif()
else()
    set(ORVEX_METAL_SRC src/backend_metal_stub.cpp)
    if(ORVEX_PORTABLE)
        set(ORVEX_ARCH_FLAGS -O3 -fno-math-errno -fno-trapping-math)
    else()
        set(ORVEX_ARCH_FLAGS -O3 -fno-math-errno -fno-trapping-math -march=native)
    endif()
endif()

add_library(orvex_core STATIC
    src/arena.cpp
    src/graph.cpp
    src/backend_cpu.cpp
    ${ORVEX_METAL_SRC}
    src/backend_gpu_ext.cpp
    src/tensor.cpp
    src/io.cpp
    src/hf_loader.cpp
    src/hf_model.cpp
    src/qwen35.cpp
    src/distributed.cpp
    src/vision.cpp
)

target_include_directories(orvex_core PUBLIC include)
target_compile_options(orvex_core PRIVATE ${ORVEX_ARCH_FLAGS} -Wall -Wextra)
set_target_properties(orvex_core PROPERTIES POSITION_INDEPENDENT_CODE ON)

if(APPLE)
    set_source_files_properties(src/backend_metal.mm PROPERTIES COMPILE_FLAGS "-fobjc-arc")
    target_link_libraries(orvex_core PUBLIC
        "-framework Metal"
        "-framework MetalPerformanceShaders"
        "-framework Foundation"
        "-framework Accelerate"
    )
else()
    find_package(Threads REQUIRED)
    target_link_libraries(orvex_core PUBLIC Threads::Threads dl)
endif()

add_library(orvex SHARED src/c_api.cpp)
target_link_libraries(orvex PRIVATE orvex_core)
target_compile_options(orvex PRIVATE ${ORVEX_ARCH_FLAGS})

add_executable(orvex-train src/cli_train.cpp)
target_link_libraries(orvex-train PRIVATE orvex_core)
target_compile_options(orvex-train PRIVATE ${ORVEX_ARCH_FLAGS})

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/cli_qwen35.cpp")
    add_executable(orvex-qwen35 src/cli_qwen35.cpp)
    target_link_libraries(orvex-qwen35 PRIVATE orvex_core)
    target_compile_options(orvex-qwen35 PRIVATE ${ORVEX_ARCH_FLAGS})
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/audit.cpp")
    add_executable(orvex-audit tests/audit.cpp)
    target_link_libraries(orvex-audit PRIVATE orvex_core)
    target_compile_options(orvex-audit PRIVATE ${ORVEX_ARCH_FLAGS})
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/benchmarks/bench_speed.cpp")
    add_executable(orvex-speed benchmarks/bench_speed.cpp)
    target_link_libraries(orvex-speed PRIVATE orvex_core)
    target_compile_options(orvex-speed PRIVATE ${ORVEX_ARCH_FLAGS})
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/quality_stress.cpp")
    add_executable(orvex-quality tests/quality_stress.cpp)
    target_link_libraries(orvex-quality PRIVATE orvex_core)
    target_compile_options(orvex-quality PRIVATE ${ORVEX_ARCH_FLAGS})
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/ecosystem_audit.cpp")
    add_executable(orvex-ecosystem-audit tests/ecosystem_audit.cpp)
    target_link_libraries(orvex-ecosystem-audit PRIVATE orvex_core)
    target_compile_options(orvex-ecosystem-audit PRIVATE ${ORVEX_ARCH_FLAGS})
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/stress_300.cpp")
    add_executable(orvex-stress-300 tests/stress_300.cpp src/c_api.cpp)
    target_link_libraries(orvex-stress-300 PRIVATE orvex_core)
    target_compile_options(orvex-stress-300 PRIVATE ${ORVEX_ARCH_FLAGS})
endif()
