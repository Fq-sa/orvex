cmake_minimum_required(VERSION 3.20)
project(orvex LANGUAGES C CXX OBJCXX)

set(CMAKE_C_STANDARD 11)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_OBJCXX_STANDARD 20)
set(CMAKE_OBJCXX_STANDARD_REQUIRED ON)

add_library(orvex_core STATIC
    src/arena.cpp
    src/graph.cpp
    src/backend_cpu.cpp
    src/backend_metal.mm
    src/backend_gpu_ext.cpp
    src/tensor.cpp
    src/io.cpp
    src/hf_loader.cpp
    src/distributed.cpp
    src/vision.cpp
)

target_include_directories(orvex_core PUBLIC include)
target_compile_options(orvex_core PRIVATE -O3 -ffast-math -mcpu=native -Wall -Wextra -DACCELERATE_NEW_LAPACK)
set_source_files_properties(src/backend_metal.mm PROPERTIES COMPILE_FLAGS "-fobjc-arc")

if(APPLE)
    target_link_libraries(orvex_core PUBLIC
        "-framework Metal"
        "-framework MetalPerformanceShaders"
        "-framework Foundation"
        "-framework Accelerate"
    )
endif()

add_library(orvex SHARED src/c_api.cpp)
target_link_libraries(orvex PRIVATE orvex_core)
target_compile_options(orvex PRIVATE -O3 -ffast-math -mcpu=native)

add_executable(orvex-train src/cli_train.cpp)
target_link_libraries(orvex-train PRIVATE orvex_core)
target_compile_options(orvex-train PRIVATE -O3 -ffast-math -mcpu=native)

add_executable(orvex-audit tests/audit.cpp)
target_link_libraries(orvex-audit PRIVATE orvex_core)
target_compile_options(orvex-audit PRIVATE -O3 -ffast-math -mcpu=native)

add_executable(orvex-speed benchmarks/bench_speed.cpp)
target_link_libraries(orvex-speed PRIVATE orvex_core)
target_compile_options(orvex-speed PRIVATE -O3 -ffast-math -mcpu=native)

add_executable(orvex-quality tests/quality_stress.cpp)
target_link_libraries(orvex-quality PRIVATE orvex_core)
target_compile_options(orvex-quality PRIVATE -O3 -ffast-math -mcpu=native)

add_executable(orvex-ecosystem-audit tests/ecosystem_audit.cpp)
target_link_libraries(orvex-ecosystem-audit PRIVATE orvex_core)
target_compile_options(orvex-ecosystem-audit PRIVATE -O3 -ffast-math -mcpu=native)

add_executable(orvex-stress-300 tests/stress_300.cpp src/c_api.cpp)
target_link_libraries(orvex-stress-300 PRIVATE orvex_core)
target_compile_options(orvex-stress-300 PRIVATE -O3 -ffast-math -mcpu=native)
