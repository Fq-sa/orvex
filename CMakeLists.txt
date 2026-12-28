cmake_minimum_required(VERSION 3.20)
project(orvex LANGUAGES C CXX)

set(CMAKE_C_STANDARD 11)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

option(ORVEX_PORTABLE "Build portable binaries without -march=native/-mcpu=native" OFF)

option(ORVEX_METAL "Enable Apple Metal kernels" ${APPLE})
include(CTest)
if(APPLE)
    if(ORVEX_METAL)
        enable_language(OBJCXX)
        set(CMAKE_OBJCXX_STANDARD 20)
        set(CMAKE_OBJCXX_STANDARD_REQUIRED ON)
        set(ORVEX_METAL_SRC src/backend_metal.mm)
    else()
        set(ORVEX_METAL_SRC src/backend_metal_stub.cpp)
    endif()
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
    target_link_libraries(orvex_core PUBLIC "-framework Accelerate")
    if(ORVEX_METAL)
        set_source_files_properties(src/backend_metal.mm PROPERTIES COMPILE_FLAGS "-fobjc-arc")
        target_link_libraries(orvex_core PUBLIC
            "-framework Metal"
            "-framework MetalPerformanceShaders"
            "-framework Foundation"
        )
    endif()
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

if(BUILD_TESTING AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/audit.cpp")
    add_executable(orvex-audit tests/audit.cpp)
    target_link_libraries(orvex-audit PRIVATE orvex_core)
    target_compile_options(orvex-audit PRIVATE ${ORVEX_ARCH_FLAGS})
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/benchmarks/bench_speed.cpp")
    add_executable(orvex-speed benchmarks/bench_speed.cpp)
    target_link_libraries(orvex-speed PRIVATE orvex_core)
    target_compile_options(orvex-speed PRIVATE ${ORVEX_ARCH_FLAGS})
endif()

if(BUILD_TESTING AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/quality_stress.cpp")
    add_executable(orvex-quality tests/quality_stress.cpp)
    target_compile_definitions(orvex-quality PRIVATE ORVEX_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
    target_link_libraries(orvex-quality PRIVATE orvex_core)
    target_compile_options(orvex-quality PRIVATE ${ORVEX_ARCH_FLAGS})
endif()

if(BUILD_TESTING AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/ecosystem_audit.cpp")
    add_executable(orvex-ecosystem-audit tests/ecosystem_audit.cpp)
    target_link_libraries(orvex-ecosystem-audit PRIVATE orvex_core)
    target_compile_options(orvex-ecosystem-audit PRIVATE ${ORVEX_ARCH_FLAGS})
endif()

if(BUILD_TESTING AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/stress_300.cpp")
    add_executable(orvex-stress-300 tests/stress_300.cpp src/c_api.cpp)
    target_link_libraries(orvex-stress-300 PRIVATE orvex_core)
    target_compile_options(orvex-stress-300 PRIVATE ${ORVEX_ARCH_FLAGS})
endif()

if(BUILD_TESTING)
    foreach(suite orvex-audit orvex-ecosystem-audit orvex-quality orvex-stress-300)
        if(TARGET ${suite})
            add_test(NAME ${suite} COMMAND ${suite})
            set_tests_properties(${suite} PROPERTIES TIMEOUT 300)
        endif()
    endforeach()
endif()

if(BUILD_TESTING AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/regression.cpp")
    add_executable(orvex-qwen35-test tests/qwen35.cpp)
    target_link_libraries(orvex-qwen35-test PRIVATE orvex_core)
    add_test(NAME orvex-qwen35-test COMMAND orvex-qwen35-test)
    add_executable(orvex-regression tests/regression.cpp)
    target_include_directories(orvex-regression PRIVATE src)
    target_link_libraries(orvex-regression PRIVATE orvex_core)
    add_test(NAME orvex-regression COMMAND orvex-regression)
    add_executable(orvex-abi-test tests/abi.c)
    target_include_directories(orvex-abi-test PRIVATE include)
    target_link_libraries(orvex-abi-test PRIVATE orvex)
    add_test(NAME orvex-abi-test COMMAND orvex-abi-test)
endif()

if(BUILD_TESTING AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_cli.py")
    find_package(Python3 COMPONENTS Interpreter QUIET)
    if(Python3_Interpreter_FOUND)
        add_test(NAME orvex-cli COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_cli.py"
            $<TARGET_FILE:orvex-train> $<TARGET_FILE:orvex-qwen35>)
        execute_process(COMMAND "${Python3_EXECUTABLE}" -c "import numpy"
            RESULT_VARIABLE NUMPY_STATUS ERROR_QUIET)
        if(NUMPY_STATUS EQUAL 0)
            add_test(NAME orvex-python COMMAND "${CMAKE_COMMAND}" -E env
                "PYTHONPATH=${CMAKE_CURRENT_SOURCE_DIR}/python" "ORVEX_LIBRARY=$<TARGET_FILE:orvex>"
                "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_python.py")
        endif()
    endif()
endif()

option(ORVEX_GPU_AUDIT "Enable Metal command buffer profiling and GPU stress tests" OFF)
if(ORVEX_GPU_AUDIT)
    if(NOT APPLE OR NOT ORVEX_METAL)
        message(FATAL_ERROR "GPU audit requires Apple Metal")
    endif()
    target_compile_definitions(orvex_core PRIVATE ORVEX_GPU_AUDIT)
    add_executable(orvex-gpu-audit benchmarks/gpu_audit.cpp)
    target_link_libraries(orvex-gpu-audit PRIVATE orvex_core)
    add_library(orvex-comparison SHARED benchmarks/metal_compare.cpp)
    target_link_libraries(orvex-comparison PRIVATE orvex_core)
endif()
