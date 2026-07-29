cmake_minimum_required(VERSION 3.24)

option(CUDA_ALLOW_UNSUPPORTED_COMPILER
       "Pass --allow-unsupported-compiler to nvcc" OFF)
if(CUDA_ALLOW_UNSUPPORTED_COMPILER AND
   NOT CMAKE_CUDA_FLAGS MATCHES "--allow-unsupported-compiler")
    string(APPEND CMAKE_CUDA_FLAGS " --allow-unsupported-compiler")
endif()

project(cudrc_mini VERSION 1.0.0 LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_EXTENSIONS OFF)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    # GTX 1650 Ti / Turing. Override with -DCMAKE_CUDA_ARCHITECTURES=native or
    # the compute capability of another target GPU.
    set(CMAKE_CUDA_ARCHITECTURES 75)
endif()

find_package(Threads REQUIRED)

function(cudrc_enable_warnings target)
    if(MSVC)
        target_compile_options(${target} PRIVATE
            $<$<COMPILE_LANGUAGE:CXX>:/W4>
            $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/W4>
        )
    else()
        target_compile_options(${target} PRIVATE
            $<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic>
            $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra>
        )
    endif()
    target_compile_options(${target} PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:--Werror=cross-execution-space-call>
        $<$<COMPILE_LANGUAGE:CUDA>:--display-error-number>
    )
endfunction()

add_library(cudrc_core
    src/geometry.cpp
    src/cpu_checker.cpp
    src/result_validation.cpp
    src/gpu_grid_kernels.cu
    src/gpu_grid_builder.cu
    src/gpu_checker_kernels.cu
    src/gpu_checker.cu
)
target_include_directories(cudrc_core PUBLIC include)
target_link_libraries(cudrc_core PUBLIC Threads::Threads)
cudrc_enable_warnings(cudrc_core)

add_executable(cudrc-mini src/main.cpp)
target_link_libraries(cudrc-mini PRIVATE cudrc_core)
cudrc_enable_warnings(cudrc-mini)

include(CTest)
if(BUILD_TESTING)
    add_test(NAME cli_rejects_negative_threads
             COMMAND ${CMAKE_COMMAND}
                     -DPROGRAM=$<TARGET_FILE:cudrc-mini>
                     -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/check_cli_rejection.cmake)

    add_executable(cudrc_cpu_tests tests/cpu_tests.cpp)
    target_link_libraries(cudrc_cpu_tests PRIVATE cudrc_core)
    target_include_directories(cudrc_cpu_tests PRIVATE tests)
    cudrc_enable_warnings(cudrc_cpu_tests)
    add_test(NAME cpu_correctness COMMAND cudrc_cpu_tests)

    add_executable(cudrc_gpu_tests tests/gpu_tests.cu)
    target_link_libraries(cudrc_gpu_tests PRIVATE cudrc_core)
    target_include_directories(cudrc_gpu_tests PRIVATE tests)
    cudrc_enable_warnings(cudrc_gpu_tests)
    add_test(NAME gpu_correctness COMMAND cudrc_gpu_tests)
    set_tests_properties(gpu_correctness PROPERTIES SKIP_RETURN_CODE 77)
endif()
