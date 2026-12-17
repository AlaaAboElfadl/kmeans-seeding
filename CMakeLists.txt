cmake_minimum_required(VERSION 3.16)
project(kmeans_seeding_study LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

option(ENABLE_OPENMP "Enable OpenMP multithreading" ON)
option(ENABLE_MLPACK "Enable mlpack C++ state-of-the-art baseline" ON)

add_library(kmeans_core
    src/dataset.cpp
    src/seeding.cpp
    src/lloyd.cpp
    src/baseline_mlpack.cpp
)
target_include_directories(kmeans_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)

if(MSVC)
    target_compile_options(kmeans_core PUBLIC /O2 /W4)
else()
    target_compile_options(kmeans_core PUBLIC
        $<$<CONFIG:Release>:-O3 -march=native -DNDEBUG>
        -Wall -Wextra -Wpedantic
    )
endif()

if(ENABLE_OPENMP)
    find_package(OpenMP)
    if(OpenMP_CXX_FOUND)
        target_link_libraries(kmeans_core PUBLIC OpenMP::OpenMP_CXX)
        message(STATUS "OpenMP enabled")
    else()
        find_package(Threads REQUIRED)
        target_link_libraries(kmeans_core PUBLIC Threads::Threads)
        message(WARNING "OpenMP not found; falling back to std::thread multithreading")
    endif()
else()
    find_package(Threads REQUIRED)
    target_link_libraries(kmeans_core PUBLIC Threads::Threads)
endif()

if(ENABLE_MLPACK)
    find_path(MLPACK_INCLUDE_DIR mlpack/core.hpp)
    find_package(Armadillo QUIET)
    if(MLPACK_INCLUDE_DIR AND ARMADILLO_FOUND)
        message(STATUS "mlpack found at ${MLPACK_INCLUDE_DIR}; Armadillo at ${ARMADILLO_INCLUDE_DIRS}")
        target_compile_definitions(kmeans_core PUBLIC HAVE_MLPACK)
        target_include_directories(kmeans_core PUBLIC ${MLPACK_INCLUDE_DIR} ${ARMADILLO_INCLUDE_DIRS})
        target_link_libraries(kmeans_core PUBLIC ${ARMADILLO_LIBRARIES})
    else()
        message(WARNING "mlpack or Armadillo not found; building without mlpack baseline")
    endif()
endif()

if(WIN32)
    target_link_libraries(kmeans_core PUBLIC psapi)
endif()

add_executable(kmeans_bench src/main.cpp)
target_link_libraries(kmeans_bench PRIVATE kmeans_core)

add_executable(test_correctness tests/test_correctness.cpp)
target_link_libraries(test_correctness PRIVATE kmeans_core)

enable_testing()
add_test(NAME correctness_suite COMMAND test_correctness)
