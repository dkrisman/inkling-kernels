# Inkling 2 full-attention verify kernels as a native MLX extension. Build with
# tools/build_native.sh: a separate venv with nanobind 3.1.0 (the version MLX 0.32.4 is built
# with), linked against the production venv's libmlx.
cmake_minimum_required(VERSION 3.25)
project(ik_vfa LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
find_package(Python 3.12 EXACT COMPONENTS Interpreter Development.Module REQUIRED)
execute_process(COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
                OUTPUT_STRIP_TRAILING_WHITESPACE OUTPUT_VARIABLE nanobind_ROOT COMMAND_ERROR_IS_FATAL ANY)
find_package(nanobind CONFIG REQUIRED)
find_package(MLX CONFIG REQUIRED)
include(${MLX_ROOT}/share/cmake/MLX/extension.cmake)
nanobind_add_module(_vfa_ext NB_STATIC LTO NOMINSIZE NB_DOMAIN mlx vfa.cpp bindings.cpp)
target_link_libraries(_vfa_ext PRIVATE mlx)
target_include_directories(_vfa_ext PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_options(_vfa_ext PRIVATE ${MLX_CXX_FLAGS})
set_target_properties(_vfa_ext PROPERTIES LIBRARY_OUTPUT_DIRECTORY ${OUT_DIR}
                      BUILD_RPATH "${MLX_ROOT}/lib" INSTALL_RPATH "${MLX_ROOT}/lib")
mlx_build_metallib(TARGET ik_vfa_metallib TITLE ik_vfa_kernels SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/vfa.metal
                   INCLUDE_DIRS ${CMAKE_CURRENT_SOURCE_DIR} ${MLX_INCLUDE_DIRS}
                   DEPS ${CMAKE_CURRENT_SOURCE_DIR}/vfa_kernels.h OUTPUT_DIRECTORY ${OUT_DIR})
add_dependencies(_vfa_ext ik_vfa_metallib)
