cmake_minimum_required(VERSION 3.22)

project(cuda_sobel_filters LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# Prefer static runtime for easier deployment (optional).
# set(CMAKE_CUDA_RUNTIME_LIBRARY Static)

find_package(CUDAToolkit REQUIRED)

add_library(stb_impl OBJECT
  src/stb_impl.cpp
)
target_include_directories(stb_impl PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/external/stb
  ${CMAKE_CURRENT_SOURCE_DIR}/src
)
target_compile_features(stb_impl PUBLIC cxx_std_17)

add_executable(sobel_conv
  src/sobel_conv.cu
  src/image_io.cpp
  $<TARGET_OBJECTS:stb_impl>
)
target_include_directories(sobel_conv PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/external/stb
  ${CMAKE_CURRENT_SOURCE_DIR}/src
)
target_link_libraries(sobel_conv PRIVATE CUDA::cudart)

add_executable(sobel_fft
  src/sobel_fft.cu
  src/image_io.cpp
  $<TARGET_OBJECTS:stb_impl>
)
target_include_directories(sobel_fft PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/external/stb
  ${CMAKE_CURRENT_SOURCE_DIR}/src
)
target_link_libraries(sobel_fft PRIVATE CUDA::cudart CUDA::cufft)

