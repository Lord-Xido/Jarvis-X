cmake_minimum_required(VERSION 3.16)
project(jarvis_x_dm3d_codegen LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_executable(dm3d_codegen dm3d_codegen.cpp)
if(MSVC)
  target_compile_options(dm3d_codegen PRIVATE /O2)
else()
  target_compile_options(dm3d_codegen PRIVATE -O3 -Wall -Wextra -Wpedantic)
endif()

include(CTest)
if(BUILD_TESTING)
  add_test(NAME dm3d_finite_tensor_validation
    COMMAND dm3d_codegen --self-test)
  find_program(DM3D_GXX g++)
  if(DM3D_GXX)
    add_test(NAME dm3d_generated_tensor_smoke
      COMMAND dm3d_codegen 1 4 16
        "${CMAKE_CURRENT_BINARY_DIR}/smoke output/best_kernel.cpp")
    set_tests_properties(dm3d_generated_tensor_smoke PROPERTIES TIMEOUT 120)
  endif()
endif()
