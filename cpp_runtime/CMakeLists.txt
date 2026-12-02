cmake_minimum_required(VERSION 3.16)
project(jarvis_x_autopoietic_runtime LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(JARVISX_ENABLE_SANITIZERS "Enable AddressSanitizer and UndefinedBehaviorSanitizer" OFF)
option(JARVISX_BUILD_GL_VISUALIZER "Build the OpenGL/GLUT ANN visualizers when dependencies are available" ON)

function(jarvisx_harden target)
    if(MSVC)
        target_compile_options(${target} PRIVATE /W4 /permissive-)
    else()
        target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic -Wconversion -Wshadow)
        if(JARVISX_ENABLE_SANITIZERS AND CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
            target_compile_options(${target} PRIVATE -fsanitize=address,undefined -fno-omit-frame-pointer)
            target_link_options(${target} PRIVATE -fsanitize=address,undefined)
        endif()
    endif()
endfunction()

function(jarvisx_include_runtime target)
    target_include_directories(${target} PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
    )
endfunction()

add_executable(jarvisx-runtime
    src/main.cpp
)
jarvisx_include_runtime(jarvisx-runtime)
jarvisx_harden(jarvisx-runtime)

add_executable(jarvisx-autoencoder3d
    src/autoencoder3d_main.cpp
)
jarvisx_include_runtime(jarvisx-autoencoder3d)
jarvisx_harden(jarvisx-autoencoder3d)

add_executable(jarvisx-bitmatrix3d
    src/bitmatrix3d_main.cpp
)
jarvisx_include_runtime(jarvisx-bitmatrix3d)
jarvisx_harden(jarvisx-bitmatrix3d)

add_executable(jarvisx-bitmatrix1gib
    src/bitmatrix1gib_main.cpp
)
jarvisx_include_runtime(jarvisx-bitmatrix1gib)
jarvisx_harden(jarvisx-bitmatrix1gib)

add_executable(jarvisx-multimedia4d
    src/multimedia4d_main.cpp
)
jarvisx_include_runtime(jarvisx-multimedia4d)
jarvisx_harden(jarvisx-multimedia4d)

add_executable(jarvisx-intelligence3d
    src/intelligence3d_main.cpp
)
set_target_properties(jarvisx-intelligence3d PROPERTIES OUTPUT_NAME "JarvisX-3D-10GB")
jarvisx_include_runtime(jarvisx-intelligence3d)
jarvisx_harden(jarvisx-intelligence3d)

add_executable(jarvisx-intelligence-media
    src/intelligence_media_processor_main.cpp
)
set_target_properties(jarvisx-intelligence-media PROPERTIES OUTPUT_NAME "DrMoagi-Intelligence-Media")
jarvisx_include_runtime(jarvisx-intelligence-media)
jarvisx_harden(jarvisx-intelligence-media)

add_executable(jarvisx-pixels-to-bits
    src/pixels_to_bits_main.cpp
)
set_target_properties(jarvisx-pixels-to-bits PROPERTIES OUTPUT_NAME "DrMoagi-Pixels-to-Bits")
jarvisx_include_runtime(jarvisx-pixels-to-bits)
jarvisx_harden(jarvisx-pixels-to-bits)

add_executable(jarvisx-dr-moagi-6400x1000
    src/dr_moagi_6400x1000_main.cpp
)
set_target_properties(jarvisx-dr-moagi-6400x1000 PROPERTIES OUTPUT_NAME "DrMoagi-6400x1000-3D")
jarvisx_include_runtime(jarvisx-dr-moagi-6400x1000)
jarvisx_harden(jarvisx-dr-moagi-6400x1000)

add_executable(jarvisx-dr-moagi-1gib-bit-engine
    src/dr_moagi_1gib_bit_engine_main.cpp
)
set_target_properties(jarvisx-dr-moagi-1gib-bit-engine PROPERTIES OUTPUT_NAME "DrMoagi-1GiB-BitIterations-3D")
jarvisx_include_runtime(jarvisx-dr-moagi-1gib-bit-engine)
jarvisx_harden(jarvisx-dr-moagi-1gib-bit-engine)


add_executable(jarvisx-systemwide-3d-map
    src/systemwide_3d_map_main.cpp
)
set_target_properties(jarvisx-systemwide-3d-map PROPERTIES OUTPUT_NAME "DrMoagi-Systemwide-3D-Map")
jarvisx_include_runtime(jarvisx-systemwide-3d-map)
jarvisx_harden(jarvisx-systemwide-3d-map)

add_executable(jarvisx-adaptive-multigrid-3d
    src/adaptive_multigrid_3d_main.cpp
)
set_target_properties(jarvisx-adaptive-multigrid-3d PROPERTIES
    OUTPUT_NAME "DrMoagi-Adaptive-Multigrid-3D"
)
jarvisx_include_runtime(jarvisx-adaptive-multigrid-3d)
jarvisx_harden(jarvisx-adaptive-multigrid-3d)


add_executable(jarvisx-global-cognitive-action-kinetics
    src/global_cognitive_action_kinetics_main.cpp
)
set_target_properties(jarvisx-global-cognitive-action-kinetics PROPERTIES
    OUTPUT_NAME "DrMoagi-Global-Cognitive-Action-3D-Kinetics"
)
jarvisx_include_runtime(jarvisx-global-cognitive-action-kinetics)
jarvisx_harden(jarvisx-global-cognitive-action-kinetics)

add_executable(jarvisx-dr-moagi-8m-aead
    src/dr_moagi_8m_aead_main.cpp
)
set_target_properties(jarvisx-dr-moagi-8m-aead PROPERTIES
    OUTPUT_NAME "DrMoagi-8M-3D-AEAD"
)
jarvisx_include_runtime(jarvisx-dr-moagi-8m-aead)
jarvisx_harden(jarvisx-dr-moagi-8m-aead)

find_package(OpenMP QUIET COMPONENTS CXX)
if(OpenMP_CXX_FOUND)
    target_link_libraries(jarvisx-adaptive-multigrid-3d PRIVATE OpenMP::OpenMP_CXX)
    target_compile_definitions(jarvisx-adaptive-multigrid-3d PRIVATE JARVISX_HAVE_OPENMP=1)
endif()

if(JARVISX_BUILD_GL_VISUALIZER)
    find_package(OpenGL QUIET)
    find_package(GLUT QUIET)

    if(OpenGL_FOUND AND GLUT_FOUND)
        function(jarvisx_link_glut target)
            jarvisx_include_runtime(${target})

            if(TARGET OpenGL::GL)
                target_link_libraries(${target} PRIVATE OpenGL::GL)
            else()
                target_include_directories(${target} PRIVATE ${OPENGL_INCLUDE_DIR})
                target_link_libraries(${target} PRIVATE ${OPENGL_gl_LIBRARY})
            endif()

            if(TARGET GLUT::GLUT)
                target_link_libraries(${target} PRIVATE GLUT::GLUT)
            else()
                target_include_directories(${target} PRIVATE ${GLUT_INCLUDE_DIRS})
                target_link_libraries(${target} PRIVATE ${GLUT_LIBRARIES})
            endif()

            jarvisx_harden(${target})
        endfunction()

        add_executable(jarvisx-autoencoder3d-gl
            src/autoencoder3d_glut.cpp
        )
        jarvisx_link_glut(jarvisx-autoencoder3d-gl)

        add_executable(jarvisx-multimedia4d-gl
            src/multimedia4d_glut.cpp
        )
        jarvisx_link_glut(jarvisx-multimedia4d-gl)
    else()
        message(STATUS "OpenGL/GLUT not found; skipping ANN visualizers")
    endif()
endif()

enable_testing()

add_test(
    NAME inward-runtime-smoke
    COMMAND jarvisx-runtime
        --generations 2
        --population 3
        --state-dir ${CMAKE_CURRENT_BINARY_DIR}/smoke-state
        --text "Jarvis X inward runtime smoke test"
        --quiet
        --reset
)
set_tests_properties(inward-runtime-smoke PROPERTIES TIMEOUT 120)

add_test(
    NAME bitmatrix3d-runtime-smoke
    COMMAND jarvisx-bitmatrix3d
        --epochs 4
        --edge 8
        --channels 3
        --threshold 0.25
        --pattern sphere
        --output-dir ${CMAKE_CURRENT_BINARY_DIR}/bitmatrix3d-smoke
        --quiet
)
set_tests_properties(bitmatrix3d-runtime-smoke PROPERTIES TIMEOUT 120)

add_test(
    NAME bitmatrix1gib-runtime-smoke
    COMMAND jarvisx-bitmatrix1gib
        --bytes 8388608
        --chunk-mib 1
        --pattern sparse3d
        --window-ms 20
        --output-dir ${CMAKE_CURRENT_BINARY_DIR}/bitmatrix1gib-smoke
        --quiet
)
set_tests_properties(bitmatrix1gib-runtime-smoke PROPERTIES TIMEOUT 120)

add_test(
    NAME multimedia4d-runtime-smoke
    COMMAND jarvisx-multimedia4d
        --cycles 2
        --edge 8
        --channels 3
        --temporal-depth 3
        --output-dir ${CMAKE_CURRENT_BINARY_DIR}/multimedia4d-smoke
        --quiet
)
set_tests_properties(multimedia4d-runtime-smoke PROPERTIES TIMEOUT 120)

add_test(
    NAME intelligence3d-runtime-smoke
    COMMAND jarvisx-intelligence3d
        --axis-gb 1000
        --resident-gb 10
        --page-edge 8
        --cycles 2
        --state-dir ${CMAKE_CURRENT_BINARY_DIR}/intelligence3d-smoke
        --quiet
)
set_tests_properties(intelligence3d-runtime-smoke PROPERTIES TIMEOUT 120)

add_test(
    NAME intelligence-media-runtime-smoke
    COMMAND jarvisx-intelligence-media
        --demo-bytes 2048
        --modality visual
        --passes 2
        --output ${CMAKE_CURRENT_BINARY_DIR}/dr-moagi-intelligence-media-smoke.bin
        --quiet
)
set_tests_properties(intelligence-media-runtime-smoke PROPERTIES TIMEOUT 120)

add_test(
    NAME pixels-to-bits-runtime-smoke
    COMMAND jarvisx-pixels-to-bits
        --width 16
        --height 16
        --lossless
        --encoded ${CMAKE_CURRENT_BINARY_DIR}/pixels-to-bits-smoke.dmpb
        --decoded ${CMAKE_CURRENT_BINARY_DIR}/pixels-to-bits-smoke.ppm
        --quiet
)
set_tests_properties(pixels-to-bits-runtime-smoke PROPERTIES TIMEOUT 120)

add_test(
    NAME dr-moagi-6400x1000-runtime-smoke
    COMMAND jarvisx-dr-moagi-6400x1000
        --cycles 1
        --workers 2
        --iterations 64
        --quiet
)
set_tests_properties(dr-moagi-6400x1000-runtime-smoke PROPERTIES TIMEOUT 120)

add_test(
    NAME dr-moagi-1gib-bit-engine-runtime-smoke
    COMMAND jarvisx-dr-moagi-1gib-bit-engine
        --cycles 1
        --workers 2
        --iterations 64
        --bytes 8388608
        --chunk-mib 1
        --quiet
)
set_tests_properties(dr-moagi-1gib-bit-engine-runtime-smoke PROPERTIES TIMEOUT 120)


add_test(
    NAME systemwide-3d-map-runtime-smoke
    COMMAND jarvisx-systemwide-3d-map
        --tile-side 8
        --block 4
        --max-tiles 2
        --iterations 2
        --out ${CMAKE_CURRENT_BINARY_DIR}/systemwide-3d-map-smoke
)
set_tests_properties(systemwide-3d-map-runtime-smoke PROPERTIES TIMEOUT 120)

add_test(
    NAME adaptive-multigrid-3d-self-test
    COMMAND jarvisx-adaptive-multigrid-3d --self-test
)
set_tests_properties(adaptive-multigrid-3d-self-test PROPERTIES TIMEOUT 120)


add_test(
    NAME global-cognitive-action-kinetics-smoke
    COMMAND jarvisx-global-cognitive-action-kinetics 3
)
set_tests_properties(global-cognitive-action-kinetics-smoke PROPERTIES TIMEOUT 120)

add_executable(jarvisx-global-cognitive-action-kinetics-regressions
    tests/global_cognitive_action_kinetics_regressions.cpp
)
jarvisx_harden(jarvisx-global-cognitive-action-kinetics-regressions)
add_test(
    NAME global-cognitive-action-kinetics-regressions
    COMMAND jarvisx-global-cognitive-action-kinetics-regressions
)
set_tests_properties(global-cognitive-action-kinetics-regressions PROPERTIES TIMEOUT 15)

add_test(
    NAME dr-moagi-8m-aead-smoke
    COMMAND jarvisx-dr-moagi-8m-aead 4000 2000 2
)
set_tests_properties(dr-moagi-8m-aead-smoke PROPERTIES TIMEOUT 120)

add_executable(jarvisx-processor-tests
    tests/processor_tests.cpp
)
jarvisx_include_runtime(jarvisx-processor-tests)
jarvisx_harden(jarvisx-processor-tests)

add_test(NAME processor-regressions COMMAND jarvisx-processor-tests)
set_tests_properties(processor-regressions PROPERTIES TIMEOUT 120)

add_executable(jarvisx-autoencoder3d-tests
    tests/autoencoder3d_tests.cpp
)
jarvisx_include_runtime(jarvisx-autoencoder3d-tests)
jarvisx_harden(jarvisx-autoencoder3d-tests)

add_test(NAME autoencoder3d-regressions COMMAND jarvisx-autoencoder3d-tests)
set_tests_properties(autoencoder3d-regressions PROPERTIES TIMEOUT 120)

add_executable(jarvisx-bitmatrix3d-tests
    tests/bitmatrix3d_tests.cpp
)
jarvisx_include_runtime(jarvisx-bitmatrix3d-tests)
jarvisx_harden(jarvisx-bitmatrix3d-tests)

add_test(NAME bitmatrix3d-regressions COMMAND jarvisx-bitmatrix3d-tests)
set_tests_properties(bitmatrix3d-regressions PROPERTIES TIMEOUT 120)

add_executable(jarvisx-bitmatrix1gib-tests
    tests/bitmatrix1gib_tests.cpp
)
jarvisx_include_runtime(jarvisx-bitmatrix1gib-tests)
jarvisx_harden(jarvisx-bitmatrix1gib-tests)

add_test(NAME bitmatrix1gib-regressions COMMAND jarvisx-bitmatrix1gib-tests)
set_tests_properties(bitmatrix1gib-regressions PROPERTIES TIMEOUT 120)

add_executable(jarvisx-multimedia4d-tests
    tests/multimedia4d_tests.cpp
)
jarvisx_include_runtime(jarvisx-multimedia4d-tests)
jarvisx_harden(jarvisx-multimedia4d-tests)

add_test(NAME multimedia4d-regressions COMMAND jarvisx-multimedia4d-tests)
set_tests_properties(multimedia4d-regressions PROPERTIES TIMEOUT 120)

add_executable(jarvisx-intelligence3d-tests
    tests/intelligence_vm3d_tests.cpp
)
jarvisx_include_runtime(jarvisx-intelligence3d-tests)
jarvisx_harden(jarvisx-intelligence3d-tests)

add_test(NAME intelligence3d-regressions COMMAND jarvisx-intelligence3d-tests)
set_tests_properties(intelligence3d-regressions PROPERTIES TIMEOUT 120)

add_executable(jarvisx-intelligence-media-tests
    tests/intelligence_media_processor_tests.cpp
)
jarvisx_include_runtime(jarvisx-intelligence-media-tests)
jarvisx_harden(jarvisx-intelligence-media-tests)

add_test(NAME intelligence-media-regressions COMMAND jarvisx-intelligence-media-tests)
set_tests_properties(intelligence-media-regressions PROPERTIES TIMEOUT 120)

add_executable(jarvisx-pixels-to-bits-tests
    tests/pixels_to_bits_tests.cpp
)
jarvisx_include_runtime(jarvisx-pixels-to-bits-tests)
jarvisx_harden(jarvisx-pixels-to-bits-tests)

add_test(NAME pixels-to-bits-regressions COMMAND jarvisx-pixels-to-bits-tests)
set_tests_properties(pixels-to-bits-regressions PROPERTIES TIMEOUT 120)

add_executable(jarvisx-bit-self-loop3d-tests
    tests/bit_self_loop3d_tests.cpp
)
jarvisx_include_runtime(jarvisx-bit-self-loop3d-tests)
jarvisx_harden(jarvisx-bit-self-loop3d-tests)

add_test(NAME bit-self-loop3d-regressions COMMAND jarvisx-bit-self-loop3d-tests)
set_tests_properties(bit-self-loop3d-regressions PROPERTIES TIMEOUT 120)

add_executable(jarvisx-dr-moagi-6400x1000-tests
    tests/dr_moagi_6400x1000_tests.cpp
)
jarvisx_include_runtime(jarvisx-dr-moagi-6400x1000-tests)
jarvisx_harden(jarvisx-dr-moagi-6400x1000-tests)

add_test(NAME dr-moagi-6400x1000-regressions COMMAND jarvisx-dr-moagi-6400x1000-tests)
set_tests_properties(dr-moagi-6400x1000-regressions PROPERTIES TIMEOUT 120)

include(${CMAKE_CURRENT_SOURCE_DIR}/world_engine.cmake)

include(${CMAKE_CURRENT_SOURCE_DIR}/self_verifying_omni.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/dm3d_operational.cmake)

include(${CMAKE_CURRENT_SOURCE_DIR}/master_equation.cmake)

include(${CMAKE_CURRENT_SOURCE_DIR}/streaming_framebuffer3d.cmake)

# Isolated 4D torus projection/telemetry reference. Disabled in default builds.
option(JARVISX_BUILD_CLIFFORD_TORUS_4D "Build bounded Clifford torus 4D projection and telemetry" OFF)
if(JARVISX_BUILD_CLIFFORD_TORUS_4D)
    find_package(Threads REQUIRED)
    add_executable(jarvisx-clifford-torus4d
        src/clifford_torus_4d_main.cpp
    )
    target_link_libraries(jarvisx-clifford-torus4d PRIVATE Threads::Threads)
    jarvisx_harden(jarvisx-clifford-torus4d)
    add_test(NAME clifford-torus-4d-invariants
        COMMAND jarvisx-clifford-torus4d --self-test)
    add_test(NAME clifford-torus-4d-bounded-smoke
        COMMAND jarvisx-clifford-torus4d --frames 16 --grid 16
            --queue-capacity 4 --time-scale 1000000)
    set_tests_properties(
        clifford-torus-4d-invariants clifford-torus-4d-bounded-smoke
        PROPERTIES TIMEOUT 20)
endif()

# Opt-in PERMEATE C++20 codec; other native runtimes remain C++17.
option(JARVISX_BUILD_PERMEATE_3D "Build bounded C++20 3D ANN PERMEATE tile codec" OFF)
if(JARVISX_BUILD_PERMEATE_3D)
    add_subdirectory(permeate3d)
endif()

# Research-only 3D chaotic GRU sampled-planning + exact quine reference.
add_executable(jarvisx-investigative3d
    src/investigative3d_quine_main.cpp
)
jarvisx_harden(jarvisx-investigative3d)

add_test(NAME investigative3d-regressions
    COMMAND jarvisx-investigative3d --self-test
)
add_test(NAME investigative3d-quine-reproduction
    COMMAND ${CMAKE_COMMAND}
        "-DPROGRAM=$<TARGET_FILE:jarvisx-investigative3d>"
        "-DSOURCE=${CMAKE_CURRENT_SOURCE_DIR}/src/investigative3d_quine_main.cpp"
        "-DGENERATED=${CMAKE_CURRENT_BINARY_DIR}/investigative3d_reproduced.cpp"
        -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/investigative3d_quine_verify.cmake
)
add_test(NAME investigative3d-run-smoke
    COMMAND jarvisx-investigative3d --steps 3
)
set_tests_properties(
    investigative3d-regressions investigative3d-quine-reproduction
    investigative3d-run-smoke PROPERTIES TIMEOUT 60
)

# DM-PTVP is an opt-in, bounded observer verification reference.
# It does not change the production/runtime behavior of existing targets.
option(JARVISX_BUILD_PERSPECTIVE3D "Build DM-PTVP bounded 3D perspective conformance" OFF)
if(JARVISX_BUILD_PERSPECTIVE3D)
    add_subdirectory(perspective3d)
endif()

# Bounded occupational fractional-node reference (mock execution adapters).
add_executable(jarvisx-oos3d-equation src/jarvis_x_equation.cpp)
jarvisx_harden(jarvisx-oos3d-equation)
add_test(NAME oos3d-equation-regressions COMMAND jarvisx-oos3d-equation)
set_tests_properties(oos3d-equation-regressions PROPERTIES TIMEOUT 20)

# Bounded Codex-style agent-state kinetics reference (not a trained model).
find_package(Threads REQUIRED)
add_executable(jarvisx-codexbot3d src/codexbot3d_main.cpp)
target_link_libraries(jarvisx-codexbot3d PRIVATE Threads::Threads)
jarvisx_harden(jarvisx-codexbot3d)
file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/codexbot3d-smoke")
add_test(NAME codexbot3d-kinetics-regressions COMMAND jarvisx-codexbot3d)
set_tests_properties(codexbot3d-kinetics-regressions PROPERTIES
    TIMEOUT 30
    WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/codexbot3d-smoke")

# GIF-ROM: native bounded temporal binary-state interchange.
add_executable(jarvisx-gif-rom src/gif_rom_main.cpp)
target_link_libraries(jarvisx-gif-rom PRIVATE Threads::Threads)
jarvisx_harden(jarvisx-gif-rom)
add_test(NAME gif-rom-regressions COMMAND jarvisx-gif-rom --self-test)
add_test(NAME gif-rom-emit COMMAND jarvisx-gif-rom --emit 120 "${CMAKE_CURRENT_BINARY_DIR}/gif-rom-smoke.gif")
add_test(NAME gif-rom-replay COMMAND jarvisx-gif-rom --replay "${CMAKE_CURRENT_BINARY_DIR}/gif-rom-smoke.gif")
set_tests_properties(gif-rom-emit PROPERTIES FIXTURES_SETUP gif_rom_file TIMEOUT 20)
set_tests_properties(gif-rom-replay PROPERTIES FIXTURES_REQUIRED gif_rom_file TIMEOUT 20)
set_tests_properties(gif-rom-regressions PROPERTIES TIMEOUT 20)

# Native online nested GIF-ROM: independently versioned authenticated profile.
option(JARVISX_BUILD_HYPER_ONLINE_GIF_ROM "Build native online nested GIF-ROM" ON)
if(JARVISX_BUILD_HYPER_ONLINE_GIF_ROM)
    find_package(OpenSSL 1.1.1 QUIET COMPONENTS Crypto)
    if(OpenSSL_FOUND)
        add_executable(jarvisx-hyper-online-gif-rom src/hyper_online_main.cpp)
        target_link_libraries(jarvisx-hyper-online-gif-rom PRIVATE OpenSSL::Crypto)
        jarvisx_harden(jarvisx-hyper-online-gif-rom)
        add_test(NAME hyper-online-gif-rom-regressions
            COMMAND jarvisx-hyper-online-gif-rom --self-test)
        set_tests_properties(hyper-online-gif-rom-regressions PROPERTIES TIMEOUT 120)
    else()
        message(STATUS "OpenSSL Crypto not found; skipping hyper-online GIF-ROM")
    endif()
endif()

# Opt-in full 81-bit reference: two resident 512^3 regions and four verified generations.
option(JARVISX_BUILD_HIERARCHICAL81 "Build bounded native 81-bit GIF-ROM reference" OFF)
if(JARVISX_BUILD_HIERARCHICAL81)
    if(NOT CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        message(FATAL_ERROR "hierarchical81 requires GCC or Clang")
    endif()
    find_package(OpenSSL 1.1.1 REQUIRED COMPONENTS Crypto)
    find_package(ZLIB 1.2.9 REQUIRED)
    add_executable(jarvisx-hierarchical81 src/hierarchical81_main.cpp)
    target_link_libraries(jarvisx-hierarchical81 PRIVATE OpenSSL::Crypto ZLIB::ZLIB)
    jarvisx_harden(jarvisx-hierarchical81)
endif()
