# Bounded 8K UHD toroidal framebuffer pipeline (CPU reference).
add_executable(jarvisx-8k-inward-framebuffer
    src/streaming_framebuffer3d_main.cpp
)
set_target_properties(jarvisx-8k-inward-framebuffer PROPERTIES
    OUTPUT_NAME "DrMoagi-8K-Inward-Framebuffer"
)
jarvisx_include_runtime(jarvisx-8k-inward-framebuffer)
jarvisx_harden(jarvisx-8k-inward-framebuffer)

add_executable(jarvisx-8k-inward-framebuffer-tests
    tests/streaming_framebuffer3d_tests.cpp
)
jarvisx_include_runtime(jarvisx-8k-inward-framebuffer-tests)
jarvisx_harden(jarvisx-8k-inward-framebuffer-tests)
add_test(NAME 8k-inward-framebuffer-regressions COMMAND jarvisx-8k-inward-framebuffer-tests)
set_tests_properties(8k-inward-framebuffer-regressions PROPERTIES TIMEOUT 30)
add_test(NAME 8k-inward-framebuffer-smoke
    COMMAND jarvisx-8k-inward-framebuffer --width 128 --height 96 --frames 2)
set_tests_properties(8k-inward-framebuffer-smoke PROPERTIES TIMEOUT 30)

# Native 80K-resolution profile: distinct from 80K-total-pixel and 8K references.
add_executable(jarvisx-native-80k-graphics
    src/native_80k_graphics_main.cpp
)
set_target_properties(jarvisx-native-80k-graphics PROPERTIES
    OUTPUT_NAME "DrMoagi-Native-Virtual-80K-Graphics")
jarvisx_include_runtime(jarvisx-native-80k-graphics)
jarvisx_harden(jarvisx-native-80k-graphics)
add_test(NAME native-80k-graphics-regressions
    COMMAND jarvisx-native-80k-graphics --self-test)
add_test(NAME native-80k-graphics-bounded-smoke
    COMMAND jarvisx-native-80k-graphics --first-tile 1799 --tiles 4 --frame 50)
set_tests_properties(native-80k-graphics-regressions native-80k-graphics-bounded-smoke
    PROPERTIES TIMEOUT 30)
