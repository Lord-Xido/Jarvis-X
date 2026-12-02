add_executable(jarvisx-omega3-recursive-firmware jarvis_omega_opt.cpp)
jarvisx_harden(jarvisx-omega3-recursive-firmware)
foreach(mode IN ITEMS smoke million)
    if(mode STREQUAL "smoke")
        set(iterations 1000)
    else()
        set(iterations 1000000)
    endif()
    set(workdir "${CMAKE_CURRENT_BINARY_DIR}/${mode}")
    file(MAKE_DIRECTORY "${workdir}")
    add_test(NAME omega3-recursive-firmware-${mode}
        COMMAND jarvisx-omega3-recursive-firmware ${iterations}
            "${CMAKE_CURRENT_SOURCE_DIR}/jarvis_omega_opt.cpp")
    set_tests_properties(omega3-recursive-firmware-${mode} PROPERTIES
        TIMEOUT 300 WORKING_DIRECTORY "${workdir}"
        PASS_REGULAR_EXPRESSION "full_reverse=PASS")
endforeach()
set_tests_properties(omega3-recursive-firmware-million PROPERTIES LABELS "long;omega3")
