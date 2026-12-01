# Prints which of the given suites each build variant runs. It needs no compiler.
#
# usage: cmake -DSUITES="<suite>;..." [-DVARIANT=<variant>] [-DSKIP_UNSUPPORTED=ON] [-DHOST_FLOAT16=OFF]
#              -P list_variant_suites.cmake
#
# One line per variant and suite: "<variant> run <suite>" or "<variant> skip <suite>: <reason>". As in a
# build, a suite the variant cannot run is an error unless SKIP_UNSUPPORTED is on (CMSISDSP_TEST_SKIP_UNSUPPORTED
# there). HOST_FLOAT16=OFF describes a host compiler without float16, such as GCC on x86-64; a build probes it.
cmake_minimum_required(VERSION 3.23)
include(${CMAKE_CURRENT_LIST_DIR}/variants.cmake)

if(NOT DEFINED SUITES OR SUITES STREQUAL "")
    message(FATAL_ERROR "SUITES names no suite")
endif()
if(NOT DEFINED HOST_FLOAT16)
    set(HOST_FLOAT16 ON)
endif()
if(DEFINED VARIANT)
    if(NOT DEFINED variant_${VARIANT})
        message(FATAL_ERROR "Unknown variant '${VARIANT}'")
    endif()
    set(listed ${VARIANT})
else()
    set(listed ${dsp_test_variants})
endif()
foreach(v IN LISTS listed)
    if(NOT HOST_FLOAT16 AND NOT DEFINED target_${v} AND NOT DEFINED no_f16_${v})
        set(no_f16_${v} "${no_f16_host_compiler}")
    endif()
    dsp_test_select_suites(${v} "${SUITES}" "${SKIP_UNSUPPORTED}" run skipped)
    foreach(suite IN LISTS SUITES)
        if(suite IN_LIST run)
            message("${v} run ${suite}")
        else()
            dsp_test_suite_unsupported(${v} ${suite} reason)
            message("${v} skip ${suite}: ${reason}")
        endif()
    endforeach()
endforeach()
