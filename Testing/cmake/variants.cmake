# The build variants of the test framework, and which suites a variant can run. CMakeLists.txt includes this
# file; list_variant_suites.cmake reads it without a compiler.
#
# Each variant compiles a different set of code paths. The variant sets the Source/ options itself, so a
# build directory always matches its name.
#   Host:        A: loop unrolling (the default)    B: no loop unrolling
#                C: ARM_MATH_MATRIX_CHECK and ARM_MATH_ROUNDING    I: DISABLEFLOAT16
#   MPS2 AN386 on QEMU (toolchains/arm-none-eabi-gcc.cmake):
#                D: Cortex-M4F with the DSP extension, loop unrolling    E: the same without loop unrolling
#   Corstone-300 (toolchains/arm-none-eabi-gcc.cmake):
#                F: Cortex-M55, scalar code written for auto-vectorization (AUTOVECTORIZE), no MVE intrinsics
#                G: Cortex-M55, Helium intrinsics (MVE-F and MVE-I)
#                H: Cortex-M55 without MVE floating point (+nomve.fp): MVE-I intrinsics, scalar float code
set(dsp_test_variants A B C I D E F G H)
set(variant_A LOOPUNROLL=ON  MATRIXCHECK=OFF ROUNDING=OFF DISABLEFLOAT16=OFF AUTOVECTORIZE=OFF HELIUM=OFF MVEI=OFF)
set(variant_B LOOPUNROLL=OFF MATRIXCHECK=OFF ROUNDING=OFF DISABLEFLOAT16=OFF AUTOVECTORIZE=OFF HELIUM=OFF MVEI=OFF)
set(variant_C LOOPUNROLL=ON  MATRIXCHECK=ON  ROUNDING=ON  DISABLEFLOAT16=OFF AUTOVECTORIZE=OFF HELIUM=OFF MVEI=OFF)
set(variant_I LOOPUNROLL=ON  MATRIXCHECK=OFF ROUNDING=OFF DISABLEFLOAT16=ON  AUTOVECTORIZE=OFF HELIUM=OFF MVEI=OFF)
set(variant_D LOOPUNROLL=ON  MATRIXCHECK=OFF ROUNDING=OFF DISABLEFLOAT16=OFF AUTOVECTORIZE=OFF HELIUM=OFF MVEI=OFF)
set(variant_E LOOPUNROLL=OFF MATRIXCHECK=OFF ROUNDING=OFF DISABLEFLOAT16=OFF AUTOVECTORIZE=OFF HELIUM=OFF MVEI=OFF)
set(variant_F LOOPUNROLL=ON  MATRIXCHECK=OFF ROUNDING=OFF DISABLEFLOAT16=OFF AUTOVECTORIZE=ON  HELIUM=OFF MVEI=OFF)
set(variant_G LOOPUNROLL=ON  MATRIXCHECK=OFF ROUNDING=OFF DISABLEFLOAT16=OFF AUTOVECTORIZE=OFF HELIUM=ON  MVEI=OFF)
set(variant_H LOOPUNROLL=ON  MATRIXCHECK=OFF ROUNDING=OFF DISABLEFLOAT16=OFF AUTOVECTORIZE=OFF HELIUM=OFF MVEI=ON)
foreach(v D E)
    set(target_${v} mps2_an386)
    set(cpu_flags_${v} -mcpu=cortex-m4 -mfpu=fpv4-sp-d16 -mfloat-abi=hard)
endforeach()
foreach(v F G H)
    set(target_${v} corstone300)
endforeach()
set(cpu_flags_F -mcpu=cortex-m55 -mfloat-abi=hard)
set(cpu_flags_G -mcpu=cortex-m55 -mfloat-abi=hard)
set(cpu_flags_H -mcpu=cortex-m55+nomve.fp -mfloat-abi=hard)

# no_f16_<variant> says why a variant cannot run a float16 suite; a variant without it can. A variant whose
# float16 code builds but cannot run belongs here too. F, G and H keep MVE and load a float16 with VLDR.16;
# with +nomve Arm GNU 14.3 loads one with the Advanced SIMD VLD1, which is undefined on Cortex-M55.
foreach(v D E)
    # GCC has no __fp16 for Cortex-M4, so the float16 kernels compile to nothing.
    set(no_f16_${v} "Cortex-M4 has no __fp16")
endforeach()
foreach(v IN LISTS dsp_test_variants)
    if("DISABLEFLOAT16=ON" IN_LIST variant_${v})
        set(no_f16_${v} "variant ${v} builds with DISABLEFLOAT16")
    endif()
endforeach()
# Whether a host variant has float16 also depends on the host compiler, which CMakeLists.txt probes.
set(no_f16_host_compiler "the host compiler has no __fp16")

# dsp_test_suite_unsupported(<variant> <suite> <reason_var>): sets <reason_var> to why the variant cannot run
# the suite, or to an empty string when it can.
function(dsp_test_suite_unsupported variant suite reason_var)
    set(${reason_var} "" PARENT_SCOPE)
    if(suite MATCHES "F16$" AND DEFINED no_f16_${variant})
        set(${reason_var} "${no_f16_${variant}}" PARENT_SCOPE)
    endif()
endfunction()

# dsp_test_select_suites(<variant> <suites> <skip_unsupported> <run_var> <skipped_var>): splits the requested
# suites into those the variant runs and those it cannot run. Without <skip_unsupported> a suite the variant
# cannot run is an error.
function(dsp_test_select_suites variant suites skip_unsupported run_var skipped_var)
    set(run)
    set(skipped)
    foreach(suite IN LISTS suites)
        dsp_test_suite_unsupported(${variant} ${suite} reason)
        if(reason STREQUAL "")
            list(APPEND run ${suite})
        elseif(skip_unsupported)
            list(APPEND skipped ${suite})
        else()
            message(FATAL_ERROR "Suite ${suite} needs float16: ${reason}")
        endif()
    endforeach()
    set(${run_var} "${run}" PARENT_SCOPE)
    set(${skipped_var} "${skipped}" PARENT_SCOPE)
endfunction()
