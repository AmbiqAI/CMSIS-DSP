# The CMSIS-DSP library helia-core-tester (hct) links its FVP tests against (hct-library.yaml `build`).
#
# hct compiles the library with -Ofast, which lets the compiler reassociate float sums. With
# ARM_MATH_LOOPUNROLL, GCC then sums each unrolled block of arm_mat_cmplx_mult_f32 as four vfma and then
# four vfms instead of in source order, while the recorded goldens come from a host build that sums in
# source order (Testing/hct/host_reference). -fno-associative-math keeps source order and still allows
# a*b + c to contract to vfma. It holds whichever side of -Ofast it lands on.
#
# This project exists for hct only: the shipped build (Source/), the Arm test suites and every other
# consumer keep their own flags.
cmake_minimum_required(VERSION 3.15)
project(CMSISDSPHct LANGUAGES C)

if(NOT CMAKE_C_COMPILER_ID MATCHES "^(GNU|Clang|ARMClang)$")
  message(FATAL_ERROR "Testing/hct/target: no source-order float option is known for ${CMAKE_C_COMPILER_ID}; "
                      "the FVP tests' goldens assume source order")
endif()

add_subdirectory("${CMAKE_CURRENT_LIST_DIR}/../../../Source" CMSISDSP)
if(NOT TARGET CMSISDSP)
  message(FATAL_ERROR "Testing/hct/target: Source/ defines no CMSISDSP target")
endif()
target_compile_options(CMSISDSP PRIVATE -fno-associative-math)
