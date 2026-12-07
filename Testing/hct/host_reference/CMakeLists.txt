# CMSIS-DSP built for the host CPU from its plain C code only: no Helium, MVE, Neon, DSP extension or loop
# unrolling. helia-core-tester records test goldens from it.
#
#   cmake -S Testing/hct/host_reference -B build/host-ref -DCMSISDSP_HOST_REFERENCE=ON
#   cmake --build build/host-ref
#
# writes build/host-ref/cmsis_dsp_host_reference.json (schema hct/host-reference/1): the archive and what a
# caller compiles and links with. Every refusal is a FATAL_ERROR: a reference built with fast math or with a
# vector path selected would produce wrong goldens without any sign of it.
#
# a*b + c is fused into one rounding, as the Cortex-M targets do: Arm GNU contracts it into VFMA there (GCC's
# default in GNU C, and -Ofast), and with products near 1e6 an unfused golden misses by more than the float
# tolerance. Nothing else may change IEEE results: no reassociation, no fast math. No vectorization either: the
# targets run these kernels as scalar code, and x86 GCC's SLP vectorizer pairs a complex product's two fused
# multiply-adds as one fused and one rounded product (vfmadd231ps, vmulps, vaddsubps).
#
# -DCMSISDSP_HOST_REFERENCE_ORDER=helium builds the variant the cortex-m55 goldens are recorded from (the
# profile's host_reference.variants). It differs in the kernels of HOST_REFERENCE_HELIUM_ORDER_KERNELS only: their
# Helium paths sum floats in lane order, which the plain C kernels cannot match within the float tolerance on
# wide inputs, or round a fixed-point FFT at other places, or (arm_biquad_cascade_df1_f32) compute four outputs at a
# time from the coefficients arm_biquad_cascade_df1_mve_init_f32 derives. Each is built from helium_order/<kernel>.c,
# plain C that rounds and sums as the Helium path does (run_mve_helium_order_reference.py and
# run_mve_fixed_fft_reference.py of Testing/Regression hold the others to their kernels bit for bit on the
# Corstone-300 model; the hct pack's cortex-m55 cases hold the biquad to its), and the plain C kernel stays in
# the archive as <kernel>_source_order. The manifest's
# reference_definitions says which build it describes.
cmake_minimum_required(VERSION 3.23)
project(cmsis_dsp_host_reference LANGUAGES C)

get_filename_component(DSP_ROOT "${CMAKE_CURRENT_LIST_DIR}/../../.." ABSOLUTE)
set(HOST_REFERENCE_SCHEMA "hct/host-reference/1")
set(HOST_REFERENCE_MANIFEST "${CMAKE_CURRENT_BINARY_DIR}/cmsis_dsp_host_reference.json")
set(HOST_REFERENCE_OPTIONS -O2 -fno-fast-math -ffp-contract=fast -fno-tree-vectorize -fno-tree-slp-vectorize)
# The macros that select a code path other than the plain C one, the Cortex-M features that imply them, and
# the two that change results or status codes (ROUNDING, MATRIXCHECK), which the manifest cannot carry. A
# host's own __ARM_NEON selects nothing: every Neon path is behind ARM_MATH_NEON.
set(HOST_REFERENCE_PATH_MACROS
    ARM_MATH_DSP ARM_MATH_MVEI ARM_MATH_MVEF ARM_MATH_HELIUM ARM_MATH_MVE_FLOAT16 ARM_MATH_AUTOVECTORIZE
    ARM_MATH_NEON ARM_MATH_NEON_EXPERIMENTAL ARM_MATH_NEON_FLOAT16 ARM_MATH_LOOPUNROLL
    ARM_MATH_ROUNDING ARM_MATH_MATRIX_CHECK __ARM_FEATURE_DSP __ARM_FEATURE_MVE)
# Flags that let the compiler change IEEE results (signed zeros, NaN and infinity handling, rounding of
# intermediates, reassociation, approximate functions); later -fno-fast-math does not undo all of them.
# Contraction is not among them: the build sets it, and a probe below checks that a*b + c is fused.
set(HOST_REFERENCE_UNSAFE_FP
    "(^|[ ;])(-Ofast|-ffast-math|-funsafe-math-optimizations|-fassociative-math|-freciprocal-math|-ffinite-math-only|-fno-signed-zeros|-fno-honor-nans|-fno-honor-infinities|-fexcess-precision=fast|-fcx-limited-range|-fcx-fortran-rules|-fapprox-func|-ffp-model=(fast|aggressive)|-mrecip(=[^ ;]*)?|-mfpmath=[^ ;]*387[^ ;]*|-fsingle-precision-constant|-ffp-eval-method=(double|extended))([ ;]|$)")
# Source/ options that change what the reference computes or builds; each must be OFF. ROUNDING and
# MATRIXCHECK change results and status codes, and the manifest cannot say they were set.
set(HOST_REFERENCE_OFF_OPTIONS
    HELIUM HELIUMEXPERIMENTAL MVEF MVEI MVEFLOAT16 NEON NEONEXPERIMENTAL AUTOVECTORIZE LOOPUNROLL DISABLEFLOAT16
    ARMAC5 FASTBUILD ROUNDING MATRIXCHECK)

function(host_reference_fail)
  string(JOIN "" reason ${ARGV})
  message(FATAL_ERROR "CMSIS-DSP host reference: ${reason}")
endfunction()

option(CMSISDSP_HOST_REFERENCE "Build the CMSIS-DSP host reference; this project builds nothing else" ON)
if(NOT CMSISDSP_HOST_REFERENCE)
  host_reference_fail("this project only builds the host reference; configure it with CMSISDSP_HOST_REFERENCE=ON")
endif()
set(CMSISDSP_HOST_REFERENCE_ORDER "source" CACHE STRING
    "The order float sums take: source (the plain C kernels) or helium (as the Helium paths of a few kernels)")
set(HOST_REFERENCE_HELIUM_ORDER_KERNELS
    ComplexMathFunctions/arm_cmplx_mult_cmplx_f32 MatrixFunctions/arm_mat_cmplx_mult_f32
    MatrixFunctions/arm_mat_vec_mult_f32 FilteringFunctions/arm_biquad_cascade_df1_f32
    TransformFunctions/arm_cfft_q15 TransformFunctions/arm_cfft_q31
    TransformFunctions/arm_rfft_q15 TransformFunctions/arm_rfft_q31)
if(NOT CMSISDSP_HOST_REFERENCE_ORDER MATCHES "^(source|helium)$")
  host_reference_fail("CMSISDSP_HOST_REFERENCE_ORDER names no order this project builds (source or helium)")
endif()
if(CMAKE_CROSSCOMPILING)
  host_reference_fail(
    "it is built for the host CPU; configure it without a cross toolchain (CMAKE_SYSTEM_NAME=${CMAKE_SYSTEM_NAME})")
endif()
if(NOT CMAKE_C_COMPILER_ID MATCHES "^(GNU|Clang|AppleClang)$")
  host_reference_fail("needs GCC or Clang for its floating-point flags (got ${CMAKE_C_COMPILER_ID})")
endif()
get_property(multi_config GLOBAL PROPERTY GENERATOR_IS_MULTI_CONFIG)
if(multi_config)
  host_reference_fail("needs a single-configuration generator such as Ninja or Unix Makefiles; ${CMAKE_GENERATOR} "
                      "builds one archive per configuration, and the manifest names one")
endif()
foreach(name IN LISTS HOST_REFERENCE_OFF_OPTIONS)
  if(DEFINED ${name} AND ${name})
    host_reference_fail("${name}=${${name}} changes what the reference computes or builds; leave it OFF")
  endif()
  set(${name} OFF CACHE BOOL "" FORCE)
endforeach()

# CC="cc -flag" puts the flag in CMAKE_C_COMPILER_ARG1.
set(flag_vars CMAKE_C_COMPILER_ARG1 CMAKE_C_FLAGS)
foreach(config DEBUG RELEASE RELWITHDEBINFO MINSIZEREL ${CMAKE_CONFIGURATION_TYPES} ${CMAKE_BUILD_TYPE})
  string(TOUPPER "${config}" config)
  list(APPEND flag_vars CMAKE_C_FLAGS_${config})
endforeach()
list(REMOVE_DUPLICATES flag_vars)
foreach(var IN LISTS flag_vars)
  if("${${var}}" MATCHES "${HOST_REFERENCE_UNSAFE_FP}")
    host_reference_fail("${var} contains '${CMAKE_MATCH_2}', which changes floating-point results; the reference "
                        "is built with ${HOST_REFERENCE_OPTIONS}")
  endif()
endforeach()
foreach(path IN ITEMS "${DSP_ROOT}" "${CMAKE_CURRENT_BINARY_DIR}" "${CMAKE_C_COMPILER}")
  if(path MATCHES "[\"\\\\]")
    host_reference_fail("path '${path}' contains a quote or backslash, which the manifest cannot carry")
  endif()
endforeach()

include(CheckCSourceCompiles)
# The probes compile and link as the archive does, launchers included.
list(APPEND CMAKE_TRY_COMPILE_PLATFORM_VARIABLES CMAKE_C_COMPILER_LAUNCHER CMAKE_C_LINKER_LAUNCHER)
function(host_reference_probe out_var definitions source)
  set(CMAKE_REQUIRED_INCLUDES "${DSP_ROOT}/Include")
  set(CMAKE_REQUIRED_DEFINITIONS -D__GNUC_PYTHON__ ${definitions})
  set(CMAKE_REQUIRED_QUIET ON)
  # A cached answer would survive a change of CMAKE_C_FLAGS between configures.
  unset(${out_var} CACHE)
  check_c_source_compiles("${source}" ${out_var})
  set(${out_var} "${${out_var}}" PARENT_SCOPE)
  unset(${out_var} CACHE)
endfunction()

# The flags select no code path: as given, before any header can hide them, then as Arm's headers derive them.
function(host_reference_path_macros include)
  set(found "")
  foreach(macro IN LISTS HOST_REFERENCE_PATH_MACROS)
    host_reference_probe(no_${macro} "" "${include}
#if defined(${macro})
#error ${macro}
#endif
int main(void) { return 0; }")
    if(NOT no_${macro})
      list(APPEND found ${macro})
    endif()
  endforeach()
  if(found)
    string(REPLACE ";" ", " found "${found}")
    host_reference_fail("the compile flags select a code path or change results (${found}); the reference is "
                        "the plain C build")
  endif()
endfunction()
host_reference_probe(trivial_compiles "" "int main(void) { return 0; }")
if(NOT trivial_compiles)
  host_reference_fail("the C compiler does not compile an empty program with these flags "
                      "(${CMAKE_C_COMPILER_LAUNCHER} ${CMAKE_C_COMPILER} ${CMAKE_C_COMPILER_ARG1} ${CMAKE_C_FLAGS})")
endif()
host_reference_path_macros("")
# CMAKE_CROSSCOMPILING stays false for a cross compiler named as CC or a --target in the flags; a program
# it builds does not run here.
include(CheckCSourceRuns)
unset(runs_on_host CACHE)
set(CMAKE_REQUIRED_QUIET ON)
check_c_source_runs("int main(void) { return 0; }" runs_on_host)
unset(CMAKE_REQUIRED_QUIET)
if(NOT runs_on_host)
  host_reference_fail("a program ${CMAKE_C_COMPILER} builds with these flags does not run on this host "
                      "(${CMAKE_HOST_SYSTEM_PROCESSOR}); the reference is built for the host CPU, not with a cross "
                      "compiler or a --target")
endif()
unset(runs_on_host CACHE)
host_reference_probe(arm_math_compiles "" "#include \"arm_math.h\"
int main(void) { return 0; }")
if(NOT arm_math_compiles)
  host_reference_fail("Include/arm_math.h does not compile for the host with these flags (${CMAKE_C_FLAGS})")
endif()
host_reference_path_macros("#include \"arm_math.h\"")

# x86-64 fuses only with FMA instructions, which its baseline lacks; AArch64 always has them.
host_reference_probe(host_is_x86 "" "
#if !defined(__x86_64__) && !defined(__i386__)
#error not x86
#endif
int main(void) { return 0; }")
if(host_is_x86)
  include(CheckCCompilerFlag)
  unset(fma_option_accepted CACHE)
  check_c_compiler_flag(-mfma fma_option_accepted)
  if(NOT fma_option_accepted)
    host_reference_fail("${CMAKE_C_COMPILER_ID} ${CMAKE_C_COMPILER_VERSION} does not accept -mfma, which an x86 host "
                        "needs to fuse a*b + c as the Cortex-M targets do")
  endif()
  unset(fma_option_accepted CACHE)
  list(APPEND HOST_REFERENCE_OPTIONS -mfma)
endif()
# GCC 13 and later, tuned for generic x86-64, leave a loop-carried sum += a*b unfused (avoid-fma-max-bits); the
# targets fuse it. The parameter is GCC's own, so it is added for GCC only.
if(CMAKE_C_COMPILER_ID STREQUAL "GNU")
  list(APPEND HOST_REFERENCE_OPTIONS --param=avoid-fma-max-bits=0)
endif()

# float16_t: the compiler's __fp16 where Arm's header defines it, else _Float16 (x86-64), else refuse.
host_reference_probe(native_fp16 "" "
#include \"arm_math_types.h\"
#include \"arm_math_types_f16.h\"
#if !defined(ARM_FLOAT16_SUPPORTED)
#error no float16_t
#endif
int main(void) { volatile float16_t h = (float16_t)1.0f; return (int)(float)h - 1; }")
set(float16_definitions "")
if(native_fp16)
  set(float16_type "__fp16")
else()
  set(float16_definitions "float16_t=_Float16" "ARM_FLOAT16_SUPPORTED=")
  set(probe_definitions "")
  foreach(definition IN LISTS float16_definitions)
    list(APPEND probe_definitions "-D${definition}")
  endforeach()
  host_reference_probe(float16_as_Float16 "${probe_definitions}" "
#include \"arm_math_types.h\"
#include \"arm_math_types_f16.h\"
#if !defined(ARM_FLOAT16_SUPPORTED)
#error no float16_t
#endif
int main(void) { volatile float16_t h = (float16_t)1.0f; return (int)(float)h - 1; }")
  if(NOT float16_as_Float16)
    host_reference_fail("the host C compiler (${CMAKE_C_COMPILER_ID} ${CMAKE_C_COMPILER_VERSION}) has no IEEE "
                        "float16 type (__fp16 or _Float16); use one that does, so every f16 kernel has a reference")
  endif()
  set(float16_type "_Float16")
endif()

# How float16 arithmetic is evaluated, pinned and then checked below, so every host with the same float16_t
# gives the same goldens. With __fp16, float16_t is storage-only, as on the Cortex-M55: its arithmetic is done
# in float and rounded at each assignment, and the kernels' explicit _Float16 operations round to half each,
# a*b + c once, as the M55's FP16 instructions (VFMA.F16) do. With _Float16, float16_t's own arithmetic is done
# in float and rounded at each assignment and cast, as the M55's float16_t is; the kernels' explicit _Float16
# a*b + c is then rounded to float and again to half, so those can differ from the target in the last bit. -fexcess-precision=standard gives both: a host with FP16 arithmetic has no excess precision.
set(f16_option "-fexcess-precision=standard")
if(float16_type STREQUAL "__fp16")
  set(f16_evaluation "in half, a*b + c fused")
  set(f16_probe_expected 2050)
else()
  set(f16_evaluation "in float, rounded at each assignment")
  set(f16_probe_expected 2048)
endif()
include(CheckCCompilerFlag)
unset(f16_option_accepted CACHE)
check_c_compiler_flag("${f16_option}" f16_option_accepted)
if(NOT f16_option_accepted)
  host_reference_fail("${CMAKE_C_COMPILER_ID} ${CMAKE_C_COMPILER_VERSION} does not accept ${f16_option}, which pins "
                      "float16 evaluation; use GCC, or Clang 16 or later")
endif()
unset(f16_option_accepted CACHE)
list(APPEND HOST_REFERENCE_OPTIONS "${f16_option}")

# What the flags do, whatever way they reached the compiler: float and double intermediates are rounded to
# their type (no x87 extended precision), a*b + c is fused in float, and float16 is evaluated as pinned above.
# (1 + 2^-23)^2 - (1 + 2^-22) is 2^-46 fused and 0 when the product is rounded first. 2048 + (1055/1024)(994/1024)
# is 2049 + 94 * 2^-20: 2050 when rounded to half once (a fused half FMA), and 2048 when it is first rounded to
# float (exactly 2049, a tie) or the product is first rounded to half (1).
include(CheckCSourceRuns)
string(JOIN " " CMAKE_REQUIRED_FLAGS ${HOST_REFERENCE_OPTIONS})
set(CMAKE_REQUIRED_INCLUDES "${DSP_ROOT}/Include")
set(CMAKE_REQUIRED_DEFINITIONS -D__GNUC_PYTHON__)
foreach(definition IN LISTS float16_definitions)
  list(APPEND CMAKE_REQUIRED_DEFINITIONS "-D${definition}")
endforeach()
set(CMAKE_REQUIRED_QUIET ON)
foreach(probe IN ITEMS float double float16)
  unset(evaluates_${probe} CACHE)
endforeach()
check_c_source_runs("
int main(void) { volatile float x = 1.0f, y = 5.9604644775390625e-08f; float d = (x + y) - x; return d != 0.0f; }"
                    evaluates_float)
check_c_source_runs("
int main(void) { volatile double x = 1.0, y = 1.1102230246251565e-16; double d = (x + y) - x; return d != 0.0; }"
                    evaluates_double)
unset(fuses_float CACHE)
# Both forms the kernels use: a product and a difference in two statements, and a loop-carried sum += a*b.
check_c_source_runs("
static float dot(const float *a, const float *b, unsigned n)
{
    float sum = 0.0f;
    while (n > 0U) {
        sum += (*a++) * (*b++);
        n--;
    }
    return sum;
}
float (*volatile dot_fn)(const float *, const float *, unsigned) = dot;
int main(void)
{
    static const float x[2] = {1.0f, 0x1.000002p0f}, y[2] = {-0x1.000004p0f, 0x1.000002p0f};
    volatile float a = 0x1.000002p0f, c = 0x1.000004p0f;
    float p = a * a;
    float r = p - c;
    return r != 0x1p-46f || dot_fn(x, y, 2U) != 0x1p-46f;
}" fuses_float)
check_c_source_runs("
#include \"arm_math_types.h\"
#include \"arm_math_types_f16.h\"
int main(void)
{
    volatile float16_t s = (float16_t)2048.0f, a = (float16_t)1.0302734375f, b = (float16_t)0.970703125f;
    float16_t r = s;
    r += (_Float16)a * (_Float16)b;
    return (float)r != ${f16_probe_expected}.0f;
}" evaluates_float16)
foreach(probe IN ITEMS float double)
  if(NOT evaluates_${probe})
    host_reference_fail("${probe} intermediates are not rounded to ${probe} with these flags "
                        "(${CMAKE_C_COMPILER_ARG1} ${CMAKE_C_FLAGS} ${CMAKE_REQUIRED_FLAGS}); the reference needs IEEE "
                        "${probe} evaluation (on x86-64, SSE rather than x87)")
  endif()
endforeach()
if(NOT fuses_float)
  host_reference_fail("a*b + c is not fused into one rounding with these flags (${CMAKE_C_COMPILER_ARG1} "
                      "${CMAKE_C_FLAGS} ${CMAKE_REQUIRED_FLAGS}), as it is on the Cortex-M targets; the reference "
                      "needs -ffp-contract=fast and a CPU with FMA instructions (on x86-64, -mfma)")
endif()
if(NOT evaluates_float16)
  host_reference_fail("float16_t (${float16_type}) is not evaluated ${f16_evaluation} with these flags "
                      "(${CMAKE_C_COMPILER_ARG1} ${CMAKE_C_FLAGS} ${CMAKE_REQUIRED_FLAGS}), so its goldens would "
                      "depend on the host; with __fp16 the host needs FP16 arithmetic (on AArch64, +fp16 in -march)")
endif()
foreach(probe IN ITEMS float double float16)
  unset(evaluates_${probe} CACHE)
endforeach()
unset(fuses_float CACHE)
unset(CMAKE_REQUIRED_FLAGS)
unset(CMAKE_REQUIRED_INCLUDES)
unset(CMAKE_REQUIRED_DEFINITIONS)

set(HOST ON CACHE BOOL "" FORCE)
set(CMSISDSP_INSTALL OFF CACHE BOOL "" FORCE)
add_subdirectory("${DSP_ROOT}/Source" cmsisdsp)
target_compile_options(CMSISDSP PRIVATE ${HOST_REFERENCE_OPTIONS})
target_compile_definitions(CMSISDSP PUBLIC ${float16_definitions})
# Catches path macros added to the target itself, which the configure probes cannot see.
target_sources(CMSISDSP PRIVATE "${CMAKE_CURRENT_LIST_DIR}/host_reference_guard.c")

set(reference_definitions "")
if(CMSISDSP_HOST_REFERENCE_ORDER STREQUAL "helium")
  get_target_property(library_sources CMSISDSP SOURCES)
  get_target_property(library_source_dir CMSISDSP SOURCE_DIR)
  foreach(kernel IN LISTS HOST_REFERENCE_HELIUM_ORDER_KERNELS)
    get_filename_component(name "${kernel}" NAME)
    set(plain_c "${DSP_ROOT}/Source/${kernel}.c")
    set(helium_order "${CMAKE_CURRENT_LIST_DIR}/helium_order/${name}.c")
    # Without its plain C source in the library, the kernel would not be renamed and the archive could define it
    # twice. CMake compiles a file once however often it is listed, as the fixed-point FFTs are.
    set(found FALSE)
    foreach(source IN LISTS library_sources)
      get_filename_component(source "${source}" ABSOLUTE BASE_DIR "${library_source_dir}")
      if(source STREQUAL plain_c)
        set(found TRUE)
      endif()
    endforeach()
    if(NOT found)
      host_reference_fail("the helium order replaces ${kernel}.c, which the library does not build")
    endif()
    if(NOT EXISTS "${helium_order}")
      host_reference_fail("no helium-order source for ${name} (${helium_order})")
    endif()
    set_property(SOURCE "${plain_c}" TARGET_DIRECTORY CMSISDSP APPEND PROPERTY
                 COMPILE_DEFINITIONS "${name}=${name}_source_order")
    target_sources(CMSISDSP PRIVATE "${helium_order}")
    set_property(SOURCE "${helium_order}" TARGET_DIRECTORY CMSISDSP APPEND PROPERTY
                 COMPILE_DEFINITIONS CMSISDSP_HOST_REFERENCE_ORDER_HELIUM)
  endforeach()
  set(reference_definitions "\"CMSISDSP_HOST_REFERENCE_ORDER\": \"helium\"")
endif()

set(options ${HOST_REFERENCE_OPTIONS})
string(REPLACE ";" "\", \"" options "${options}")
set(includes "$<FILTER:$<REMOVE_DUPLICATES:$<TARGET_PROPERTY:CMSISDSP,INTERFACE_INCLUDE_DIRECTORIES>>,INCLUDE,.+>")
set(defines "$<FILTER:$<REMOVE_DUPLICATES:$<TARGET_PROPERTY:CMSISDSP,INTERFACE_COMPILE_DEFINITIONS>>,INCLUDE,.+>")
file(GENERATE OUTPUT "${HOST_REFERENCE_MANIFEST}" CONTENT "{
  \"schema\": \"${HOST_REFERENCE_SCHEMA}\",
  \"library\": \"cmsis-dsp\",
  \"source_dir\": \"${DSP_ROOT}\",
  \"archive\": \"$<TARGET_FILE:CMSISDSP>\",
  \"include_dirs\": [\"$<JOIN:${includes},\", \">\"],
  \"compile_definitions\": [\"$<JOIN:${defines},\", \">\"],
  \"library_compile_options\": [\"${options}\"],
  \"link_libraries\": [\"m\"],
  \"float16_type\": \"${float16_type}\",
  \"reference_definitions\": {${reference_definitions}},
  \"c_compiler\": {
    \"path\": \"${CMAKE_C_COMPILER}\",
    \"id\": \"${CMAKE_C_COMPILER_ID}\",
    \"version\": \"${CMAKE_C_COMPILER_VERSION}\"
  }
}
")
message(STATUS "CMSIS-DSP host reference: ${CMAKE_C_COMPILER_ID} ${CMAKE_C_COMPILER_VERSION}, "
               "float16_t = ${float16_type} (evaluated ${f16_evaluation}), float sums in "
               "${CMSISDSP_HOST_REFERENCE_ORDER} order, manifest ${HOST_REFERENCE_MANIFEST}")
