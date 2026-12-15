## Q31 sine and cosine regression

`mve_sin_cos_q31.c` checks both outputs of `arm_sin_cos_q31` exactly against the integer interpolation model in
`run_mve_sin_cos_q31.py`. The 4621 inputs include the two segments adjacent to the table's −1 entry, with 256
fractional steps and endpoint neighbours, quadrant boundaries ±1 LSB, range endpoints, zero, the input
`0xC0300000`, and 4096 seeded full-range samples. The runner also compares the model's cosine on those segments
to float64 `cos`, with a bound of `(2π/512)^4/384 + 16/2^31` (cubic Hermite error plus quantization).
It builds the plain C kernel for both `cortex-m55` and `cortex-m55+nomve` and requires
`PASS: 4621 sin_cos_q31 cases (helium)` and `(scalar)`. It accepts the usual `--cmsis-core`, `--cortex-dfp`,
`--fvp` or `--fvp-root`, `--compiler`, `--linker`, `--opt`, `--platform-linker` and `--build-dir` options.
For a negative control, `--source` takes an upstream `arm_sin_cos_q31.c`; both images must report an overflow
case and a failure summary. `test_run_mve_sin_cos_q31.py` pins the model's table, coverage, accuracy and verdict.

# Standalone MVE matrix-tail regression

`mve_matvec_tail.c` runs the handwritten f32 matrix-vector kernel with an
MPU-inaccessible region immediately after the matrix. It checks 63 shapes:
1–7 rows and 1–9 columns, covering the 4/2/1-row paths, all vector tail lengths,
and full-vector cases. Results are compared with double-precision accumulation
of exactly representable inputs; output canaries detect boundary writes.

The test intentionally provides no matrix padding. Upstream's general
vector-buffer documentation allows three words of readable padding; this test
qualifies the stronger boundary behavior of the proposed predicated loads.
It does not change padding requirements for other functions or measure speed.

Requirements: Arm GNU compiler, CMSIS-Core headers, Cortex_DFP and the Linux
Corstone-300 FVP. No dependencies are downloaded by the runner. From the
repository root:

```sh
python3 Testing/Regression/run_mve_matvec_tail.py \
  --cmsis-core /path/to/CMSIS_6/CMSIS/Core \
  --cortex-dfp /path/to/Cortex_DFP \
  --fvp-root /path/to/corstone300_download \
  --build-dir /tmp/cmsis-matvec-regression
```

Every Corstone-300 runner here takes the same dependency options. `--fvp-root`
names the model package (with `models/Linux64_GCC-9.3/`); `--fvp` names the
`FVP_Corstone_SSE-300_Ethos-U55` executable instead, as installed by
`Testing/cmake/vcpkg-configuration.json`. `--platform-linker` defaults to
`Testing/cmake/target/corstone300_tests.ld`, the layout of the CMake target
builds; the Ethos-U core-platform `targets/corstone-300/platform.ld` still works.

A runner given an upstream kernel (`--source`, or its `--matrix-source`,
`--fir-source`, `--decimate-source` or `--tables-source`) is a negative
control: it exits 0 only when the run reports a `FAIL:` line and not the
`PASS:` line, and 1 otherwise. `.github/workflows/fvp-regressions.yml` runs
each runner that a pull request touches at `-O2` and `-O3` with Arm GNU
14.3.1 and, where the runner takes `--linker`, ATfE 20.1.0, then its negative
control against the upstream base; `fvp_ci_plan.py` holds the mapping.

The planner deals the selected runners, sorted by name, round-robin into at
most `--shards` jobs (default 4), and `fvp_ci_run.py` runs one job's runners
in turn, going on after a failure and printing a line per runner. A pull
request that changes `fvp_ci_plan.py` selects the runners whose `RUNNERS`
entry is new or differs from the one at `--base` (the base branch). If
anything else that decides selection differs, such as `SHARED` or a
function, or the base file cannot be read, it selects every runner. A change
to `fvp_ci_run.py` or the workflow selects every runner. To see a plan:

    python3 Testing/Regression/fvp_ci_plan.py --all
    git diff --name-only origin/ambiq/integration > changed.txt
    python3 Testing/Regression/fvp_ci_plan.py --changed changed.txt --base origin/ambiq/integration

For the negative control, save the unpatched `arm_mat_vec_mult_f32.c` outside
the checkout and pass its absolute path through `--matrix-source`. It must
report `FAIL: matrix tail access rows=1 cols=1`; the patched source must report
`PASS: 63 MVE matrix-tail cases`. The runner checks the output as well as the
model status because UART-triggered shutdown alone does not encode pass/fail.
This focused regression complements, rather than replaces, the upstream suites.

## PID initialization single-saturation regression

`run_pid_init_single_saturation.py` generates exact Python integer references for
`arm_pid_init_q31` and `arm_pid_init_q15`: A0 is the saturated sum of Kp, Ki and Kd,
A1 the saturated negation of Kp + 2Kd, and A2 is Kd. Each type has the D1 and D2
cases from #152, all combinations of the two extrema, all 729 combinations of
MIN, MIN+1, −0.5, −1 LSB, zero, 1 LSB, 0.5, MAX−1 and MAX, and 512 seeded
gain triples. Both reset flags are checked with initially nonzero state.

The runner builds Cortex-M55 DSP (`+nomve`) and plain C (`+nomve+nodsp`) images,
and a DSP image with `ARM_MATH_BIG_ENDIAN` defined to check the other q15 packed
coefficient layout. This last image tests the packing branch, not native
big-endian execution. Each image must report `PASS: 5008 PID initialization
cases (<image>)`. It accepts the same dependency, compiler, linker and
optimization options as the matrix-tail runners. With `--source` naming the
upstream `arm_pid_init_q31.c`, the negative control must report
`FAIL: q31 D1 flag=0 A0 case=0 ...` in each image; the runner accepts the control
only when that failure occurs and no PASS is printed.

## Q15 PID DSP exactness regression

`dsp_pid_q15_exact.c` checks `arm_pid_q15` and `arm_pid_reset_q15` against
the plain C arithmetic in `run_dsp_pid_q15_exact.py`. It sets the derived
coefficients directly, independently of initialization, and checks each output
and state in 1,138 sequences: every combination of -32768, -1, 0, 1 and
32767 for A0, A1, A2 and the first input, a both-negative reproducer, and
512 seeded full-range cases. Each sequence starts with a specified state,
makes four calls, resets and checks all state words, then makes another call.
Both saturation endpoints and state carry are covered.

The runner builds Cortex-M55 DSP (`+nomve`, with and without unaligned
access) and plain C (`+nomve+nodsp`) images with the same dependency options
as above:

```sh
python3 Testing/Regression/run_dsp_pid_q15_exact.py <dependency options> --build-dir /path/to/build
```

For the negative control pass `--source /path/to/upstream/controller_functions.h`.
The DSP image must report `FAIL: case=0 call=0 got=1 expected=0`; the runner
checks that specific failure and returns success only when it is observed.
This Corstone-300 model does not provide a Cortex-M4 execution target.
A fourth DSP image, `dsp_be_packing`, defines `ARM_MATH_BIG_ENDIAN` with
`-mno-unaligned-access` on the little-endian model, so it runs the big-endian
packed-state branch against gains packed the big-endian way. It checks that
branch's arithmetic only; no image runs on a big-endian target.

## IIR lattice state copy regression

`iir_lattice_state_copy.c` checks `arm_iir_lattice_q15` and
`arm_iir_lattice_q31` against the plain C arithmetic in
`run_iir_lattice_state_copy.py`. Each case initializes one instance, sets a
specified state and makes three consecutive calls; after each call it checks
every output and the whole state buffer (`numStages + blockSize` entries)
exactly, with guard words after the output and the state. There are 126 cases
per type: numStages 1, 2, 3, 4, 5, 8 and 9 by blockSize 1, 2, 3, 4, 5 and 7,
each with seeded full-range, endpoint (including -32768 and INT32_MIN) and
scaled data. The q31 ladder coefficients stay within 2^27 so the 64-bit
accumulator cannot wrap.

The runner builds three Cortex-M55 images with the same dependency options as
above: DSP with loop unrolling (`dsp_unroll`, `+nomve` with
`-DARM_MATH_LOOPUNROLL`), DSP without it (`dsp`, `+nomve`) and plain C
(`plain_c`, `+nomve+nodsp`). Each image stops at compile time if
`ARM_MATH_DSP` or `ARM_MATH_LOOPUNROLL` is not what its name says.

```sh
python3 Testing/Regression/run_iir_lattice_state_copy.py <dependency options> --build-dir /path/to/build
```

For the negative control pass `--source /path/to/upstream/arm_iir_lattice_q15.c`
and/or `--source /path/to/upstream/arm_iir_lattice_q31.c`. The upstream DSP
path without loop unrolling moves back `numStages - 1` state entries, so the
`dsp` image must print exactly the FAIL lines the model of that copy gives
(starting `FAIL: q15 case=0 stages=1 block=1 call=0 state=0`, 252 cases with
both files), and `dsp_unroll` and `plain_c` must pass; the runner returns
success only then.

## Fixed-point companion

`mve_matvec_tail_fixed.c` applies the same MPU-guarded check to the Q7, Q15,
and Q31 kernels: 1–7 rows and 1–17 columns per datatype, 357 cases in all.
Each case compares the guarded run with a run on readable nonzero padding
(identical output) and with a scalar 64-bit accumulation (within one LSB).
The runner `run_mve_matvec_tail_fixed.py` takes the same dependency options
as the f32 runner. `--datatype q7|q15|q31` compiles and runs one kernel only
and expects `PASS: 119 MVE fixed-point matrix-tail cases`; the default `all`
expects 357.

The negative control is per datatype, because the first fault ends the run:
save the unpatched `arm_mat_vec_mult_<type>.c` outside the checkout and pass

```sh
python3 Testing/Regression/run_mve_matvec_tail_fixed.py ... \
  --datatype q15 --matrix-source /path/to/upstream/arm_mat_vec_mult_q15.c
```

which must report `FAIL: Q15 matrix tail access rows=1 cols=1`. Repeat for
`q7` and `q31`.

## FIR f32 state-bound regression

`mve_fir_f32_state_bound.c` places the `arm_fir_f32` state buffer against an
MPU guard for 1–20 taps and 1–12 samples per block (240 cases, covering the 1–4, 5–8, 9–12, 13–16, and 17+ tap paths) and, after a
recovered MemManage fault, grows the buffer one element at a time until the
kernel runs without touching the guard. It records for each case how many
elements beyond the documented `numTaps + 2 * blockSize - 1` were touched
and whether any were stored to. The pass condition is no stores past the
documented length and no reads past `4 * ceil(numTaps / 4) + 2 * blockSize - 1`,
the rounding the coefficient array already needs; outputs are checked against
a double-precision reference in every case.

```sh
python3 Testing/Regression/run_mve_fir_f32_state_bound.py <dependency options> \
  --build-dir /path/to/build
```

The input block ends at a second guard, and the initializer must have
cleared everything the kernel reads. For the negative control, pass the
unpatched `arm_fir_f32.c` through `--fir-source`; its residual input copy
reads past the input block, which no amount of state padding cures, so it
must report `FAIL: numTaps=1 blockSize=1 still faults with 16 extra elements`.

## Q31 CFFT guard regression (compiler check)

`mve_cfft_q31_guard.c` runs the MVE Q31 complex FFT, forward and inverse,
for lengths 16 to 1024 on a buffer that starts immediately after an
MPU-inaccessible guard, with canary padding above it, and checks the result
against a double-precision DFT (14 cases). The final radix-4 stage gathered
with `vldrwq_gather_base_wb_s32` and then addressed relative to the
written-back base; a compiler that issues those accesses from the
pre-writeback base touches 64 bytes below each block. Arm GNU Toolchain
15.2.Rel1 does so at -O1 and above, not at -O0 (`FAIL: CFFT Q31 forward
length 16 touched the guard`); 14.3.Rel1 and 15.3.Rel1 pass. The last stage
of the four CFFT kernels now advances the address vector with `vaddq_n_u32`
and gathers without writeback, so the test passes under 15.2.Rel1 too. The
runner takes `--compiler` (Arm GNU, or ATfE clang, which compiles with
`--target=arm-none-eabihf` and links with `--linker`, an Arm GNU driver) and
`--opt O2|O3` so the toolchains can be exercised:

```sh
python3 Testing/Regression/run_mve_cfft_q31_guard.py <dependency options> \
  --compiler /path/to/arm-gnu-15.2/bin/arm-none-eabi-gcc --opt O2 --build-dir /path/to/build
```

For the negative control, save an `arm_cfft_q31.c` that still uses the
writeback gather (for example from `99dae6a2`) outside the checkout, pass it
through `--source` and compile with Arm GNU 15.2.1; it must report
`FAIL: CFFT Q31 forward length 16 touched the guard`.

Under a correct compiler the upstream kernel reads one element past the
buffer for the 16-point transform, which is why the upper side is padding
rather than a second guard.

## Q15 CFFT alignment regression

`arm_cfft_q15` documents no alignment requirement beyond the q15 element, so
a buffer at 2 mod 4 is a valid argument (and reaches the kernel through
`arm_rfft_q15` and `arm_mfcc_q15`, which run it on caller buffers). The
upstream Helium kernel loaded complex pairs as words — the final radix-4
stage with `vldrwq_gather_base_s32`/`vstrwq_scatter_base_s32`, the in-place
bit reversal (`arm_bitreversal_16_inpl_mve`) with 32-bit gathers through a
`(uint32_t *)` cast — which takes an UNALIGNED UsageFault on such a buffer
on Cortex-M55. The kernel and the bit reversal now use 16-bit gathers and
scatters with interleaved halfword offsets, which load the same register
contents from any halfword-aligned buffer, so the results are bit-identical
to the word gathers on aligned buffers.

`mve_cfft_q15_unaligned.c` runs every length 16 to 4096, forward and
inverse, `bitReverseFlag` 0 and 1, on a word-aligned buffer and on the same
data at offset 2 (72 calls), and requires the two outputs to be
bit-identical. The buffer ends at an MPU-inaccessible guard and canary bytes
fill the rest of its slot; the natural-order outputs are checked against a
double-precision FFT (the worst case measured on the FVP is 5.5 LSB at
length 4096, checked against a 32 LSB bound), and an FNV-1a hash of every
aligned output is printed so logs of different kernels or compilers can be
compared for aligned bit-identity. `run_mve_cfft_q15_unaligned.py` builds a
Helium image and a DSP-extension image (`-mcpu=cortex-m55+nomve`), and each
must print its `PASS: 72 CFFT Q15 alignment calls (helium)` or `(dsp)` line:

```sh
python3 Testing/Regression/run_mve_cfft_q15_unaligned.py <dependency options> \
  --compiler arm-none-eabi-gcc --opt O3 --build-dir /path/to/build
```

An UNALIGNED UsageFault inside a call is recovered by rewriting the stacked
return address and counted, so a faulting kernel reports every faulting call
instead of dying on the first one (the FVP raises the fault like hardware).
A guard hit by an armed call is recovered and counted the same way; outside
a call it still ends the run. For the negative control, pass the upstream
`arm_cfft_q15.c` through `--source` and the upstream `arm_vec_fft.h` through
`--vec-fft-header`; only the Helium image is then built, and it must report
one `FAULT: CFFT Q15 ... offset 2 UFSR 0x0100 PC ...` line per unaligned
call and a `FAIL: ... of 72 CFFT Q15 calls faulted (helium)` summary (the
upstream kernel also reads past the end of every aligned buffer into the
guard — the over-read this fork fixed separately — so it reports a
`... offset 0 guard MMFAR ...` line per aligned call too, 72 faults in all).

## Predicated tail loads, f32 and u32 kernels

`mve_tail_loads_f32.c` runs sixteen f32/u32 vector kernels whose final partial
block was loaded with an unpredicated `vld1q` after `vctp32q` (reading up to
three elements past each source), plus `arm_mat_add_f32` and `arm_mat_sub_f32`
for coverage, with every source buffer ending at an MPU-inaccessible region:
`arm_abs_f32`, `arm_negate_f32`, `arm_offset_f32`, `arm_scale_f32`,
`arm_add_f32`, `arm_sub_f32`, `arm_mult_f32`, `arm_and_u32`, `arm_or_u32`,
`arm_xor_u32`, `arm_not_u32`, `arm_dot_prod_f32`, `arm_accumulate_f32`,
`arm_mse_f32`, `arm_absmin_f32`, `arm_mat_scale_f32`. Block sizes 1 to 8 and
matrices of one and two rows by 1 to 8 columns, 168 cases, compared with
double-precision references; output canaries detect boundary writes.

`run_mve_tail_loads.py --group f32` takes the dependency options of the other
runners plus `--compiler` (Arm GNU `arm-none-eabi-gcc`, or an ATfE `clang`,
compiled with `--target=arm-none-eabihf`), `--linker` (an Arm GNU driver, used
for every build) and `--opt O2|O3`, and expects
`PASS: 168 MVE f32/u32 tail-load cases`. For the negative control, save one
unpatched kernel outside the checkout and pass it through `--source`; the run
must report `FAIL: <kernel> tail access n=1`. The two matrix kernels left
unchanged pass this control, because Arm GNU 14.3 and ATfE 22.1 compile their
do/while bodies to `dlstp`/`letp` loops at `-O2` and `-O3`, which predicate the
loads implicitly.

## Predicated tail loads, fixed-point kernels

`mve_tail_loads_fixed.c` applies the guarded check to the 45 Q7/Q15/Q31 and
u8/u16 kernels whose final partial block was loaded with an unpredicated
`vld1q` (or offset gather) after `vctp8q`/`vctp16q`/`vctp32q`:
`arm_abs`, `arm_negate`, `arm_offset`, `arm_scale`, `arm_shift`, `arm_add`,
`arm_sub`, `arm_mult`, `arm_dot_prod`, `arm_mse` for q7, q15 and q31;
`arm_and`, `arm_or`, `arm_xor`, `arm_not` for u8 and u16; `arm_mat_add`,
`arm_mat_sub`, `arm_mat_scale` for q15 and q31; `arm_mat_trans_q7`. Block
sizes run from 1 to two full vectors (32 for 8-bit, 16 for 16-bit, 8 for
32-bit types), matrices 1–2 rows by 1 to two vectors, the transpose 1–9 rows
by 1–3 columns: 923 cases. Each case compares the guarded run with a run on
readable nonzero padding (identical output) and with a double-precision
reference (exact for add, sub, abs, negate, offset, shift and the bitwise
kernels; within 2 LSB for mult and scale, n + 2 LSB for dot products and
4 LSB for mse); output canaries detect boundary writes.

`run_mve_tail_loads.py --group fixed` expects
`PASS: 923 MVE fixed-point tail-load cases`; the negative control through
`--source` must report `FAIL: <kernel> tail access n=1`.

## Predicated tail loads, f16 kernels

`mve_tail_loads_f16.c` applies the guarded check to the fifteen f16 kernels
whose final partial block was loaded with an unpredicated `vld1q` (or
unpredicated gather) after `vctp16q`: `arm_abs_f16`, `arm_negate_f16`,
`arm_offset_f16`, `arm_scale_f16`, `arm_add_f16`, `arm_sub_f16`,
`arm_mult_f16`, `arm_dot_prod_f16`, `arm_mse_f16`, `arm_absmin_f16`,
`arm_cmplx_mult_real_f16`, `arm_q15_to_f16`, `arm_mat_add_f16`,
`arm_mat_sub_f16`, `arm_mat_scale_f16`. Block sizes 1 to 16 and matrices of
one and two rows by 1 to 16 columns, 288 cases. Inputs are exact in half
precision and small enough that every result except the mean square error is
exact; mse is checked within 2 percent.

`run_mve_tail_loads.py --group f16` builds without `DISABLEFLOAT16` and
expects `PASS: 288 MVE f16 tail-load cases`; Arm GNU 14.3.1 and ATfE 22.1.0
both compile this group. The negative control through `--source` must report
`FAIL: <kernel> tail access n=1`.

## Predicated tail loads, remaining kernels

`mve_tail_loads_remainder.c` covers the five kernels that the f32, fixed-point
and f16 tail-load groups left unchanged. `arm_cmplx_mag_f16`,
`arm_cmplx_mag_squared_f16` and `arm_float_to_f16` loaded their final partial
block with `vld2q`, which has no predicated form; they now gather the
de-interleaved elements under the tail predicate. `arm_mat_add_f32` and
`arm_mat_sub_f32` compute a block predicate in every iteration and now load
under it. Block sizes 1 to 16 for the three vector kernels, one and two rows by
1 to 16 columns for the matrices: 112 cases. `run_mve_tail_loads.py --group
remainder` builds with float16 enabled and expects
`PASS: 112 MVE remainder tail-load cases`.

The negative control through `--source` must report `FAIL: <kernel> tail
access n=1` for the two complex kernels under either compiler and for
`arm_float_to_f16` under ATfE; upstream compiles that kernel's MVE path only
under compilers other than GCC (`ARM_DSP_BUILT_WITH_GCC`). The matrix kernels
pass the negative control at `O1` to `O3` because Arm GNU 14.3 and ATfE 22.1
compile their predicated `do`/`while` bodies to tail-predicated
(`dlstp`/`letp`) loops at those levels, and fail it at `O0` under both
compilers, where the unpredicated load is emitted as written; the runner's
`O0` and `O1` levels exist for such controls.

## CFFT buffer bound (final radix-4 stage)

`mve_cfft_overread.c` checks that the MVE complex FFTs (`arm_cfft_f32`,
`arm_cfft_q31`, `arm_cfft_q15`, `arm_cfft_f16`; lengths 16 to 4096, forward
and inverse) read nothing past the end of the in-place buffer: each transform
runs on a buffer that ends at an MPU-inaccessible guard, and its output is
compared with a double-precision radix-2 FFT of the same input, 72 cases.
Before the guarded runs the test measures how far each transform reads above
the buffer end (`OVERREAD` lines: the buffer is placed k words below the guard
for k = 0..64 until no fault occurs). The guard spans that 256-byte probe
range plus one 16-byte vector access, rounded to the 32-byte MPU granule (288
bytes), so a read anywhere in it faults however sparse. f32 and f16 outputs
whose exponent bits are all ones (infinity or NaN) fail before the error is
computed; the bit test holds under `-ffast-math`. `run_mve_cfft_overread.py`
builds with float16 enabled and expects `PASS: 72 MVE CFFT last-stage cases`.

`--control` builds one of the test's own negative controls, and the run then
succeeds only if the control fails as stated: `sparse-read-32` and
`sparse-read-256` add one volatile 32-bit read 32 or 256 bytes past the f32
buffer after the transform (`FAIL: CFFT f32 forward length 16 touched the
guard`, with `OVERREAD` 36 bytes, or beyond the probe range, for f32);
`nan-f32` and `nan-f16` write a quiet NaN into the first output (`FAIL: CFFT
<type> forward length 16 output 0 is not finite`).

The negative control passes upstream copies of one or more `arm_cfft_<type>.c`
through `--source`; each must report `FAIL: CFFT <type> forward length 16
touched the guard` after `OVERREAD` lines of 56 bytes (f32, Q31) or 60 bytes
(Q15, f16) at every length. Under Arm GNU 15.2.1 a copy that uses the
writeback gather fails the numerical check through that compiler's defect
(#10): passed alone through `--source`, each of the four reports
`FAIL: CFFT <type> forward length 16` (differs from the reference, or for
f16 an output that is not finite), and the over-read probe still reports
0 bytes.

## f16 companion

`mve_matvec_tail_f16.c` applies the same MPU-guarded check to the f16 kernel: 1–7 rows and 1–17 columns, 119 cases, covering the 4/2/1-row paths and every tail length of an eight-lane vector. Each case runs the kernel on a matrix followed by readable padding that holds f16 +Inf, then on the same matrix ending at the guard; both outputs must equal the double-precision reference bit for bit (the inputs are multiples of 1/8 and 1/4, so every partial sum is exact in f16). A read of the padding multiplies Inf by a zeroed vector lane and gives NaN, so the padded run detects an over-read on a target without an MPU as well.

`run_mve_matvec_tail_f16.py` takes the same dependency options as the f32 runner, plus `--compiler` (Arm GNU, or ATfE clang, which compiles with `--target=arm-none-eabihf` and links with Arm GNU) and `--opt O0|O1|O2|O3`; it expects `PASS: 119 MVE f16 matrix-tail cases`. The negative control passes the unpatched `arm_mat_vec_mult_f16.c` through `--matrix-source` and must report `FAIL: f16 matrix tail access rows=1 cols=1`.

## f32 FIR decimator state

`mve_fir_decimate_f32_state.c` runs `arm_fir_decimate_f32` with its state buffer, of the documented length `numTaps + blockSize − 1`, ending at an MPU-inaccessible region: 1–20 taps, decimation factors 1–5, and 1–9 outputs per call (covering the four-output loop and the single-output loop), two consecutive calls per case, 900 cases. Each case also runs on a state buffer followed by readable +Inf padding; both outputs must equal the double-precision reference bit for bit (inputs and coefficients are chosen so every partial sum is exact in f32), with output canaries. The test covers both over-reads the kernel had: the state loads of the partial final tap block, and the load of the final state copy.

`run_mve_fir_decimate_f32_state.py` takes the options of the f16 matrix-vector runner and expects `PASS: 900 MVE f32 decimator state cases`. The negative control passes the unpatched `arm_fir_decimate_f32.c` through `--decimate-source` and must report `FAIL: decimator state access taps=1 M=1 outputs=1` (the tap remainder); the same source with only the state-copy load unpredicated reports `taps=2 M=1 outputs=1`.

## Python wrapper commit hash

`test_pythonwrapper_commit_hash.py` checks the commit that the Python wrapper
reports as `cmsisdsp.commit_hash`, from fresh clones of one commit of this
repository (`--commit`, default `HEAD`): a clean checkout reports the commit, a
modified tracked file adds `-dirty`, untracked and ignored files do not, a
tree without `.git` and without `cmsisdsp/_build_info.py` writes no file, and
the checkout's sdist, unpacked inside an unrelated Git repository, keeps the
commit it carries through `setup.py --name`. With `--wheel` it also builds a
wheel from that nested sdist (which compiles the wrapper), checks the commit
in the wheel, installs it into a directory on `PYTHONPATH`, and checks
`cmsisdsp.commit_hash`, an `arm_add_f32` call, and the fallback literal once
the installed `_build_info.py` is removed. The interpreter needs numpy,
setuptools and `build`; it expects `PASS: Python wrapper commit-hash cases`.
At a commit whose `setup.py` asks Git from the unpacked sdist, the nested case
reports the parent repository's commit and fails.

## Q15 and Q31 FIR decimator state and input

`mve_fir_decimate_fixed_state.c` applies the decimator check to `arm_fir_decimate_q15` and `arm_fir_decimate_q31`: 1–20 taps, decimation factors 1–5 and 1–9 outputs per call, two consecutive calls per case, 900 cases per datatype. Each case runs three times: with every buffer in readable memory followed by nonzero padding, with the state buffer (`numTaps + blockSize − 1` samples) ending at an MPU-inaccessible region, and with the input block ending there. The three outputs must be identical and within one LSB of a 64-bit reference. It covers the over-reads both kernels had in the partial final tap block of the four-output loop and in the final state copy, and the Q15 kernel's over-read of the input when `4·M` is not a multiple of eight.

`run_mve_fir_decimate_fixed_state.py` takes the options of the f32 decimator runner plus `--datatype q15|q31|all`, and expects `PASS: 900 MVE fixed-point decimator state cases` per datatype. The negative control passes the unpatched `arm_fir_decimate_<type>.c` through `--decimate-source` with `--datatype`; both report `FAIL: Q<n> decimator state access taps=1 M=1 outputs=4` (tap block). The patched sources with only the state-copy load unpredicated report `taps=2 M=1 outputs=1`, and the Q15 source with only the input-copy load unpredicated reports `FAIL: Q15 decimator input access taps=1 M=1 outputs=4`.

## Guard width, nonfinite outputs and negative controls (guarded regressions)

`regression_checks.h` is shared by the guarded regressions above:
`mve_matvec_tail.c`, `mve_matvec_tail_fixed.c`, `mve_rfft_table_guards.c`,
`mve_fir_f32_state_bound.c`, `mve_cfft_q31_guard.c` and the four
`mve_tail_loads_*.c` tests. Each MPU guard covers the extent the test guards
plus one 16-byte vector access, rounded up to the 32-byte MPU granule
(`REGRESSION_GUARD_BYTES`), so a read anywhere within that distance of a
buffer faults however sparse; a 32-byte guard let a read 32 or more bytes
away reach mapped memory. The extents: the largest matrix for the two
matrix-vector tests (7 x 9 f32, 7 x 17 Q31), the largest coefficient table
for the RFFT table test (8194 Q31 elements), the largest probed state or
input for the FIR state test, one full buffer below the buffer for the Q31
CFFT test, and the 512-byte source block for the tail-load tests.
`mve_matvec_tail.c` and `mve_fir_f32_state_bound.c` now reject f32 outputs
with an all-ones exponent (infinity or NaN) before the tolerance test, by a
bit test that holds under `-ffast-math`; the f32 and f16 tail-load tests
already did.

Each runner takes `--control`, which builds a negative control; the run then
succeeds only if the test reports a failure: `sparse-read-32` reads 32 bits
32 bytes past the end of the first guarded buffer (below its start for the
Q31 CFFT test) after the kernel call, `sparse-read-far` the same at the far
end of the guard, and `nan` (the float tests) writes a quiet NaN into the
first checked output. With 32-byte guards, `sparse-read-32` passes every
one of these tests, and `nan` passes the matrix-vector and FIR state tests.

## Min/max value and index

`mve_min_max_index.c` runs the MVE `arm_min`, `arm_max`, `arm_absmin` and
`arm_absmax` kernels for f32, Q31, Q15, Q7 and f16 (20 kernels) with a unique
extreme at every position of every length from 1 to 48 (three full Q7
vectors, six of Q15 and f16, twelve of f32 and Q31) and of 63–65, 127–129,
254–257, 300 and 510–513 (the Q7 kernels split blocks longer than 255
elements): 5120 cases per kernel, 102400 in all. The other elements lie in
[10, 106], and for `absmin` and `absmax` the extreme alternates in sign. The
returned value and index must equal the extreme's, compared by their bits.
The source ends at an MPU-inaccessible guard, so a read past it faults, and
sixteen sentinels that would win over the extreme sit directly before the
source, so a kernel whose result uses anything before the data fails too.
`arm_min_f16`, `arm_absmax_f16` and `arm_absmin_q7/q15/q31` still load a whole
vector in their tail (#32 predicates them), so for them a read past the source
lands in one vector of sentinels before the guard (`SLACK_*`) and fails only if
it changes the result. Whichever of #32 and #52 merges second sets those five
`SLACK_*` values to 0 and removes this sentence. A failing kernel is reported and the run continues
with the next one; a guard access ends the run.

`run_mve_min_max_index.py` takes the options of the CFFT buffer-bound runner
(`--compiler`, `--linker`, `--opt`, `--source`, `--control` with
`sparse-read-32`, `sparse-read-far` and `nan`), builds with float16 enabled
and expects `PASS: 102400 MVE min/max index cases`. The negative control
passes the unmodified `arm_min_f32.c` through `--source`; its tail scanned the
first `blockSize % 4` elements again instead of the last ones, and the run
must report `FAIL: arm_min_f32 length 5 extreme at 4: index 0, value wrong`
followed by `FAIL: 1 of 20 kernels`.

## Min/max ties and saturation

`mve_min_max_ties.c` runs the MVE `arm_min`, `arm_max`, `arm_absmin` and
`arm_absmax` kernels for Q7, Q15 and Q31 (12 kernels) on blocks with repeated
extremes. They must return the value and the index of its first occurrence, as
the scalar paths do, and `arm_absmin`/`arm_absmax` take the magnitude of
`INT_MIN` as `INT_MAX`, as the scalar `__QSUB` does. Lengths are 1–40, 63–65, 127–129 and
255–257, and for Q7, whose kernels split longer blocks, also 511–513 and
767–769. Each length has three blocks of one repeated value (the type's minimum,
0, maximum), three drawn from {min, min + 1, −1, 0, 1, max − 1, max} and one of
only the minimum and the maximum: 4284 cases in all. `run_mve_min_max_ties.py`
generates the blocks (fixed seed) and their expected results into
`min_max_ties_cases.h` in the build directory, takes the dependency options and
`--compiler`, `--linker`, `--opt` of the min/max index runner, and expects
`PASS: 4284 MVE min/max tie cases`. A failing kernel is reported at its first
failing case and the run continues with the next one.

The negative control passes the unmodified kernels through `--source` (one or
more of the twelve). The runner then requires a `FAIL:` line. With all twelve,
every kernel fails: the min and max kernels updated each lane on equality
(`vcmpleq`, `vcmpgeq`) and so kept each lane's last occurrence, the absmin
kernels did the same and took the absolute value with `vabsq`, which leaves
`INT_MIN` negative, and the max and absmax kernels with a per-lane index array
read it uninitialised for a lane that never stored an index (the test fills
the stack with a nonzero pattern before each call, so that read returns an
index past the block). It must report `FAIL: 12 of 12 kernels`.

## GCC 15.0–15.2 `__QSUB`/`__QADD` workaround canary

`gcc15_qsub_ifcvt_canary.c` is the reproducer of GCC PR rtl-optimization/122170: the ACLE `__qsub` builtin under a condition, compiled without the workaround in `Include/arm_math_types.h`. Arm GNU 15.2.1 stops on it with an internal compiler error in RTL pass `ce1` at `-O1` and above on any core with the DSP extension; Arm GNU 14.3.1, 15.3.1 and ATfE 22.1.0 compile it. `run_gcc15_qsub_ifcvt_canary.py --compiler <gcc or clang> --cmsis-core <CMSIS-Core directory> [--cpu cortex-m4]` finds whether the compiler is in the workaround's range from the marker `ARM_MATH_GCC15_QSUB_WORKAROUND` in the `-dM -E` output of `arm_math_types.h`, which the block defines for that range with CMSIS-Core 6 and 5.x alike. It compiles the canary at `-O1`, `-O2`, `-O3` and `-Os`, and requires the crash at every level exactly when the marker is defined. It then compiles the six Q31 sources that crashed (`arm_abs_q31.c`, `arm_atan2_q31.c`, `arm_absmax_q31.c`, `arm_absmin_q31.c`, `arm_absmax_no_idx_q31.c`, `arm_absmin_no_idx_q31.c`) and the three `FASTBUILD` aggregates that include them at the same levels with `-DARM_MATH_LOOPUNROLL`, with soft float and with hard float; on a core with MVE, hard float builds the Helium kernels, and a third configuration adds `ARM_MATH_AUTOVECTORIZE`. It expects `PASS: canary agrees with the workaround gate at 4 levels; 72 source compilations succeed` for Cortex-M4 and `108` for Cortex-M55. A compiler inside the gate that compiles the canary reports `narrow the gate`; one outside it that crashes reports `widen the gate`. Workflow `gcc15-qsub-ifcvt.yml` runs it for Cortex-M4 and Cortex-M55 under Arm GNU 14.3.1, 15.2.1, 15.3.1 and ATfE 22.1.0 on every pull request that changes `Include/` or `Source/`, against CMSIS_6 from its default branch.

## `arm_mult_q31` bit-exact host regression

`mult_q31_exact.c` checks the scalar `arm_mult_q31` bit for bit against VQDMULH, `sat((2 * a * b) >> 32)`, which
`run_mult_q31_exact.py` computes in Python integers. The 255 cases are the products of the extremes, ±1, ±3 and 0
with each other, then random values; odd positive and odd negative results and the `INT_MIN * INT_MIN` saturation
are among the first four. Sizes 0–9 and 255 cover the 4-way unrolled body and every remainder, and a canary after
the last element catches a write past it. The runner compiles the kernel on the host with and without
`ARM_MATH_LOOPUNROLL` and expects `PASS: 11 arm_mult_q31 sizes bit-exact` for each. Arm's `BasicTestsQ31` allows
4 LSB, so it cannot tell the scalar path that cleared the LSB from this one. The negative control passes that
earlier source through `--mult-source`; it must report
`FAIL: n=1 i=0 a=-2147483648 b=-2147483648 got 2147483646 expected 2147483647`. Workflow `mult-q31-exact.yml` runs
it on pull requests that change the kernel or the headers it uses.

## MVE Q31 matrix-product regression

`mve_mat_q31_products.c` checks the Helium `arm_mat_mult_q31`, `arm_mat_mult_opt_q31` and
`arm_mat_cmplx_mult_q31` bit for bit against their scalar paths: the exact sum of products, wrapped to 64 bits
and shifted right by 31, then truncated to 32 bits for the real products and saturated to 1.31 for the complex
one. `run_mve_mat_q31_products.py` computes the expected results in Python integers for every shape with rows,
inner dimension and columns 1–5 (real) or 1–4 (complex), which covers the 2x2, 3x3 and 4x4 special cases, and
for larger shapes up to 16x17x9 that take the generic loops. Each shape runs with values in −3..3, with
extremes (`INT_MIN`, `INT_MAX`, ±1, ±2^30, 0; sums that wrap and complex results that saturate) and with random
values, and each output is followed by a canary. It takes the options of the min/max runner (`--compiler`,
`--linker`, `--opt`, `--source`) and expects `PASS: 981 MVE Q31 matrix-product cases`. The negative control
passes the earlier kernels through `--source`; the real products accumulated with `vrmlaldavhq`, which rounds
the sum at bit 8, and the complex 2x2, 3x3 and 4x4 cases wrapped instead of saturating, so the run must report
`FAIL: arm_mat_mult_q31 1x1x4 small: element 0 got 0 expected -1`, the same line for `arm_mat_mult_opt_q31`,
and `FAIL: arm_mat_cmplx_mult_q31 2x2x2 edges: element 4 got 1073741825 expected -2147483648`.
## MVE Q31 mean-square-error regression

`mve_mse_q31_exact.c` checks the Helium `arm_mse_q31` bit for bit against the scalar path: per element
d = `__QSUB(a >> 1, b >> 1)`, the sum of (d·d) >> 14 in 64 bits, and the result `(q31_t)((sum / n) >> 15)`.
`run_mve_mse_q31_exact.py` computes the expected values from that formula in Python integers, the final cast
wrapping to 32 bits as it does for large differences. Its 51 cases are random inputs at n = 1–9, 16, 17 and 255;
extremes (`INT32_MIN` against `INT32_MAX` both ways, alternating signs, `INT32_MIN` against itself and against
zero, an edge-value set); small random values; and, at the same lengths as the random cases, boundary cases whose
differences all satisfy d·d ≡ −7 (mod 2^29), so each truncated square drops just under 2^14 and the scalar mean
lands one below a multiple of 2^15. It takes the options of the min/max runner (`--compiler`, `--linker`, `--opt`,
`--source`) and expects `PASS: 51 arm_mse_q31 cases bit-exact`. The negative control passes the earlier kernel
through `--source`; it accumulated with `vrmlaldavhaq`, which rounds the running sum at bit 8, and must report
`FAIL: 12 of 51 arm_mse_q31 cases`, the first being `FAIL: boundary_n1 n=1 got 83192243 expected 83192242`.
## MVE Q31 complex-magnitude regression

`mve_cmplx_mag_q31_exact.c` checks the Helium `arm_cmplx_mag_q31` bit for bit against the scalar path: per element
s = ((re·re) >> 33) + ((im·im) >> 33) and the result `arm_sqrt_q31(s)`. `run_mve_cmplx_mag_q31_exact.py` computes
the expected values from that formula in Python integers, `arm_sqrt_q31` step by step (normalisation, start value
from `sqrt_initial_lut_q31`, three Newton-Raphson steps, each product wrapped to 32 bits as the C casts wrap). Its 32
cases are: 1745 elements whose s is every value 0–1023, every power of two up to 2^30 and the values either side
of it, and each start-value table boundary at every normalisation shift, with (re, im) solved for that s; random
full-range and small inputs at n = 0–9, 16, 17 and 255; 64 elements whose (re·re) >> 32 and (im·im) >> 32 are both
odd; all pairs of 17 edge values; and blocks of `INT32_MIN`, `INT32_MAX` and zero. The image then checks
`--random-blocks` (default 16384) blocks of 255 pseudo-random elements, each component shifted right by a random
amount so that s covers every exponent, against the same formula with the library's `arm_sqrt_q31`. Every output
block is followed by a canary. It takes the options of the min/max runner (`--compiler`, `--linker`, `--opt`,
`--source`) and expects `PASS: 32 arm_cmplx_mag_q31 cases and 4177920 random elements bit-exact`. The negative
control passes the earlier kernel through `--source`; it added the high halves before halving them and took the
table-based `FAST_VSQRT_Q31`, and must report `FAIL: 21 of 32 arm_cmplx_mag_q31 cases (738 elements), 758747 of
4177920 random elements`, the first being `FAIL: sqrt_targets n=1745 i=50 re=185364 im=628600 got 327679 expected
327680`.
## Q15 matrix scale and complex-multiply regression

`mat_q15_scale_cmplx_exact.c` checks `arm_mat_scale_q15` and `arm_mat_cmplx_mult_q15` bit for bit against their
scalar definitions. `run_mat_q15_scale_cmplx_exact.py` computes the expected outputs in Python integers:
sat16((x·scale) >> (15 − shift)) for the scale, with every shift in [−16, 15] the scalar shift defines (−16, −3,
−1, 0, 1, 2, 7, 15), eight scales including −32768, −1, 0 and 32767, and shapes 1×1 to 1×17, 8×9 and 16×17;
sat16(Σ >> 15) of the exact real and imaginary sums for the complex multiply, over eleven shapes, three of them
with every input −32768. It builds and runs two images, one with Helium (`-mcpu=cortex-m55`) and one on the
DSP-extension path (`-mcpu=cortex-m55+nomve`); each must report `PASS: 1227 Q15 matrix scale and complex-multiply
cases (helium)` or `(dsp)`. It takes the options of the min/max runner (`--compiler`, `--linker`, `--opt`,
`--source`). The negative controls pass the earlier kernels through `--source`: the earlier Helium scale, which
took the high half of the product before shifting, must report `FAIL: arm_mat_scale_q15 1x2 scale=-32768 shift=0
i=1 x=-32767 got 32766 expected 32767` in the Helium image, and the earlier complex multiply, whose 32-bit
`__SMUADX` wraps when all four operands are −32768, must report `FAIL: arm_mat_cmplx_mult_q15 1x1x1 (all_min) i=1
got -32768 expected 32767` in the DSP image.
## libm usage requirement

`test_cmake_libm.py --cmsis-core <CMSIS/Core>` configures `cmake_libm/`, a bare-metal Arm GNU consumer that adds
the repository with `add_subdirectory`, calls `arm_std_f64` and links `CMSISDSP` alone, for Cortex-M55 and
Cortex-M4 with `FASTBUILD`. It expects `PASS: <cpu> consumer links CMSISDSP alone` for each. Run from a checkout
before `CMSISDSP` exported `m`, the link fails with undefined references to `log` and `logf`.
## MVE Q31 product-truncation regression

`mve_q31_product_truncation.c` checks the Helium `arm_dot_prod_q31` and `arm_power_q31` bit for bit against
their documentation: each 2.62 product is truncated to 2.48 by discarding its low 14 bits, and the 2.48 values
are added without saturation into a 16.48 result. `run_mve_q31_product_truncation.py` computes the expected sums
in Python integers, wrapped to 64 bits, over every prefix length 0–20, 31–33, 255, 256, 1023 and 1024 of one
input set: the extremes, ±1, values around 2^14 and random values, with four equal squares of 100000 as the
first vector. It takes the options of the min/max runner (`--compiler`, `--linker`, `--opt`, `--source`) and
expects `PASS: 56 MVE Q31 product-truncation cases`. The negative control passes the earlier kernels through
`--source`; they accumulated with `vrmlaldavhaq`, which rounds the running sum at bit 8, and must report
`FAIL: arm_dot_prod_q31 n=2 got 0 expected -1` and `FAIL: arm_power_q31 n=2 got 1220703 expected 1220702`.
## MVE Q31 filter exactness regression

`mve_q31_filter_exact.c` checks the Helium `arm_fir_q31`, `arm_fir_decimate_q31`, `arm_fir_interpolate_q31` and
`arm_biquad_cascade_df1_q31` bit for bit against their scalar paths: each 2.62 product is added exactly into a
64-bit accumulator that wraps, the sum is shifted right by 31 (by 31 − `postShift` for the biquad) and the
`(q31_t)` cast keeps its low 32 bits. `run_mve_q31_filter_exact.py` computes the expected outputs in Python
integers for two input pools, full-range random values with the extremes, and values such as 1, −1 and
0x7FFFFF80 whose sums sit next to a carry into bit 31, where rounding the running sum at bit 8 shows. The 1846
cases cover every specialised FIR path (1–40 taps, block sizes 1–8 and 31–35), decimation factors 1–5,
interpolation factors 1–7 with phase lengths 1–9, and 1–3 biquad stages with `postShift` 0, 1 and 3 at block
sizes 1–9, 17 and 33; each makes two calls on one instance, so the carried state is checked, and guard words
around the output must stay untouched. It builds and runs two images, Helium (`-mcpu=cortex-m55`) and scalar
(`-mcpu=cortex-m55+nomve`), which must report `PASS: 1846 Q31 filter exactness cases (helium)` and `(scalar)`.
It takes the options of the min/max runner (`--compiler`, `--linker`, `--opt`, `--source`). The negative control
passes the earlier kernels through `--source` and builds only the Helium image; they accumulated with
`vrmlaldavh`, which keeps the top 56 bits of the sum rounded at bit 8. The runner accepts the control only when
every replaced kernel reports its own `FAIL: <kernel> <n> of <m> cases` line and nothing reports `PASS:`; the first
failure printed is `FAIL: arm_fir_q31 a=1 b=0 n=34 output 6 got 1 expected 0`. A control that replaces
`arm_biquad_cascade_df1_q31.c` runs 1828 cases: it leaves out the 18 biquad cases at blockSize 1, because the
upstream Helium biquad computes its loop count as `(blockSize - 2) >> 2`, which wraps to about 2^30 there, so the
image never finishes and the run would only time out. The upstream biquad is still detected by its blockSize ≥ 2
cases, and `test_run_mve_q31_filter_exact.py` pins which cases the control keeps.
## ComplexMath bit-exact regression (complex-by-real multiply, squared and fast magnitude)

`cmplx_mag_mult_real_exact.c` checks `arm_cmplx_mult_real_q31`, `arm_cmplx_mag_squared_q15`,
`arm_cmplx_mag_squared_q31` and `arm_cmplx_mag_fast_q15` bit for bit against their plain C results.
`run_cmplx_mag_mult_real_exact.py` computes the expected outputs in Python integers: sat32((c·r) >> 31),
(re² + im²) >> 17, (re² >> 33) + (im² >> 33), and `arm_sqrt_q15` of the Q15 squared magnitude, emulated with the
16-bit truncation of each of its assignments. Five input sets (edges, every input at its minimum, alternating full
scale, random values with an edge every fourth element, small random values) run at lengths 0–17, 31–33 and
255–257, so every Helium block and scalar tail is reached; the edge set starts with (−32768, −32768) and with 1 and
`INT32_MIN` times −1. Two sweeps run every Q15 real part through the Q15 kernels with the imaginary part equal to
it and zero; 2·re² reaches every square-root input from 0 to 16384. A canary after each output catches a write
past it. The runner builds four images and runs them on the Corstone-300 model: Helium (`-mcpu=cortex-m55`), the
DSP-extension path with and without `ARM_MATH_LOOPUNROLL` (`-mcpu=cortex-m55+nomve`), and the kernels compiled
for Cortex-M4 (`-mcpu=cortex-m4 -mfpu=fpv4-sp-d16`, `ARM_MATH_LOOPUNROLL`) and linked with the `+nomve` start-up.
Each must report `PASS: 484 ComplexMath exact cases (<image>)`. It takes the options of the min/max runner
(`--compiler`, `--linker`, `--opt`, `--source`). The negative control passes the four earlier kernels through
`--source` and succeeds only when every image reports `FAIL:` and none prints a `PASS:` line. With the upstream
kernels each image reports `FAIL: arm_cmplx_mult_real_q31 edges n=1 i=0 got -2 expected -1` (the DSP path, and
the Helium tail, cleared the product's LSB), `FAIL: arm_cmplx_mag_squared_q15 edges n=1 i=0 got -16384 expected
16384` and `FAIL: arm_cmplx_mag_fast_q15 edges n=1 i=0 got 0 expected 23172` (`__SMUAD` wrapped 2·(−32768)² to
`INT32_MIN`); the Helium image also reports `FAIL: arm_cmplx_mag_squared_q31 all_min n=4 i=0 got 1073741823
expected 1073741824` (`vmulhq`, a saturating add and a final shift instead of truncating each square).

## Scalar f32 complex-magnitude regression

`cmplx_mag_f32_exact.c` checks the scalar `arm_cmplx_mag_f32` bit for bit against `cmplx_mag_f32_reference.c`, Arm's
one-sample loop (`arm_sqrt_f32` of `re * re + im * im`), compiled with the kernel's flags so that a fused multiply-add
or `-ffast-math` applies to both alike. The unrolled path takes four square roots without `arm_sqrt_f32`'s test and
sets NaN outputs to 0 afterwards (not under `-ffinite-math-only`, where the compiler may drop Arm's test as well), so
the inputs aim at that: every pair of 20 special values (signed zeros,
subnormals, sums that overflow or underflow, infinities, quiet and signalling NaNs), random bit patterns, random
values at three scales, a NaN at each position of lengths 1–9, every length 0–17, and in-place calls; a canary after
the output catches a write past it. `run_cmplx_mag_f32_exact.py` builds five images and runs them on the Corstone-300
model: the kernel compiled for Cortex-M4 (`-mcpu=cortex-m4 -mfpu=fpv4-sp-d16`, `ARM_MATH_LOOPUNROLL`) and for
`-mcpu=cortex-m55+nomve`, each with `-ffast-math` and with `-fno-fast-math -ffp-contract=off`, and the `+nomve` path
without `ARM_MATH_LOOPUNROLL`. Under `-ffinite-math-only` the result for a NaN or infinite input is not defined (the
compiler may drop Arm's test too), so the `-ffast-math` images leave those inputs out and must report
`PASS: 40 arm_cmplx_mag_f32 runs bit-identical to the reference (<image>)`; the others report 85. It takes
`--compiler`, `--linker` and `--opt`. Arm's own file passes by design, so the negative controls edit a copy of the
checkout file: `--control no-nan-fixup` removes the NaN fix-up (`FAIL: specials n=400 i=17 re=00000000
im=7fc00000 got 7fc00000 expected 00000000`) and `--control fused` forms the first sum of each block with `fmaf`
(`FAIL: bits n=1027 i=152 ... got 283de860 expected 283de861`). Each control must make both
`-fno-fast-math` images report `FAIL:` and no `PASS:` line; the option may be repeated.

## MVE complex Q15/Q31 multiply and Q31 dot-product regression

`mve_cmplx_q31_q15_exact.c` checks the Helium `arm_cmplx_mult_cmplx_q15`, `arm_cmplx_mult_cmplx_q31` and
`arm_cmplx_dot_prod_q31` bit for bit against their scalar paths. `run_mve_cmplx_q31_q15_exact.py` computes the
expected values in Python integers: `((a·c) >> 17) − ((b·d) >> 17)` and `((a·d) >> 17) + ((b·c) >> 17)` for Q15
(3.13), the same with 33 for Q31 (3.29), and the 64-bit sums of `(x·y) >> 14` (16.48) for the dot product. Each
kernel gets 58 cases: full-range random, an edge-value set (the extremes, ±1, ±2, values around 2^13 and 2^14) and small
random values at n = 0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 33 and 255, plus inputs whose real or imaginary part is
±0.5 at n = 1, 3, 4, 5. The multiplications must also leave the 16 outputs after the last one untouched. It takes
the options of the min/max runner (`--compiler`, `--linker`, `--opt`, `--source`) and expects
`PASS: 174 complex q15/q31 cases bit-exact`. The negative control passes the earlier kernels through `--source`;
their `vqdmlsdh`/`vqdmladhx` saturate the doubled sum before the shift by 2, and their `vrmlsldavh`/`vrmlaldavhx`
round the dot-product sum at bit 8. It must report `FAIL: 144 of 174 complex q15/q31 cases`, including
`FAIL: arm_cmplx_mult_cmplx_q31 extreme_re_pos_n1 n=1 element 0 got 536870911 expected 1073741824`.

## FastMath vlog, vexp and atan2 regression

`mve_fast_math_exact.c` checks `arm_vlog_q15`, `arm_vlog_q31`, `arm_vlog_f32`, `arm_vexp_f32` and `arm_atan2_f32`.
`run_mve_fast_math_exact.py` builds it twice, for Helium (`-mcpu=cortex-m55`) and for the DSP-extension path
(`-mcpu=cortex-m55+nomve`), with the library's `-ffast-math`; each image must report `PASS: 108 fast math cases`.

- `vlog_q15` and `vlog_q31` compare bit for bit with the scalar path. The runner computes the expected values of
  58 cases with a Python port of `arm_scalar_log_q15`/`q31` (edges, the extremes, every 2^k and 2^k ± 1, random
  full-range and exponent-spread inputs at n = 0–9, 15, 16, 17, 35 and 255; for q31 also 14 inputs whose squaring
  lands exactly on the `>=` threshold; the edge list is padded to whole vectors so each edge takes the Helium path).
  The image then checks every q15 input, in blocks of multiples of 8 so each takes the Helium path, and
  `--random-blocks` (default 4096) blocks of up to 255 random q31 inputs over every exponent against the scalar
  path of the same source, compiled a second time with `ARM_MATH_AUTOVECTORIZE`.
- `vlog_f32` and `vexp_f32` compare with the target's `logf`/`expf`: an infinite reference needs the same infinity,
  a NaN reference a NaN, and a finite one a finite result within the hct FastMath tolerance (1e-5 + 1.3e-6·|ref|).
  The inputs are the edges (±0, every subnormal power of two and other subnormals, negatives, ±inf, NaN, the
  overflow threshold 0x42B17216/0x42B17217, the underflow range), random bit patterns, uniform values in
  [-110, 110), subnormal-only blocks of either sign, and every float in [88, 89] for `vexp_f32`, in blocks of
  multiples of 4 (the last padded, the padding not compared) so each takes the Helium path. The edge lists are
  padded to whole vectors in the same way.
- `atan2_f32`: (±0, x < 0) gives ±pi exactly, (±0, ±0) returns `ARM_MATH_NANINF` and leaves the output untouched,
  and (±1.25, ±0) gives ±pi/2.

Every output block is followed by a canary. It takes the options of the min/max runner (`--compiler`, `--linker`,
`--opt`, `--source`) and `--vec-math-header`, an `arm_vec_math.h` put ahead of `Include/` (the Helium float log
and exp are inline functions of that header). The negative control passes the upstream kernels through `--source`
and the upstream header through `--vec-math-header`; with Arm GNU both images must report `FAIL:`. With LLVM the
Helium image must report `FAIL:` and the `+nomve` image must pass as usual, since clang keeps the `signbit(y)` test
that GCC drops under `-fno-signed-zeros`.

## Float16 FastMath vlog, vexp and tanh regression

`mve_fast_math_f16_exact.c` checks `arm_vlog_f16`, `arm_vexp_f16`, the Helium `vlogq_f16`, `vexpq_f16` and
`vtanhq_f16` of `Include/arm_vec_math_f16.h` (`arm_vexp_f16` is `vexpq_f16`; `vlogq_f16`, which `arm_vlog_f16`
does not use, and `vtanhq_f16` are called through a wrapper built with the library's flags) and the tanh of
`arm_svm_sigmoid_predict_f16`, the one kernel that calls `vtanhq_f16`. `run_mve_fast_math_f16_exact.py` builds it
twice, for Helium (`-mcpu=cortex-m55`) and for the plain C paths (`-mcpu=cortex-m55+nomve`), with the library's
`-ffast-math`; the images must report `PASS: 32 float16 fast math cases, 5 sweeps of 65536 inputs (helium)` and
`PASS: 32 float16 fast math cases, 3 sweeps of 65536 inputs (scalar)`. It is a runner of its own rather than a
part of `run_mve_fast_math_exact.py`: the scalar image builds its float16 kernels with other flags, the header
replaced by the control is another one, and its sweeps are exhaustive.

Every float16 bit pattern goes through each function, in blocks of 8, 16, 24 and 248 so that in the Helium image
each one takes the Helium loop and none is checked only on a scalar tail. The 32 cases are each kernel's edges (±0,
subnormals, negatives, ±inf, NaN, normals either side of 1; for the exponential the overflow threshold
0x498B/0x498C = 11.0859375/11.09375 and the underflow range), padded to whole vectors, and blocks of n = 0–9, 15,
16, 17, 23 and 255 drawn from the edges and from every bit pattern; each case runs a second time in place. Every
output block is followed by a canary.

The reference is the target's `logf`/`expf` of the input, rounded to float16 as the plain C paths round it:

- an infinite reference needs the same infinity, a NaN reference a NaN, a finite reference a finite result;
- a finite result must also be within the bound of Arm's `FastMathF16` suite (1e-3 + 1e-3·|ref|) where the
  arithmetic meets it: `arm_vlog_f16` on every Helium lane and, on a scalar lane, for every input that is not a
  positive normal (those take `logf`); `arm_vexp_f16` on every scalar lane (`expf`) and, on a Helium lane, for
  every input up to zero;
- the other finite results are counted over the sweeps when they are outside the bound, and the count may not
  exceed the one of the arithmetic as it is, which the special-input fix leaves bit for bit: 1589 for the Helium
  `arm_vexp_f16` (positive inputs: `vexpq_f16` reduces with a float16 ln 2, up to 3.8 times the bound at 10.4),
  14 359 for `vlogq_f16` (14 228 positive normals and 131 subnormals: its float16 polynomial is up to 36 times
  the bound away near 1) and 11 for the plain C `arm_vlog_f16` (positive normals: `-ffast-math` reassociates the
  table arithmetic, 10 % over the bound at most). The counts are the same with Arm GNU 14.3.1 and ATfE 20.1.0 at
  `-O2` and `-O3`, and are printed on `INFO:` lines;
- `vlogq_f16` of each subnormal x must agree with `vlogq_f16(1024·x) − 10·ln 2` within the bound: the two share
  the mantissa's polynomial, so this holds only if the subnormal is normalised.

`vtanhq_f16` takes every bit pattern in the same whole vectors, against the target's `tanhf` rounded to float16:

- a NaN gives a NaN, every other input a finite result with the sign of the reference, a zero result too (−0
  gives −0);
- where the reference is ±1, from |x| = 4.5078125 (0x4482) to ±inf, the result is ±1;
- below that it is within 1e-3 + 4e-2·|ref|: the absolute term of `FastMathF16`, and a relative term for the
  float16 arithmetic as it is, which the range fix leaves bit for bit. `vtanhq_f16` is
  (e^2x − 1)·`vrecip_f16`(e^2x + 1) in float16 and is up to 3.9 % from tanh; the farthest result is printed,
  `INFO: vtanhq_f16 sweep: farthest from tanhf by 38574 millionths, at 0x43D0` (3.90625) with Arm GNU 14.3.1 and
  38086 with ATfE 20.1.0, at `-O2` and `-O3`: under `-ffast-math` ATfE contracts other products and sums, and
  1053 of its results from 3.81 up are one float16 step from Arm GNU's.

`arm_svm_sigmoid_predict_f16` returns only a class, `classes[sum > 0]`, so its tanh is read through the
intercept. One support vector holds the input, for the sample {1} with gamma 1 and coef0 0, and the other support
vectors and their coefficients are zero: with the coefficient 1 and the intercept −hi the second class means
tanh > hi, with the coefficient −1 and the intercept lo it means tanh < lo (a float16 sum keeps the sign of a
difference). lo and hi are the float16 ends of the tolerance above, so neither may happen. Every input but the
2046 NaN takes both calls with 4, 2 and 1 support vectors, which are the three `vtanhq_f16` calls of the Helium
kernel (four rows, two rows and one row, under predicates of 4, 2 and 1 lanes), in each row in turn. The plain C
path takes `tanhf` and passes the same sweep in the scalar image. A NaN is left out because the class of a NaN
sum is the compiler's choice under `-ffast-math` on either path, and the sign of a zero does not reach the tanh:
the dot product drops it.

The class of every reference must be the one of the runner's model (`log_reference`, `exp_reference`), from which
the framework suite `FastMathClassF16` takes its references; a `tanhf` reference must have the sign of its input
and be ±1 from `TANH_ONE` (0x4482) up, as `tanh_reference` is. The test handles float16 values as bits with its own
conversions, which the Helium image checks against the FPU's: under `-mcpu=cortex-m55+nomve` Arm GNU 14.3.1 loads
a float16 with the Advanced SIMD `VLD1`, which is undefined on the M55. For the same reason the scalar image
builds the kernels for `-mcpu=cortex-m55` with `ARM_MATH_AUTOVECTORIZE`, their plain C paths as the test
framework's variant F builds them.

It takes the options of the min/max runner (`--compiler`, `--linker`, `--opt`, `--source`) and
`--vec-math-header`, an `arm_vec_math_f16.h` put ahead of `Include/`. The negative control passes the upstream
`arm_vlog_f16.c` (and `arm_vexp_f16.c`, which is unchanged) through `--source` and the upstream header through
`--vec-math-header`. The runner accepts it only when the Helium image prints a
`FAIL: <function> <n> of <m> cases (<k> elements), <j> of 65536 sweep inputs` line for each of `arm_vlog_f16`,
`arm_vexp_f16`, `vlogq_f16`, `vtanhq_f16` and `arm_svm_sigmoid_predict_f16`, the scalar image for `arm_vlog_f16`,
and neither prints any other `FAIL:` line (such as a failed check of the references or of the test's float16
conversions) or `PASS:`. With Arm GNU 14.3.1 and with ATfE 20.1.0 at `-O3` the Helium image reports
`FAIL: arm_vlog_f16 15 of 16 cases (266 elements), 34787 of 65536 sweep inputs` (the 33 793 zeros, negatives,
infinities and NaN, and 994 subnormals), `FAIL: arm_vexp_f16 8 of 16 cases (79 elements), 12916 of 65536 sweep
inputs` (every input from 11.09375 up but 11.09375 itself, and +inf),
`FAIL: vlogq_f16 0 of 0 cases (997 elements), 33793 of 65536 sweep inputs` (997 of the 1023 subnormal scalings)
and `FAIL: vtanhq_f16 0 of 0 cases (0 elements), 31477 of 65536 sweep inputs`: the 14 038 inputs from 5.16796875
to +inf, which give −inf or NaN, 159 of the 169 from 4.5078125 to 5.1640625 (down to 0.029 at 5.1640625), the
14 207 from −4.5078125 to −inf (−1.0107), the 1024 quiet NaN (−1.0107) and the 2049 from −0 to −1.22e-4 (+0).
The sigmoid SVM line is `FAIL: arm_svm_sigmoid_predict_f16 0 of 0 cases (0 elements), 14376 of 65536 sweep
inputs` with Arm GNU (the 14 207 and the 159, and the 10 inputs whose tanh is −inf; the other 14 028 give a NaN
sum, whose class is the first one there) and 14366 with ATfE (the 14 207 and the 159). The scalar image reports
`FAIL: arm_vlog_f16 15 of 16 cases (266 elements), 34783 of 65536 sweep inputs`.
`test_run_mve_fast_math_f16_exact.py` pins the models, the case plan, the verdict and the suite's patterns.

## MVE FIR q31 state-bound regression

`mve_fir_q31_state_bound.c` runs `arm_fir_q31` with each documented buffer ending at an MPU-inaccessible guard: the
state buffer of exactly the documented length (Helium: `numTaps + blockSize − 1` samples after `8·⌈blockSize/4⌉`
words of temporary data; scalar: `numTaps + blockSize − 1` samples), the `blockSize` input samples of each call, and
the coefficients (padded with zeros to a multiple of four for Helium). Eight words before the state and around the
output are canaries. The 1440 cases are 1–40 taps (the 1–4, 5–8, …, 25–28 and 29–32 tap paths and the general one)
at block sizes 0–9, 15–17 and 31–35, each with the two input pools of `run_mve_q31_filter_exact.py`; a case
initializes an instance and makes two calls with the init `blockSize`. `run_mve_fir_q31_state_bound.py` takes the
expected outputs from that runner's integer model, so they are compared bit for bit, and after each call the state
must hold the last `numTaps − 1` input samples. The initializer must clear the whole documented length and write
nothing past it.

A MemManage fault is recovered and the case runs again with one more word between the faulting buffer and its
guard, until nothing faults, so a failing kernel is measured instead of stopped at its first access: for each tap
range the image reports how many words past the state were touched, how many of them were written, and how many
words past the input were read. Before the cases it checks that a read of the first and of the last word of each
guard faults and is attributed to that guard. The guards use `REGRESSION_GUARD_BYTES` of `regression_checks.h`.

It builds and runs two images, Helium (`-mcpu=cortex-m55`) and scalar (`-mcpu=cortex-m55+nomve`), which must report
`PASS: 1440 FIR q31 state-bound cases (helium)` and `(scalar)`. It takes the options of the min/max runner
(`--compiler`, `--linker`, `--opt`, `--source`). The negative control passes the upstream `arm_fir_q31.c` through
`--source` and builds only the Helium image. That kernel loads four state words for the last block of taps of every
output, so it reads up to three words past the state whenever `numTaps` is not a multiple of four; with 1–4 taps or
with the general path it also copies a whole vector for the last 1–3 input samples of a block, reading up to three
words past the input and writing them past the state, and loads a whole vector for the last 1–3 words of the final
state copy. The runner accepts the control only on the line
`FAIL: arm_fir_q31 <n> of 1440 cases touch memory outside the documented buffers` with no `PASS:`; with Arm GNU
14.3.1 at `-O3` n is 1160, the first case printed is
`FAIL: arm_fir_q31 numTaps=1 blockSize=1 touches 3 state words past the documented 9 (3 written) and 3 input words past the block`,
and the kernel also reports `FAIL: arm_fir_q31 264 of 1440 cases give a wrong output or state` (the rounding
`run_mve_q31_filter_exact.py` covers). `test_run_mve_fir_q31_state_bound.py` pins the case plan and the verdict.

## Q15 biquad exactness and bounds regression

`mve_biquad_q15_exact.c` checks `arm_biquad_cascade_df1_q15` bit for bit against its plain C path, and that it
reads and writes only its `blockSize` input and output samples, its 6·`numStages` coefficients and its
4·`numStages` state words. Each output is the exact sum of five 2.30 products, shifted right by 15 − `postShift`,
truncating, and saturated to 16 bits. `run_mve_biquad_q15_exact.py` computes the expected outputs and final states
in Python integers for three pools: full-range inputs and coefficients with the extremes (most outputs saturate),
coefficients within ±4096 (few saturate, and half of the sums have the half LSB set that a rounding shift would
carry), and edge values only (`INT16_MIN`, `INT16_MAX`, ±1, ±2, 0, ±0x4000). The 684 cases cover 1–3 stages,
`postShift` 0, 1, 3 and 13 and block sizes 0–17 and 33: every remainder of four below, at and above 10, where the
Helium kernel starts loading whole vectors. Half of the cases, and every blockSize 0 case, start from a nonzero
state. Each case makes a call, a call with blockSize 0 that must leave the state and the output as they are, and a
second call on one instance, and its final state is compared as well. Each case runs twice: with the input,
output, state and coefficient buffers each ending at an MPU-inaccessible guard, and with each starting right after
one; the bytes on the other side of every buffer are canaries. The MemManage handler opens the guard that faulted
and resumes the call, so a kernel that leaves a buffer is reported per buffer and side and its values are still
compared.

The runner builds and runs three images, which must report `PASS: 684 Q15 biquad exactness cases (helium)`,
`(dsp)` and `(plain C)`: Helium (`-mcpu=cortex-m55`, the `ARM_MATH_MVEI` path), DSP extension
(`-mcpu=cortex-m55+nomve`, the `ARM_MATH_DSP` path) and plain C (`-mcpu=cortex-m55+nomve+nodsp`, neither macro).
The image does not compile when its flags select another path than the one the runner names. It takes the options
of the min/max runner (`--compiler`, `--linker`, `--opt`, `--source`). The negative control passes the upstream
kernel through `--source` and builds only the Helium image. It runs 540 cases: it leaves out the 144 at block
sizes 0–3 and every zero-length call, because the upstream Helium kernel computes its loop count as
`(blockSize - 4) >> 2`, which wraps to about 2^30 there, so the image never finishes. The runner accepts the
control only when the image reports `FAIL: arm_biquad_cascade_df1_q15 <n> of 540 cases (helium)` and a
`FAIL: … accessed memory before the start of the input` line (the first vector is loaded from `pIn - 2`), and
nothing reports `PASS:`. The upstream kernel fails all 540: every run also accesses memory past the end of the input,
and from two stages on before the start and past the end of the output; its values are right (`guard 1080, canary 0,
output 0, state 0`). `test_run_mve_biquad_q15_exact.py` pins the model, the case plan and the cases the control
keeps.

The same 684 cases run in Arm's test framework as the `FilterExactQ15` suite, which is in
`Testing/cmake/ci_suites.txt`, so the coverage gate sees every line of the kernel on the host and target
variants. `Testing/PatternGeneration/FilterExactQ15.py` writes its patterns from this runner's pools, cases and
model, which it imports, and `test_run_mve_biquad_q15_exact.py` fails when the checked-in patterns are not what
it writes. The suite compares the outputs and the final state, makes the zero-length call and checks canary words
around every buffer; it cannot see a read outside a buffer, which stays with the MPU guards of this regression.

Two things are outside this regression, because the paths differ there and the documentation does not settle
which is right. Beyond `postShift` 13 the shifted sum can exceed 32 bits: the plain C and DSP-extension paths keep
its low 32 bits before saturating, while the Helium path saturates the 64-bit sum (with b0 = b1 = b2 = −32768,
a1 = a2 = 32767 and inputs of −32768, the second output at `postShift` 15 and the third at 14 are −32768 on the
first two paths and 32767 on Helium). And the DSP-extension path multiplies the coefficient slot documented as 0
by the neighbouring input sample, where the other two paths ignore it (b0 = 0x2000 with 0x1000 in the slot turns
the inputs 0x4000, 0x2000 into 5120, 4096 instead of 4096, 2048).

## Float biquad DF1 state regression

`mve_biquad_df1_float_state.c` checks the state that `arm_biquad_cascade_df1_f32` and `arm_biquad_cascade_df1_f16`
carry from one call to the next. For a remainder of one sample the Helium kernels store the sample before it as
the new x[n−2]; they took it from the last input of the vector loop, a variable that is still 0 when the loop did
not run. Every call with blockSize 1 therefore stored 0 as x[n−2] in each stage, and a stream fed one sample per
call was filtered without its b2 terms. `run_mve_biquad_df1_float_state.py` sends one 48-sample stream per type
(values in [2, 4)) through 1–3 stages of two stable coefficient sets with b2 ≠ 0, cut into calls in 15 ways: one
block, blocks of 1–9 and of 17, a leading and a trailing 1-sample call, mixed sizes with a 1-sample call between
the others, and a sequence with zero-length calls; 180 cases. After every call the image checks bit for bit that
stage 0 holds the last two inputs given so far, that a 1-sample call moved each stage's x[n−1] to x[n−2] and
y[n−1] to y[n−2], that every later stage's x history is the previous stage's y history, that the last stage's y
history is the last two outputs written, that a zero-length call changed no state word, and that nothing but the
call's outputs and the 4 × `numStages` state words was written (guard words around both). At the end of the
stream the output must agree with a double-precision reference computed by the runner, and with the image's own
one-block output, within the bounds of Arm's suites: BIQUADF32's relative error of 2·10⁻⁴ and 94 dB SNR, and
BIQUADF16's |a − b| ≤ 0.1 + 0.05·|b| and 27 dB. The Helium paths sum in another order with look-ahead
coefficients, so their outputs are not compared bit for bit; in the Helium image the largest error is 0.23 % of
the f32 bound and 4.0 % of the f16 bound, with an SNR of at least 135.8 dB and 56.8 dB.

The runner builds and runs two images, Helium (`-mcpu=cortex-m55`) and scalar (`-mcpu=cortex-m55+nomve`), and
takes the options of the min/max runner (`--compiler`, `--linker`, `--opt`, `--source`). They must report
`PASS: 180 biquad DF1 float state cases (helium)` and `(scalar)`. Built with Arm GNU, the scalar image leaves the
f16 kernel out and reports `PASS: 90 biquad DF1 float state cases (scalar)`: for a CPU with FP16 and without MVE,
Arm GNU 14.3.1 loads and stores `__fp16` with `vld1.16`/`vst1.16`, Advanced SIMD instructions the Cortex-M55 does
not have, and any float16 code raises a UsageFault (UNDEFINSTR). ATfE uses `vldr.16`/`vstr.16`, and its scalar
image runs both kernels.

The negative control passes the earlier kernels through `--source`. The runner accepts it only when the Helium
image fails the state check in exactly the cases that make a 1-sample call after the first sample (the splits
`ones`, `rest_then_one`, `mixed` and `zeros`; `FAIL: arm_biquad_cascade_df1_f32 24 of 90 cases` and the same for
f16), fails the stream check in every `ones` case and in none that passes the state check, reports no other
failure, and the scalar image still passes. A 1-sample call on the zeroed state (`one_then_rest`) and a remainder
of one after a vector loop (`fives`, `nines`, `seventeens`) are right upstream and must pass. The first lines are
`FAIL: arm_biquad_cascade_df1_f32 set=0 stages=1 split=ones state: call 1 (blockSize 1 at sample 1) stage 0 x[n-2]
is 0x00000000, expected 0x400D651C` and `FAIL: arm_biquad_cascade_df1_f32 set=0 stages=1 split=ones stream: output
32 is 2.18466473, the reference gives 3.81659371, 2.72e+03 times the error bound; SNR 9.6 dB, bound 94.0 dB`. The
36 streams the upstream kernels get wrong are between 1810 and 8280 times the f32 error bound and between 4.3 and
17.6 times the f16 one, with an SNR of 4.9–22.9 dB. `test_run_mve_biquad_df1_float_state.py` pins the case plan,
the bounds, which cases the control must fail, and that a model of the defect leaves both bounds.

## Float16 biquad DF1 init coefficient regression

`mve_biquad_df1_f16_init_coeffs.c` checks the look-ahead coefficients that `arm_biquad_cascade_df1_mve_init_f16`
stores for the Helium `arm_biquad_cascade_df1_f16`. That kernel computes eight outputs at a time, so the init
stores 96 float16 words per stage: the weight of each of eight inputs and of the four state words in each of
eight outputs, sums of products of b0, b1, b2, a1, a2 up to the eighth degree. The init computed them in float32,
from expressions the compiler may fuse into multiply-adds or, under `-ffast-math`, reorder, so the stored words
depended on the compiler, the optimisation level and the flags. It now evaluates them in double, every product
and sum through a `volatile` so that each is rounded in program order, and converts each result once to
float16: the rule #123 gave the float32 init.

`run_mve_biquad_df1_f16_init_coeffs.py` holds that rule as `stored()` (a Python float is the same double) and
the exact expression in rationals, rounded once to float16, as `exact()`. It runs the init on 778 coefficient
sets, in 401 calls of 0–4 stages, and the image compares all 96 words of every stage with `stored()` bit for bit
(any NaN where a NaN is expected). The sets, by class:

- `suite` (141), the stages of Arm's BIQUADF16 patterns; `stable` (128), random stable sections; `near_unstable`
  (64), pole pairs at radius 1 − 2⁻ʲ for j = 3…10 at eight angles; `bits` (96), random finite bit patterns;
- `tie` (68): b1 + a1·b0 exactly halfway between two float16 numbers, in seven binades, between subnormal
  numbers, at the step to the first normal number and above the largest number; the even neighbour, or infinity,
  is expected;
- `f32_tie` (120): b1 + a1·b0 a quarter of a float32 unit above or below such a tie, in ten binades, so that a
  float32 sum, fused or not, is the tie itself and rounds to the wrong neighbour;
- `dyadic` (16): multiples of 1/2 up to 2, exact in float32 in any order;
- `cancellation` (32): a2 = −a1²/2, where the weight of y[n−2] in output 7 is exactly zero, and b1, b2 or a2 set
  to minus the float16 rounding of the terms they are added to;
- `subnormal` (40), `extreme` (32: ±65504, ±2⁻²⁴, ±0, ±1, 32768 and the smallest normal number, all five at
  ±65504 and at ±2⁻²⁴ among them) and `zeros` (4);
- `nonfinite` (29): an infinity or a quiet NaN of either sign, or a signalling NaN, in each position, and
  0 × ∞; the expected words follow IEEE 754 (a zero column times an infinite a1 is a NaN);
- `double_rule` (8), below.

In every finite set outside `double_rule` the stored word is the exact expression rounded once to float16, the
sign of a zero aside; `plan()` refuses a set that is in the wrong class. This does not hold for every input: a
double keeps 53 bits, and the exact value of an eighth-degree expression of float16 numbers can need more. The
`double_rule` sets are built on that: coeffs[7][2] is b2 + a1·(b1 + a1·b0) + a2·b0, where b2 + a2·b0 is a float16
tie and the middle term, below 2⁻⁴², is less than half a unit of the double sum. The double sum is then the tie,
and the init stores the even neighbour where the exact value rounds to the other one: 6 words of each set, one
float16 unit away (a1 = 2⁻²⁴, a2 = 0.5: stable sections). They pin the rule the init implements, which is a
single rounding of the double evaluation and not a correct rounding of the exact expression.

After every call the image also checks that the instance holds `numStages`, the modified coefficients and the
state, that the 4 × `numStages` state words are zero, that the input coefficients are unchanged, and that
nothing else was written: the stages after `numStages`, a guard stage on each side of the modified coefficients
and eight guard words on each side of the state keep their fill. A call with 0 stages must write nothing.

The runner builds and runs two Helium images (`-mcpu=cortex-m55`), one with `-ffast-math` and one with
`-ffp-contract=off`, and takes the options of the min/max runner (`--compiler`, `--linker`, `--opt`, `--source`).
They must report `PASS: 778 biquad DF1 f16 init coefficient sets (fast-math)` and `(strict)`. The look-ahead
coefficients exist only in the Helium build (`ARM_MATH_MVE_FLOAT16` without `ARM_MATH_AUTOVECTORIZE`), so there
is no scalar image.

The negative control passes the earlier init through `--source`. The runner accepts it only when both images
fail, in coefficient words and nothing else (`coef`, or `class` when a word is an infinity or a NaN on one side
only), in every `f32_tie` set and in no `dyadic` set, and end with one summary line that counts the failing
sets. With Arm GNU 14.3.1 at `-O3` the images end with
`FAIL: arm_biquad_cascade_df1_mve_init_f16 141 of 778 sets, 941 words, largest distance 19968` (fast-math) and
`FAIL: arm_biquad_cascade_df1_mve_init_f16 147 of 778 sets, 943 words, largest distance 1024` (strict); the
distance is in float16 units between the stored and the expected word. A `f32_tie` line is
`FAIL: arm_biquad_cascade_df1_mve_init_f16 class=f32_tie set=513 coef: 7 of 96 words differ, 0 in infinity or NaN,
largest distance 1; coeffs[1][7] is 0x0400, expected 0x0401`. Besides the 120 `f32_tie` sets, the strict image
fails 3 `suite` sets and 3 `stable` sets by one unit in 1 or 2 words (the fast-math image, whose sums are fused,
1 `stable` set), the 8 `double_rule` sets, 2 `extreme` sets and 11 `cancellation` sets (fast-math 10): where the
exact weight is zero, the float32 sums leave up to 6.1·10⁻⁵ for a1 = 2.8125, and 24 or an infinity for a1 = 90.

`test_run_mve_biquad_df1_f16_init_coeffs.py` checks the model by exact rational arithmetic: the rounding to
float16 is the identity on every float16 and, at each of the 31744 boundaries between adjacent magnitudes and
in the doubles next to it on both sides, gives the neighbour below, the even neighbour and the neighbour above,
as the conversion `stored()` uses does; `stored()` is the recurrence with every product and sum rounded to
double by rational arithmetic, for every finite set; the exact coefficients reproduce eight steps of the direct
form I recurrence from any history. It pins the classes (what each is built to hit, and that the stored word
differs from the exact rounding in the `double_rule` sets only) and which logs the control accepts.

## MVE Q15 and Q7 FIR exactness regression

`mve_fir_q15_q7_exact.c` checks `arm_fir_q15` and `arm_fir_q7` bit for bit against their plain C paths, and that
they stay inside their buffers. `run_mve_fir_q15_q7_exact.py` computes the expected outputs in Python integers:
the exact sum of the `numTaps` products, shifted right by 15 (Q15) or 7 (Q7) and saturated to the output type. The
5814 cases run every tap count from 1 to 82 (Q15) and from 1 to 146 (Q7) at block sizes 1–9, 15–17 and 31–35 with
full-range samples and small coefficients, so that a sample taken from the wrong place shows, and 27 (Q15) and 30
(Q7) of those tap counts again with full-range coefficients and with values whose sums sit at the saturation
limits. That reaches every specialised Helium path and the general paths (more than 32 or 64 taps) with five to
eleven (Q15) or ten (Q7) coefficient vectors, every number of coefficients in the last vector and every
`blockSize % 4`. Each case makes two calls on one instance with a zero-length call between them, then compares the
outputs and the `numTaps − 1` samples the kernel keeps at the start of the state.

The state (`numTaps + blockSize − 1` samples; `numTaps + blockSize` for Q15 with `ARM_MATH_LOOPUNROLL`, as
documented), the input, the coefficients (padded with zeros to a multiple of 8 or 16, the Helium contract) and
the output lie in four areas separated by MPU regions without access. A case runs three times: with each buffer
in the middle of its area, ending at the region above it, and starting right after the region below it. An access
to a guard region is caught, reported and the case abandoned; the 128 bytes on each mapped side of a buffer must
keep the fill of their area, and the input and the coefficients their values. Before the cases, a read at both
ends of every guard region must fault, or the run fails. `arm_fir_q15` documents an even `numTaps`, and its plain
C path leaves out the last coefficient of an odd count; the odd Q15 cases have a zero there, and with
`ARM_MATH_LOOPUNROLL` `arm_fir_init_q15` must refuse them with `ARM_MATH_ARGUMENT_ERROR` and leave the state alone.

The runner builds and runs three images, Helium (`-mcpu=cortex-m55`), plain C (`-mcpu=cortex-m55+nomve`) and the
unrolled DSP-extension path (`+nomve` with `ARM_MATH_LOOPUNROLL`), which must report
`PASS: 5814 FIR q15/q7 exactness cases (helium)`, `(scalar)` and `(unrolled)`. It takes the options of the min/max
runner (`--compiler`, `--linker`, `--opt`, `--source`). The negative control passes the earlier kernels through
`--source` and builds only the Helium image. The runner accepts the control only when every replaced kernel
reports its own `FAIL: <kernel> <n> of <m> cases` line and nothing reports `PASS:`. The image prints the first
failure of each kind for each kernel and goes on, so the upstream kernels report

- `FAIL: arm_fir_q15 taps=1 n=1 fine high: access past the end of the state` (every Helium path read whole
  vectors of samples, up to 7 or 15 past the state, when `numTaps` is not a multiple of 8 or 16);
- `FAIL: arm_fir_q15 taps=33 n=1 fine middle: wrote outside the state` (the general path copied 8 or 16 input
  samples for every 4 outputs, reading past the input and writing past the state);
- `FAIL: arm_fir_q15 taps=33 n=2 fine middle: output 1 got -635 expected -304` (the general path computed the
  last `blockSize % 4` outputs, when 2 or 3, from samples 2 (Q15) or 4 (Q7) apart, and shifted the Q15 ones twice
  when 3);

and the same three for `arm_fir_q7` at 1, 65 and 65 taps, then `FAIL: arm_fir_q15 2108 of 2312 cases` and
`FAIL: arm_fir_q7 3298 of 3502 cases`: all but the specialised-path cases whose `numTaps` is a multiple of 8 or
16. Of these, 1258 and 1904 (every general-path case) write outside the state, and 590 and 892 give a wrong
output. `test_run_mve_fir_q15_q7_exact.py` pins the model and the case plan.

The suites `FirExactQ15` and `FirExactQ7` of the Arm test framework (`Testing/desc.txt`, `Testing/cmake/ci_suites.txt`)
check the same outputs in the pull-request CI, where the coverage gate needs the general paths to run. Their
patterns come from `Testing/PatternGeneration/FirExactQ15Q7.py`, which imports this runner's model and input pools:
660 Q15 cases (even tap counts, as `arm_fir_init_q15` refuses an odd one with `ARM_MATH_LOOPUNROLL`) and 792 Q7
cases. They compare outputs and guard words only; reads outside a buffer are this regression's part.

## MVE float-to-Q conversion regression

`mve_float_to_q_exact.c` checks the Helium `arm_float_to_q7`, `arm_float_to_q15`, `arm_float_to_q31` and
`arm_f16_to_q15` bit for bit against their scalar paths, without and with `ARM_MATH_ROUNDING`. The scalar paths
multiply by 2^7, 2^15 or 2^31 in the input's format, add 0.5 (−0.5 unless the product is greater than zero) in
that format when `ARM_MATH_ROUNDING` is defined, truncate toward zero with a C cast and saturate.
`run_mve_float_to_q_exact.py` models that in Python: a Python float is a binary64, in which the product by a power
of two and the sum with 0.5 of a binary32 or binary16 value are exact below 2^52, so packing the exact value once
with `struct`'s `f` or `e` format (to nearest even, overflow to infinity) is the target's one binary32 or binary16
operation; `test_run_mve_float_to_q_exact.py` pins the model, the inputs and the case plan. Adding 0.5 in the
input's format is not rounding to nearest: the largest float below 0.5 gives 1, and an odd integer of 24 bits
(11 bits in float16, so 1025 gives 1026) gives the next even one; the Helium paths reproduce that.

The 4262 float32 inputs are the values either side of every integer and every .5 tie of Q7 up to ±130.5, of
selected ones of Q15 and Q31 (around powers of two, full scale, random), ±full scale and their neighbours, the
limits of the casts (2^15, 2^31 and 2^63 after scaling) and of the float product, ±0, subnormals, infinities, NaNs,
and 1152 random values (any bit pattern, [−1, 1) and [−2.5, 2.5)); `arm_f16_to_q15` takes all 65536 float16 bit
patterns. Each kernel converts its inputs in blocks of 0–9, 15–17, 31–33 and 255 elements, placed so that every
float32 input meets both the vector loop and the tail of every kernel; the 16 elements after each output must stay
untouched. That is 251719 calls: 15857 for each float32 kernel and 204148 for `arm_f16_to_q15`.

The C cast is undefined for a NaN and for a value outside the integer type it casts to: `q31_t` for Q7 and Q15,
`q15_t` for Q7 with `ARM_MATH_ROUNDING`, `q63_t` for Q31, `q31_t` for float16 (where the product overflows to
infinity from an input of 2.0). The Helium kernels convert every element with `VCVT`, which gives 0 for a NaN and
saturates; the expected value of such an input is that result, checked in the Helium images. The scalar images
count those elements and report what they return on `INFO:` lines without checking it. Compiled with Arm GNU
14.3.1 the scalar `arm_float_to_q31` returns `INT32_MIN` for a scaled value in [2^63, 2^64), −1 from 2^64 up and
for +∞ (mirrored for negative inputs: `INT32_MAX`, then 1), which is libgcc's `__aeabi_f2lz`, and the scalar
`arm_float_to_q7` with `ARM_MATH_ROUNDING` wraps the rounded value to 16 bits before saturating it, so 256.0 gives
−128; every other undefined input gives the `VCVT` result there, and compiled with ATfE 20.1.0 all of them do.

It builds and runs four images, Helium (`-mcpu=cortex-m55`) and scalar (`-mcpu=cortex-m55+nomve`), each without
and with `-DARM_MATH_ROUNDING`, which must report `PASS: 251719 float-to-Q cases (helium)`, `(helium-rounding)`,
`(scalar)` and `(scalar-rounding)`. In the scalar images `arm_f16_to_q15.c` alone is compiled with
`-mcpu=cortex-m55 -DARM_MATH_AUTOVECTORIZE` (its plain C path as the test framework's variant F builds it): under
`+nomve` Arm GNU 14.3.1 loads a float16 into a VFP register with the Advanced SIMD `VLD1`, which is undefined on
the M55. It takes the options of the min/max runner (`--compiler`, `--linker`, `--opt`, `--source`). The negative
control passes the earlier kernels through `--source` and runs all four images. The earlier Helium kernels
converted with `VCVTA` (to nearest, ties away from zero) whatever the macro said, and only the float32 kernels'
scalar tails followed it, so both Helium images must report `FAIL: <kernel> <n> of <m> cases (<e> elements)` for
every replaced kernel and nothing may report `PASS:` there, while both scalar images must still pass. Without the
macro the first failure printed is `FAIL: arm_float_to_q7 n=16 start=0 i=7 in=0x3B800000 got 1 expected 0`
(0.00390625 × 128 = 0.5); with it the loops differ from the scalar path only where adding 0.5 is not rounding to
nearest (`FAIL: arm_float_to_q15 n=8 start=1576 i=2 in=0x377FFFFF got 0 expected 1`, and for float16
`in=0x00002801 got 1025 expected 1026`), and, compiled with Arm GNU, the scalar tails of the Q7 and Q31 kernels
fail on the undefined inputs above. With Arm GNU 14.3.1 at `-O3` the Helium image reports 2312, 4143 and 2556 of
15857 cases for Q7, Q15 and Q31 and 38708 of 204148 for float16, and the Helium image with the macro 1762, 33,
1611 and 5373.

The suite `SupportExactF32` runs the same arithmetic in the Arm test framework (`Testing/desc.txt`; its patterns
come from `PatternGeneration/SupportExactF32.py`, which imports this runner's model), so the pull-request CI and
its coverage gate reach the three float32 kernels: no other suite in `Testing/cmake/ci_suites.txt` calls them.
It compares 1300 calls per kernel exactly (8883 outputs) at block sizes 0, 1, 3, 4, 7, 8, 15, 16, 17 and 33,
placed so that each of its 512 inputs meets the vector loop and the tail of every kernel; the outputs are preset
to the complement of their references, and the 16 elements after them must stay untouched. As it also runs where
only the plain C path exists, every input has a defined C cast in all three kernels and both builds (no NaN or
infinity, below 2^15 after the Q7 scaling). `ARM_MATH_ROUNDING` is private to the library, so the suite holds
references for both builds and asks the library which it is through `arm_f64_to_q15`, a plain C kernel that
follows the same macro: variant C checks the rounded references, the other variants the truncated ones, and a
library that answers neither way fails every test. `SupportExactF16` is the float16 companion for
`arm_f16_to_q15` (`Testing/desc_f16.txt`, 370 inputs below 2.0 in magnitude, 6373 outputs); it runs on the
variants that have float16 (F, G and H in CI).
`test_run_mve_float_to_q_exact.py` checks that the committed pattern files are the ones the model generates.

## Spline and sort bounds regression

`spline_sort_bounds.c` checks that `arm_spline_f32`, `arm_sort_f32` with each of its six algorithms and
`arm_merge_sort_f32` touch only their documented buffers and return, from blockSize 0. These kernels are plain C
on every target. Every buffer of a call (the queries, the output and the instance's `x`, `y` and coefficients; a
sort's input, its output and the merge sort's working buffer) lies in a block of its own between two
MPU-inaccessible guards, and each case runs twice: with the buffers ending at their upper guards, then starting
at their lower guards, so an access before or after any of them faults. The rest of each block must keep its
canary bytes and the inputs their values, and a SysTick deadline (2^24 cycles; 64 × 2^24 for the five large sorts)
ends a call that does not return. `run_spline_sort_bounds.py` computes the expected outputs, which are exact:

- Sorts, 532 rows: the seven kernels at 0–5, 7–9, 15–17, 24, 31–33, 48, 63 and 64 elements (every power of two
  that a guarded block holds, the sizes next to them and two between them), ascending and descending, in place
  and out of place, on random, ascending, descending and mostly equal inputs (multiples of 1/8, one kind of zero,
  no NaN); each direction and placement meets each kind of input. The reference is the sorted input, for
  `arm_bitonic_sort_f32` too: it runs the network of the next power of two without the comparisons that reach
  past blockSize. Five more cases sort a permutation of 0…n−1 in place with the bitonic sort: ascending at
  n = 32768, 65536 and 1000, descending at 65536 and 40000.
- Splines, 392 rows: eight instances of 2, 3 and 5 nodes (hand-made cubic coefficients, and collinear points
  through `arm_spline_init_f32`, natural and, from 3 nodes, parabolic runout, with its `tempBuffer` and
  coefficient buffer guarded too) with the queries inside the nodes, in the first interval, on the last node,
  below the first node, above the last one and across all of them, at blockSize 0–5 and 7–9. A case makes two
  calls on one instance, each followed by a zero-length call at the end of the buffers. Nodes and queries are
  multiples of 1/2, b, c and d integers and the y values odd multiples of 1/16, so every product and partial sum
  is a float32: the result is the same in any evaluation order, fused or not.

It builds and runs two images, Helium (`-mcpu=cortex-m55`) and scalar (`-mcpu=cortex-m55+nomve`), which must
report `PASS: 784 spline and 1069 sort bounds cases (helium)` and `(scalar)`. A wrong result is reported once per
kernel and blockSize. It takes the options of the min/max runner (`--compiler`, `--linker`, `--opt`, `--source`).
The negative control passes the upstream kernels through `--source`; because a fault ends the run, each one is
linked into images of its own, and both of them must report that kernel's failures and no `PASS:` line:

- `arm_spline_interp_f32.c`: `FAIL: arm_spline_f32 n=2 direct inside blockSize=0 end-guarded: access 0 bytes past
  the end of xq` (the loops read the next query before testing the count);
- `arm_bubble_sort_f32.c`: `FAIL: arm_bubble_sort_f32 blockSize=0 dir=1 out-of-place end-guarded: access 0 bytes
  past the end of pDst` (`blockSize - 1` wraps);
- `arm_selection_sort_f32.c`: `FAIL: arm_selection_sort_f32 blockSize=0 dir=1 out-of-place end-guarded: did not
  return in 1 x 2^24 SysTick cycles` (the same wrap: 2^32 − 1 iterations that touch no memory);
- `arm_bitonic_sort_f32.c`, three lines: `FAIL: arm_bitonic_sort_f32 blockSize=3 dir=1 out-of-place end-guarded:
  output 0 got 0x40100000 expected 0xbfc00000` (a length that is not a power of two is copied unsorted),
  `FAIL: arm_bitonic_sort_f32 blockSize=4 dir=0 out-of-place end-guarded: output 0 got 0x421a8000 expected
  0x42210000` (from four elements a descending sort merges in ascending order) and `FAIL: arm_bitonic_sort_f32
  blockSize=32768 dir=1 in-place: did not return in 64 x 2^24 SysTick cycles` (the pass size, a `uint16_t`,
  doubles to 0). It reports a wrong output at every size from 3, first ascending at the lengths that are not
  powers of two and first descending at the powers of two.

`test_run_spline_sort_bounds.py` pins the model, the case plan, the control's verdict and the patterns of the CI
suite `SortExactF32`, which runs the sort rows of the same model on every variant of the Arm test framework.

## MFCC buffer regression

`mve_mfcc_tmp_buffer.c` runs `arm_mfcc_f32`, `arm_mfcc_f16`, `arm_mfcc_q31` and `arm_mfcc_q15` (RFFT based, the
default) with a `pTmp` of exactly the length `arm_mfcc_tmp_buffer_size` returns. The image first checks that length
against the "MFCC (RFFT based)" table of `Documentation/Doxygen/src/transformbuffers.md`: `fftLen` elements for f32
and f16; for q31 and q15, `fftLen + 2` with Helium and `2·fftLen` without. `pTmp` and `pSrc` each end at an
MPU-inaccessible guard; where they start on a 32-byte MPU granule (always, except for the `pTmp` of the fixed-point
kernels with Helium) they also start right after one, otherwise canary bytes fill the granule below them. `pDst`
ends at a guard and follows canary bytes.

The cases are every `fftLen` from 32 to 4096 with two synthetic banks of six overlapping mel filters, `low`, which
stops one bin below the Nyquist bin `fftLen/2` as the banks of Arm's generator do, and `nyquist`, whose last filter
has a non-zero weight on that bin; and, at `fftLen` 256, 512 and 1024, the configurations of Arm's MFCC suites
(`Testing/Source/Tests/mfccdata.c`, `mfccdata_f16.c`: 20 filters, 13 outputs). Each runs with three pairs of inputs
from noise, a ±0.5 alternation (all of its energy in the Nyquist bin) and zeros (the path that skips the
normalisation); the two inputs of a pair go through one instance in two calls without clearing `pTmp` in between,
so the second call would pick up a value the first left past the transform's output. That is 57 cases per kernel.

For `arm_mfcc_f32` and `arm_mfcc_f16` both outputs must be finite and equal, bit for bit, the outputs of the image's
`reference_f32` and `reference_f16`: the upstream sequence of library calls on a `pTmp` of `2·fftLen` elements, with
the Nyquist bin unpacked into `pTmp[fftLen]` as the upstream `arm_mfcc_f16` does. The fixed-point kernels are
checked for their bounds and their `ARM_MATH_SUCCESS` status only. A MemManage fault is recovered; a case that
faults past `pTmp` runs again with room between the documented length and the guard, found by bisection, so the
image reports how many elements past `pTmp` a kernel reaches, how many of them it writes, and whether its output is
then the reference's. Before the cases it checks that a read of the first and of the last word of each guard faults
and is attributed to that guard. The guards use `REGRESSION_GUARD_BYTES` of `regression_checks.h`.

The fixed-point MFCC passes its `pSrc` to `arm_rfft_q31` and `arm_rfft_q15`, whose Helium forward transform read
two elements past its input until #145 ("Fixed-point RFFT input-bound regression" below). Until then the Helium
image gave these kernels two readable canary elements between `pSrc` and its guard; now their `pSrc` ends at the
guard like the others, and a kernel that reads past it reports `faults past pSrc`.

It builds and runs two images, Helium (`-mcpu=cortex-m55`) and scalar (`-mcpu=cortex-m55+nomve`), which must report
`PASS: 228 MFCC buffer cases (helium)` and `(scalar)`. Built with Arm GNU the scalar image leaves `arm_mfcc_f16`
out and reports `PASS: 171 MFCC buffer cases (scalar)`: for a CPU with FP16 and without MVE, Arm GNU 14.3.1 loads
and stores a float16 with `vld1.16`/`vst1.16`, Advanced SIMD instructions the Cortex-M55 does not have (ATfE uses
`vldr.16`/`vstr.16`). It takes the options of the min/max runner (`--compiler`, `--linker`, `--opt`, `--source`).
The negative control passes the upstream `arm_mfcc_f32.c` and `arm_mfcc_f16.c` through `--source`. Both called `arm_cmplx_mag` over `fftLen`
bins of a `pTmp` that holds `fftLen/2`, and so read `fftLen` elements past it; the f16 kernel first wrote the
Nyquist bin into `pTmp[fftLen]` and `pTmp[fftLen + 1]`, and the f32 kernel took that bin from whatever those two
elements held. The runner accepts the control only if every image reports, for each replaced kernel it runs,
`FAIL: arm_mfcc_f32 57 of 57 cases touch memory outside the documented buffers` (and the same line for
`arm_mfcc_f16`), each `fftLen` line as `past pTmp up to <fftLen> elements touched, 0 written` (f16: `2 written`),
`FAIL: arm_mfcc_f32 24 of 57 cases give a wrong output or status` (the 24 `nyquist` cases, whose output depends on
memory the kernel never wrote) and no such line for `arm_mfcc_f16`, whose output with the room is the reference's.
The first case printed is
`FAIL: arm_mfcc_f32 fftLen=32 bank=low inputs=noise,alternating touches 32 elements past the documented 32 of pTmp (0 written)`.
`test_run_mve_mfcc_tmp_buffer.py` pins the case plan and the verdicts.

## Float16 complex magnitude regression (small magnitudes)

`mve_cmplx_mag_f16_small.c` checks `arm_cmplx_mag_f16` on magnitudes down to zero. The Helium kernel takes the
square root of the float16 sum of squares with a Newton iteration on 1/sqrt(sum) and squares its estimate; for a
magnitude under 3.7e-3 that square left the float16 range, and the kernel returned 0 (under 3.0e-4 and from 2.07e-3
to 3.73e-3) or +inf (from 3.0e-4 to 2.07e-3) in its loop, and 0 or a value up to 28 % low in its tail. A mel filter
of `arm_mfcc_f16` over such a bin then held +inf.

`run_mve_cmplx_mag_f16_small.py` builds it twice, for Helium (`-mcpu=cortex-m55`) and for the plain C path
(`-mcpu=cortex-m55+nomve`), with the library's `-ffast-math`; the images must report
`PASS: 28 complex magnitude cases, 93008 sweep inputs (helium)` and `(scalar)`. The two sweeps are every float16
magnitude whose square stays finite as the real part, with a zero imaginary part (23 552 inputs, up to 256) and
with an equal imaginary part (22 952), signs alternating. Each runs twice: in blocks of 8, 16, 24 and 248, so that
every input meets the Helium loop, and in blocks of 7, which the Helium kernel sends through its predicated tail.
The 28 cases are the edges (zeros, subnormals, the magnitudes above, 2^-7 where the sum of squares becomes normal,
both parts small, pairs with two intervals, ordinary values, the largest squares), padded to whole vectors, and blocks of n = 0–9, 15, 16, 17
and 23 drawn from the edges and from random pairs. Every output block is followed by a canary, and an output is
preset to a value that fails, so a lane that is not written is found.

The runner computes the expected values in exact arithmetic: a result is right when it is, within the relative
error of Arm's `ComplexTestsF16` (6e-2, |a − b| over the mean of |a| and |b|), the square root of a float16 sum of
the two squares, with either, both or neither square rounded first. Each such sum gives an interval of float16 bit
patterns, and the image accepts an output only inside one of them. For most inputs the intervals overlap and are
joined into one; where the sum is a few units of the smallest subnormal they are apart (959 inputs of the
equal-parts sweep, and 11 case elements), and a value in the gap is refused: two parts of 1.83e-4 (0x0A00) sum
to one unit or to two, so the result is 0x0B89–0x0C3F or 0x0D54–0x0E01 and 0x0CC0, 17 % from either root, is
wrong. The header holds the first interval of every input and a sorted list of the further ones, and before it
runs the kernel the image tries its check on 108 probes of the runner (the ends of intervals, the values next to
them, the middle of gaps); a wrong verdict is reported as `FAIL: the check gives the wrong verdict on <n> of 108
probes`. The image compares integers, so the check does not depend on the target's float16 support: a magnitude
whose square rounds to zero (under 1.73e-4) must give exactly 0, and one whose sum of squares is two units of the
smallest subnormal the root of that. Inputs whose square leaves the float16 range (from 256) are not part of it:
there the Helium loop returns NaN and the plain C path and the Helium tail +inf, which this regression does not
cover.

The scalar image builds the kernel for `-mcpu=cortex-m55` with `ARM_MATH_AUTOVECTORIZE`, its plain C path as the
test framework's variant F builds it: under `-mcpu=cortex-m55+nomve` Arm GNU 14.3.1 loads a float16 with the
Advanced SIMD `VLD1`, which is undefined on the M55. It takes the options of the min/max runner (`--compiler`,
`--linker`, `--opt`, `--source`). The negative control passes the upstream `arm_cmplx_mag_f16.c` through
`--source`; the runner accepts it only when the Helium image prints one
`FAIL: arm_cmplx_mag_f16 <n> of 28 cases (<k> elements), <j> of 93008 sweep inputs` line with n, k and j above
zero, no other `FAIL:` line and no `PASS:`, and the scalar image passes. With Arm GNU 14.3.1 and with ATfE 20.1.0
at `-O3` the line is `FAIL: arm_cmplx_mag_f16 21 of 28 cases (68 elements), 17101 of 93008 sweep inputs`.
`test_run_mve_cmplx_mag_f16_small.py` pins the model, the case plan and the verdict.

## Helium-order host reference regression

`mve_helium_order_reference.c` holds the plain C sources of `Testing/hct/host_reference/helium_order` to the Helium
kernels they stand for: `arm_cmplx_mult_cmplx_f32`, `arm_mat_vec_mult_f32`, `arm_mat_cmplx_mult_f32` and
`arm_biquad_cascade_df1_f32`. helia-core-tester records the cortex-m55 goldens of these four kernels on the host
from those sources (the host reference built with `CMSISDSP_HOST_REFERENCE_ORDER=helium`, the profile's
`helium_order` variant), because their Helium paths round and sum in an order the plain C kernels do not: lane by
lane in the two matrix kernels, and with the other product fused in the complex multiply, and four outputs at a time
from the coefficients `arm_biquad_cascade_df1_mve_init_f32` derives in the biquad cascade. On wide inputs the plain
C result is then outside the float tolerance, and no tolerance is widened for it.

The image links each source next to its kernel as `helium_order_<kernel>`, runs both on the same random inputs
(normal floats of either sign with exponents from -12 to 12, so sums cancel and round) and requires the same bits
in every output element, with a canary word on each side of both outputs. A fourth pass draws exponents from -112
to -88, where every product is +0 or -0 and the outputs are sums of signed zeros. Per pass: complex multiplies
of 1 to 24, 31, 32, 33, 64, 127 and 255 samples; matrix-vector products of 1-9 rows by 1-13 columns and 16x17,
5x7 and 17x16; complex matrix products of every shape up to 6x6x6 but 1x1x1 (the 2x2, 3x3 and 4x4 kernels among
them) and 16x17x9, 8x9x7, 9x8x7, 17x16x17 and 5x15x4; biquad cascades of 1 to 8 stages on blocks of 1 to 20
samples and 1x64, 3x127, 5x33 and 8x255 (stages x samples), with random coefficients below 0.5 in magnitude
(drawn as the inputs in the signed-zero pass) and a random initial state, comparing the final state as well as
the outputs. 1x1 is left out: the Helium kernel computes it as scalar
code and the source hands it to the plain C kernel, which the image replaces with a stub that fails the run if it
is called.

`run_mve_helium_order_reference.py` builds the kernels as helia-core-tester builds the library, with `-ffast-math`
and `-fno-associative-math` (`Testing/hct/target`), and the sources as the host reference builds them
(`-O2 -fno-fast-math -ffp-contract=fast`, no vectorization). The image must report
`PASS: 2136 helium-order cases, 55392 elements`. It takes `--compiler`, `--linker` and `--opt` (the kernels'
level) like the min/max runner.

The negative control (`--control source-order`) builds the plain C kernels of `Source/` in place of the sources;
the plain C biquad cascade reads the coefficients as given, not the derived ones. The runner accepts it only when
the image prints one `FAIL: <kernel> <n> of <m> cases (<k> of <j> elements)` line for each of the four kernels,
with n and k above zero, no other `FAIL:` line and no `PASS:`. With Arm GNU 14.3.1 at `-O3` the lines are
`arm_cmplx_mult_cmplx_f32 118 of 120 cases (2117 of 6736 elements)`,
`arm_mat_vec_mult_f32 365 of 480 cases (973 of 2492 elements)`,
`arm_mat_cmplx_mult_f32 850 of 880 cases (10394 of 25736 elements)` and
`arm_biquad_cascade_df1_f32 601 of 656 cases (10182 of 20428 elements)`; ATfE 20.1.0 at `-O2` gives 112 cases and
1083 elements for the first, the same for the middle two, and 606 cases and 10019 elements for the biquad.
`test_run_mve_helium_order_reference.py` pins the case count, the kernel list (against the host reference project
and the CI plan) and both verdicts.

With an odd number of columns in A, the Helium `arm_mat_cmplx_mult_f32` loads the last vector of A and of B with
its unused lanes zeroed, so one partial sum takes +0 * +0; the source models that, and the signed-zero pass holds
it. (Before the tail loads were predicated, the kernel loaded a whole vector of A there and the sign of such a
zero depended on what followed the row.)

## Fixed-point FFT host reference regression

`mve_fixed_fft_reference.c` does the same for the fixed-point FFTs: `arm_cfft_q15`, `arm_cfft_q31`, `arm_rfft_q15`
and `arm_rfft_q31`. The DSP and plain C paths of these kernels agree bit for bit. The Helium paths round at other
places (they halve at every addition, saturate each doubled complex product and use twiddles rounded to nearest) and
differ from them by a few LSB, so helia-core-tester records the cortex-m55 goldens from plain C sources that round
as Helium does.

The image runs each source next to its kernel at every length (complex 16 to 4096, real 32 to 8192), forward and
inverse, with and without bit reversal, on full-range, near-zero, extreme and full-scale DC and Nyquist inputs, and compares every element of
the output and input buffers, two past their end included. It must report
`PASS: 720 fixed-point FFT cases, 1308160 elements`. `run_mve_fixed_fft_reference.py` takes `--compiler`, `--linker`
and `--opt` like the runner above. Its negative control (`--control planted`) changes one element of every output of
the sources; every case of every kernel must then fail.

## Complex matrix-product tail regression

`mve_mat_cmplx_mult_tail.c` runs `arm_mat_cmplx_mult_f32`, `arm_mat_cmplx_mult_f16`, `arm_mat_cmplx_mult_q31` and
`arm_mat_cmplx_mult_q15` on an A of rows × inner and a B of inner × cols that each end at an MPU-inaccessible
guard. The Helium kernels take a row of A two complex elements at a time (f16 and q15: four) against as many rows
of one column of B. For the last, partial block the float and q31 kernels gathered B under the tail predicate but
loaded A as a whole vector, and the q15 kernel predicated A but gathered four rows of B; the 3×3 routines of f32
and f16 loaded whole vectors of a three-element row too (the q31 one predicates). What was read past a row of A
was multiplied by the zeroed lanes of B and accumulated: an out-of-bounds read at the last row of A (q15: past B),
and in the float kernels NaN in every output of a row whose successor starts with an infinity or a NaN, where the
plain C path gives the finite products. All of these loads are predicated now.

The cases are every shape with rows and inner from 1 to 9 and cols from 1 to 4, 324 per kernel: every count of
four-row blocks (q31: two-row) and remaining rows, every remainder of a row, one to four columns (q15 takes two
at a time), and the 1×1 to 4×4 routines. The image and `run_mve_mat_cmplx_mult_tail.py` share the generator of
the inputs; the runner computes the expected outputs exactly. For q31 and q15 they are the plain C definition in
Python integers, the 64-bit sum of the products shifted right by 31 or 15 and saturated (q15 inputs span the full
range; q31 inputs stay below 2^27, so no sum saturates: `run_mve_mat_q31_products.py` has those). The float inputs
are multiples of 1/4 up to 7/4 in magnitude, so every product and partial sum is exact in float32 and in float16
in any order of summation, and an output must have the expected bits (a zero of either sign for a zero).

The float kernels also run each shape with a non-finite first element in every second row of A: +inf or −inf in
its real part (`inf-odd`, `inf-even`) or a NaN in its imaginary part (`nan-odd`, `nan-even`), in the odd rows or
in the even rows from the third on, 1080 further cases per kernel. Such a row's outputs must have the class IEEE
754 gives them in any order of summation (NaN where the infinity meets a zero of B, otherwise an infinity of the
product's sign; NaN for a NaN), and the rows between them must keep their finite bits.

A MemManage fault is recovered: the case is counted as reading past that matrix and runs again without the
guards, so one run reports each kernel's bounds and outputs. Before the cases the image checks that a read of the
first and of the last word of each guard faults and is attributed to that guard. The outputs lie between canary
bytes, and canary bytes follow the q15 kernel's scratch buffer, which has the 2·inner·cols elements its plain C
path uses. The guards use `REGRESSION_GUARD_BYTES` of `regression_checks.h`.

It builds and runs two images, Helium (`-mcpu=cortex-m55`) and scalar (`-mcpu=cortex-m55+nomve`), which must report
`PASS: 3456 complex matrix-product tail cases (helium)` and `(scalar)`. Built with Arm GNU the scalar image leaves
`arm_mat_cmplx_mult_f16` out and reports `PASS: 2052 complex matrix-product tail cases (scalar)`: for a CPU with
FP16 and without MVE, Arm GNU 14.3.1 loads and stores a float16 with `vld1.16`/`vst1.16`, Advanced SIMD
instructions the Cortex-M55 does not have (ATfE uses `vldr.16`/`vstr.16`). It takes the options of the min/max
runner (`--compiler`, `--linker`, `--opt`, `--source`). The negative control passes the upstream kernels through
`--source`. The runner accepts it only if the scalar image passes (the plain C paths load no vectors) and the
Helium image reports, for the replaced kernels, exactly the cases the runner's `upstream_reads_past` and
`upstream_leaks` give:
`FAIL: arm_mat_cmplx_mult_f32 779 of 1404 cases read past pSrcA` and
`FAIL: arm_mat_cmplx_mult_f32 600 of 1404 cases give a wrong output or status` (an odd inner, the 1×1 product
apart; the wrong outputs are those of its cases with a non-finite row),
`FAIL: arm_mat_cmplx_mult_f16 1088 of 1404 cases read past pSrcA` and
`FAIL: arm_mat_cmplx_mult_f16 838 of 1404 cases give a wrong output or status` (an inner that is not a multiple of
four, the 1×1 and 2×2 products apart), `FAIL: arm_mat_cmplx_mult_q31 178 of 324 cases read past pSrcA` (an odd
inner, the 1×1 and 3×3 products apart) and `FAIL: arm_mat_cmplx_mult_q15 252 of 324 cases read past pSrcB` (an
inner that is not a multiple of four), both with correct outputs once the guards are off. The
first cases printed are `FAIL: arm_mat_cmplx_mult_f32 1x1x2 finite: reads past pSrcA, ...` and
`FAIL: arm_mat_cmplx_mult_f32 2x1x1 inf-odd: element 0 is 0x7fc00000, expected 0xc02c0000`.
`test_run_mve_mat_cmplx_mult_tail.py` pins the model, the case plan and the verdict.

The coverage gate reads the framework suites only. Arm's `BinaryTestsF32`, `BinaryTestsQ31` and `BinaryTestsQ15`
run the changed loads of their kernels; `BinaryTestsF16` is not in CI, so the suite `BinaryExactF16`
(`Testing/desc_f16.txt`, patterns from `PatternGeneration/BinaryExactF16.py`, which imports the runner's model)
runs `arm_mat_cmplx_mult_f16` on 164 of the shapes (one and two columns of B, and 3×3 and 4×4), each finite, with
+inf or −inf in the odd rows and with a NaN in the even rows from the third on: 438 calls. It copies A and B in
front of 16 elements of NaN, so on a target without an MPU a read past either matrix puts NaN into a finite
output.

## Matrix-product tail regression

`mve_mat_mult_tail.c` runs `arm_mat_mult_q31`, `arm_mat_mult_opt_q31`, `arm_mat_mult_q15` and `arm_mat_mult_q7` on
an A of rows × inner and a B of inner × cols. The last three keep the transpose of B in `pState`, which the image
gives the inner × cols elements the transpose takes. A, B and that buffer each end at an MPU-inaccessible guard.
The Helium kernels read past all three:

- `arm_mat_mult_q31` takes a row of A four values at a time against four rows of one column of B. For the last,
  partial block it gathered B under the tail predicate and loaded A as a whole vector, and its 2×2 and 3×3
  routines loaded four values of a row of two or three: up to three values past the row, past A at the last row.
  `arm_mat_mult_opt_q31` has the same 2×2 and 3×3 routines.
- `arm_mat_mult_opt_q31`, `arm_mat_mult_q15` and `arm_mat_mult_q7` multiply rows of A by rows of the transpose
  (4, 8 and 16 values at a time), two rows by two rows, then the last column and the last row. For the last
  partial block they loaded whole vectors of A and of the transpose and predicated only the multiply, and the
  two-row loop loaded the first vector of its upper row before it knew the row was that long: up to 3, 7 and 15
  values past A and past `pState`. The 2×2, 3×3 and 4×4 routines of q15 and q7 loaded 8 and 16 values per row of A.
- `arm_mat_trans_q31` and `arm_mat_trans_q15` (the generic routines of `arm_helium_utils.h`, also behind
  `arm_mat_trans_f32` and `arm_mat_trans_f16`) gathered a whole vector of a column for its last partial block:
  up to three (16-bit: seven) rows past the source, which for the products is B.
- `arm_mat_cmplx_trans_q31`, `_f32`, `_q15` and `_f16` (the complex routines of the same header, which have no
  square special cases) gather a column two rows at a time (16-bit: four) and did the same: one row (16-bit: up
  to three) past the source.

Nothing wrong came of the values, which met zeroed or unselected lanes or were not stored. Every one of these
loads is predicated now, and the two-row loop loads a vector where it uses it.

The cases are every shape with rows of 1, 2, 3, 4, 5 and 8, inner from 1 to 17 and cols from 1 to 5, 510 per
product: one row, one column, pairs of rows and columns with and without a last one (q31: four-row blocks and
every count of remaining rows), every remainder of a row for each vector length, and the 1×1 to 4×4 routines.
`arm_mat_trans_q31` and `arm_mat_trans_q15` run on the 85 sources of inner × cols, from the place of B into the
place of `pState`, so a write past the destination faults too; the four complex transposes run on the same 85
shapes of complex elements (every remainder of the rows of a vector, at one to five columns). A transposed output
must have the bits of its input; the float inputs are finite values of both signs given by their bits. The image
and `run_mve_mat_mult_tail.py` share the generator of the inputs, and the runner computes the expected outputs in
Python integers with the plain C definition: the 64-bit sum of the products shifted right by 31 and truncated
(q31), shifted right by 15 and saturated (q15, inputs over the full range), or the 32-bit sum shifted right by 7
and saturated (q7, full range). The q31 inputs are multiples of 16 below 2^27, for which no sum wraps and the
upstream q31 kernels, which round every product at 2^-8, are exact too (`run_mve_mat_q31_products.py` has the full
range).

A MemManage fault is recovered: the case is counted as reading past that matrix and runs again without that one
guard, so one run reports every matrix a kernel reads past, and its outputs. Before the cases the image checks,
for each of the eight sets of guards, that a read of the first and of the last word of a guard faults and is
attributed to it exactly when the guard is on. The outputs lie between canary bytes, and canary bytes precede
`pState`. The guards use `REGRESSION_GUARD_BYTES` of `regression_checks.h`.

It builds and runs two images, Helium (`-mcpu=cortex-m55`) and scalar (`-mcpu=cortex-m55+nomve`), which must report
`PASS: 2550 matrix-product tail cases (helium)` and `(scalar)`. Built with Arm GNU the scalar image leaves
`arm_mat_cmplx_trans_f16` out and reports `PASS: 2465 matrix-product tail cases (scalar)`: for a CPU with FP16
and without MVE, Arm GNU 14.3.1 loads and stores a float16 with `vld1.16`/`vst1.16`, Advanced SIMD instructions
the Cortex-M55 does not have (ATfE uses `vldr.16`/`vstr.16`). It takes the options of the min/max runner
(`--compiler`, `--linker`, `--opt`, `--source`). The negative control passes the four upstream kernels and the
upstream `arm_helium_utils.h` through `--source` (the header replaces the one in a copy of `Include`). The runner
accepts it only if the scalar image passes (the plain C paths load no vectors) and the Helium image reports, for
what was replaced, exactly the cases the runner's `upstream_reads_past` gives, with correct outputs once the
guards are off:

| Kernel | past `pSrcA` | past `pSrcB` | past `pState` | of |
| --- | --- | --- | --- | --- |
| `arm_mat_mult_q31` | 389 | | | 510 |
| `arm_mat_mult_opt_q31` | 389 | 377 | 387 | 510 |
| `arm_mat_mult_q15` | 449 | 426 | 446 | 510 |
| `arm_mat_mult_q7` | 480 | | 477 | 510 |
| `arm_mat_trans_q31` | | 63 (`pSrc`) | | 85 |
| `arm_mat_trans_q15` | | 71 (`pSrc`) | | 85 |
| `arm_mat_cmplx_trans_q31`, `_f32` | | 45 (`pSrc`: an odd number of rows) | | 85 |
| `arm_mat_cmplx_trans_q15`, `_f16` | | 65 (`pSrc`: rows not a multiple of four) | | 85 |

as `FAIL: arm_mat_mult_q15 449 of 510 cases read past pSrcA` and so on; the first cases printed are
`FAIL: arm_mat_mult_q31 1x1x2: reads past pSrcA, ...` and `FAIL: arm_mat_trans_q31 1x1x1: reads past pSrc, ...`.
`arm_mat_mult_q7` transposes with `arm_mat_trans_q7`, which predicates its gather since #15. The model leaves out
one load of the two-row loop whose value is never used (a compiler removes it from `-O1` on), so the control
refuses `--opt O0`. `test_run_mve_mat_mult_tail.py` pins the model, the case plan and the verdict.

The coverage gate reads the framework suites only: Arm's `BinaryTestsQ31`, `BinaryTestsQ15` and `BinaryTestsQ7`
run every changed line of the four kernels on the Helium variants. `arm_helium_utils.h` is outside the gate's
scope (`Source` and `Include/dsp`).

## Fixed-point RFFT input-bound regression

`mve_rfft_input_bound.c` runs `arm_rfft_q31` and `arm_rfft_q15`, forward and inverse, with `pSrc` and `pDst` each
ending at an MPU-inaccessible guard. `pSrc` has the transform length, `fftLen` elements, for the forward transform
and the `fftLen + 2` of `arm_rifft_input_buffer_size` for the inverse; `pDst` has the length of
`arm_rfft_output_buffer_size` for the forward transform (`fftLen + 2` with Helium, `2·fftLen` without) and `fftLen`
for the inverse. The image first checks the two functions against the "RFFT Output Buffer Size" and "RIFFT Input
Buffer Size" tables of `Documentation/Doxygen/src/transformbuffers.md`. Where a buffer starts on a 32-byte MPU
granule it also starts right after a guard; otherwise canary bytes fill the granule below it.

The Helium forward transform read two elements past `pSrc`, at every length. After the complex transform of half
the length, in place in `pSrc`, `arm_split_rfft_q31` and `arm_split_rfft_q15` take bins 1 to `fftLen/2 − 1` from
`pSrc[2]` on, two (q15: four) to a vector. The last vector holds one bin (q15: three), and its load of four
(q15: eight) elements ended at `pSrc[fftLen + 1]`. What it read went into `pDst[fftLen]` and `pDst[fftLen + 1]`,
which the kernel then overwrites with the Nyquist bin, so no output depended on it. The load is now predicated by
the elements `pSrc` has left. Everything else in the two stages was in bounds and is unchanged: the gather of the
mirrored bins ends at `pSrc[0]`; the coefficient gathers of the last vector read the two guard elements after the
tables (#2, `run_mve_rfft_table_guards.py`); the last store writes `pDst[fftLen]` and `pDst[fftLen + 1]`, inside
the `fftLen + 2` of the Helium output; and the inverse stages, Helium and plain C, read the `fftLen + 2` elements
the inverse transform documents. `arm_mfcc_q31` and `arm_mfcc_q15` hand their `pSrc` of `fftLen` samples to these
transforms; "MFCC buffer regression" above now ends it at a guard too.

The cases are every length from 32 to 8192, forward and inverse, on an instance from the initializer of that
length (compact tables) and from `arm_rfft_init_q31`/`arm_rfft_init_q15` (the master tables with a stride): 36 per
kernel. Each must give, bit for bit, the output of the same call on buffers with room around them, and leave the
same values in `pSrc`, where the forward transform keeps its complex transform. The Helium and the plain C
transforms round differently (Arm's suites allow an absolute error), so there is no exact model of a whole
transform.
There is one of the split stages: the Helium image also calls `arm_split_rfft_q31`, `arm_split_rifft_q31`,
`arm_split_rfft_q15` and `arm_split_rifft_q15` with the instance's tables on random inputs, 18 cases each, against
outputs that `run_mve_rfft_input_bound.py` computes in Python integers from the coefficients of
`Source/CommonTables/arm_common_tables.c` (read with `Scripts/genFixedRFFTTwiddleCoefs.py`): a bin is the halved
sum (`vhaddq`) of two complex products, each part of which is the doubled sum or difference of two products, its
high half, saturated (`vqdmladhq`, `vqdmlsdhq` and their exchanging forms). The image and the runner share the
generator of the inputs, which take the full range; a forward q31 input is below 2^30 in magnitude, so that the sum
and the difference of the first two, which that stage halves, fit 32 bits.

The inverse stages add the conjugate of the second product. Upstream multiplies its imaginary part by −1, and a
product saturated at −1 stays −1: the output is off by half the range, as bins with a magnitude above 1 (both parts
large) reach from length 128 on with these inputs. The kernels now take that part from a halved difference
(`vhsubq_m`). Every other output keeps its bits. Such products still saturate at ±1, which plain C does not do.

A MemManage fault is recovered. A case that faults past `pSrc` runs again with four more bytes (one q31 element,
two q15 elements) of canary between `pSrc` and its guard, up to 16 elements, so one run reports how far past `pSrc`
a kernel reaches, whether it writes there, and its output with that room. The room grows four bytes at a time
because the Helium q15 transform moves its bins as 32-bit words and takes an alignment fault on a `pSrc` that is
not on a multiple of four. Before the cases the image checks that a read of the first and of the last word of each
of the four guards faults and is attributed to that guard. Any other fault ends the run with `FAIL: HardFault`.
The guards use `REGRESSION_GUARD_BYTES` of `regression_checks.h`.

It builds and runs two images, Helium (`-mcpu=cortex-m55`) and scalar (`-mcpu=cortex-m55+nomve`), which must report
`PASS: 144 fixed-point RFFT input-bound cases (helium)` and `PASS: 72 fixed-point RFFT input-bound cases (scalar)`
(the scalar image has no split-stage cases: their expected outputs are the Helium arithmetic's). It takes the
options of the min/max runner (`--compiler`, `--linker`, `--opt`, `--source`). The negative control passes the
upstream `arm_rfft_q31.c` and `arm_rfft_q15.c` through `--source`. The runner accepts it only if the scalar image
passes (the plain C stages load no vectors) and the Helium image reports every forward case of a replaced kernel,
and no other, with correct outputs once it has the room, and the inverse split stages' cases with a saturated −1:

```
FAIL: arm_rfft_q31 18 of 36 cases touch up to 2 elements past pSrc (0 written)
FAIL: arm_rfft_q15 18 of 36 cases touch up to 2 elements past pSrc (0 written)
FAIL: arm_split_rfft_q31 18 of 18 cases touch up to 2 elements past pSrc (0 written)
FAIL: arm_split_rfft_q15 18 of 18 cases touch up to 2 elements past pSrc (0 written)
FAIL: arm_split_rifft_q31 14 of 18 cases give a wrong output
FAIL: arm_split_rifft_q15 14 of 18 cases give a wrong output
```

The first case printed is
`FAIL: arm_rfft_q31 fftLen=32 forward sized: touches 2 elements past pSrc (0 written), address ..., pc ...`.
`test_run_mve_rfft_input_bound.py` pins the model, the case plan and the verdict.

The coverage gate reads the framework suites only: Arm's `TransformRQ31` and `TransformRQ15`, both in
`Testing/cmake/ci_suites.txt`, run every changed line of the two kernels on the Helium variants.

## SVM prediction regression

`mve_svm_predict_exact.c` runs the eight SVM predictions (`arm_svm_linear_predict`, `arm_svm_polynomial_predict`,
`arm_svm_rbf_predict` and `arm_svm_sigmoid_predict`, `_f32` and `_f16`) with the dual coefficients, the support
vectors and the input vector each ending at an MPU-inaccessible guard. The Helium kernels take the support vectors
four at a time, then two, then one, and two things were wrong in them:

- `arm_svm_sigmoid_predict_f32` and `_f16` did not advance the coefficient pointer past their two-row block, as
  the polynomial and rbf kernels do. With 4n + 3 support vectors the last one was weighted with the coefficient
  of the vector two before it, and the class could be wrong: with 3 or 7 support vectors of which only the last
  has a coefficient, the kernel returned the class of the intercept.
- The polynomial, rbf and sigmoid kernels loaded a whole vector of dual coefficients for each block (`vld1q`) and
  masked the sum to the block's rows. The float32 kernels read up to three coefficients past the array wherever
  the count is not a multiple of four; the float16 kernels, whose vector holds eight, read four to seven past it
  at every count. What was read met lanes the merging multiply-add leaves alone, so no sum depended on it, an
  infinity or a NaN after the array included.

The sigmoid kernels now advance, and the loads are predicated to the rows of their block (`vldrwq_z_f32`,
`vldrhq_z_f16`). Not changed: the linear kernels take the coefficients one at a time, and all eight kernels load
the last partial vector of a support vector and of the input under the tail predicate.

A case is one prediction. Each kernel runs at every number of support vectors from 0 to 17 and at the dimensions
1 to 9, 15, 16 and 17 (every remainder of the vectors of four and of eight columns, after no, one and two whole
vectors). `run_mve_svm_predict_exact.py` generates the inputs as small integers and computes the class in
integers; they are chosen so that the class depends neither on the order of the sums nor on the accuracy of exp
and tanh:

- linear and polynomial (degrees 1 to 3): every product, power and partial sum is an integer below 2048, exact
  in float16 too and with or without fused multiply-add. Three intercepts put the decision value at 1, 0 and −1,
  so a sum that is off by any integer changes a class; at 0 the class must be `classes[0]`.
- rbf: a support vector is the input (the kernel is 1) or differs from it by 4 in one element (exp(−16) or
  less). The dual coefficients are 1 or −1 and two intercepts put the decision value at 1/2 and −1/2.
- sigmoid: the argument of tanh is −16, 0 or 16 (the kernel is −1, 0 or 1), with the coefficients and intercepts
  of rbf. In both, kernel values within 1/64 of the ideal ones keep the class.

These are the dense cases, 648 for the linear and the polynomial kernel and 432 for the other two. In a
one-coefficient case a single support vector has a coefficient, each position in turn at every count and at the
dimensions 3, 8 and 17, with either sign, and the intercept is one that coefficient must overcome: the class is
wrong when the kernel value of that vector is weighted with any other coefficient. That is 918 cases per kernel,
5832 cases in all, each run in float32 and in float16.

A MemManage fault is recovered: the case is counted as reading past that array and runs again without that one
guard, so one run reports every array a kernel reads past and the class it gives. The memory of the guards holds
NaN, which the second run reads where the first faulted. Before the cases the image checks, for each of the eight
sets of guards, that a read of the first and of the last word of a guard faults and is attributed to it exactly
when the guard is on. The result lies between two canary words. Any other fault ends the run with
`FAIL: HardFault`. The guards use `REGRESSION_GUARD_BYTES` of `regression_checks.h`.

It builds and runs two images, Helium (`-mcpu=cortex-m55`) and scalar (`-mcpu=cortex-m55+nomve`), which must report
`PASS: 11664 SVM prediction cases (helium)` and `(scalar)`. Built with Arm GNU the scalar image leaves the float16
kernels out and reports `PASS: 5832 SVM prediction cases (scalar)`: for a CPU with FP16 and without MVE, Arm GNU
14.3.1 loads and stores a float16 with `vld1.16`/`vst1.16`, Advanced SIMD instructions the Cortex-M55 does not
have (ATfE uses `vldr.16`/`vstr.16`). It takes the options of the min/max runner (`--compiler`, `--linker`,
`--opt`, `--source`). The negative control passes the six upstream polynomial, rbf and sigmoid kernels through
`--source` (the linear kernels are the upstream ones). The runner accepts it only if the scalar image passes (the
plain C paths index the coefficients by the support vector) and the Helium image reports, for what was replaced,
exactly the cases the runner's `upstream_reads_past` and `coefficient_row` give, and nothing past the support
vectors or the input:

| Kernel | past `pDualCoef` | wrong class | of |
| --- | --- | --- | --- |
| `arm_svm_polynomial_predict_f32` | 1146 (count not a multiple of four) | | 1566 |
| `arm_svm_rbf_predict_f32` | 990 | | 1350 |
| `arm_svm_sigmoid_predict_f32` | 990 | 58 | 1350 |
| `arm_svm_polynomial_predict_f16` | 1530 (every count but 0) | | 1566 |
| `arm_svm_rbf_predict_f16` | 1326 | | 1350 |
| `arm_svm_sigmoid_predict_f16` | 1326 | 58 | 1350 |

as `FAIL: arm_svm_sigmoid_predict_f32 990 of 1350 cases read past pDualCoef`,
`FAIL: arm_svm_sigmoid_predict_f32 58 of 1350 cases give a wrong class` and so on; the first cases printed are
`FAIL: arm_svm_polynomial_predict_f32 1 vectors of 1, dense, intercept 110/2: reads past pDualCoef, ...` and
`FAIL: arm_svm_sigmoid_predict_f32 3 vectors of 3, dense, intercept 5/2: class 22, expected 11`. The 58 wrong
classes are all at 3, 7, 11 and 15 support vectors: the 24 cases whose one coefficient is the last vector's, 16
whose one coefficient is used a second time for the last vector, and 18 dense ones. The other classes are right
with NaN after the coefficients. `test_run_mve_svm_predict_exact.py` pins the model, the case plan and the
verdict.

The coverage gate reads the framework suites only. Arm's `SVMF16` gives the polynomial, rbf and sigmoid kernels
10 support vectors of dimension 10 and never runs a one-row block, and `SVMF32` is not in
`Testing/cmake/ci_suites.txt`. `SVMExactF32` and `SVMExactF16`
(`Testing/PatternGeneration/SVMExact.py`) run the model's cases at 0 to 9 support vectors and the dimensions 3, 8
and 17, 660 predictions each, on every variant that has the type; the unit test holds their patterns to the
generator.

## Kullback-Leibler special-input regression

`mve_kullback_leibler_special.c` checks `arm_kullback_leibler_f16` and `arm_kullback_leibler_f32` at the inputs
their Helium loops took off the plain C path. The plain C path sums pA·logf(pB / pA) and returns the negated sum:
a zero in the first vector gives NaN (0·logf(+inf)), a zero in the second +inf. The Helium loops multiply pB by a
Newton reciprocal of pA (`vrecip_hiprec_f16`, `vrecip_hiprec_f32`), which returns the largest float for a zero, so
the term of a zero pA was 0 times a finite logarithm and the result finite. The same reciprocal reads a float16
subnormal as a normal (a float32 one is flushed to zero), starts from a subnormal or negative estimate for a pA
from 2^14 (2^126) up and is NaN for an infinite one; the float16 quotient overflows where the float32 division of
the plain C path does not (65504 / 0.25); and a float32 subnormal pB is flushed, which made the result +inf. The
loops now note, from the bits, a lane whose pA is not a normal below 2^14 (2^126) or whose quotient is not a
positive normal (below 2^127 in float32, where the reciprocal's rounding decides whether pB / pA overflows), and
a block with such a lane is computed again as the plain C path computes it.

`run_mve_kullback_leibler_special.py` builds the image twice, for Helium (`-mcpu=cortex-m55`) and for the plain C
paths (`-mcpu=cortex-m55+nomve`), with the library's `-ffast-math`; the images must report
`PASS: 6311 Kullback-Leibler cases, 589824 sweep vectors (helium)` and `(scalar)`. The reference is the plain C
expression in IEEE arithmetic, rounded as the kernel's type rounds (the float16 kernel divides in float32 and
rounds the logarithm to float16): a NaN reference needs a NaN, an infinite one the same infinity, a finite one a
finite result. The runner's model gives the reference of each case; the image has the same model in C, built
without `-ffast-math`, takes the references of its sweeps from it, and reports a case on which the two models
differ in class as `FAIL: <n> cases where the model here and the runner's differ in class`.

The cases (3988 float16, 2323 float32):
- 208 pairs of special values for each type (16 pA by 13 pB: zeros of either sign, the smallest, a middle and the
  largest subnormal, the smallest normal, 0.25 and 1, 2^13 and 2^14 (2^125 and 2^126) either side of the
  reciprocal's range, the largest finite value, negatives, both infinities and NaN), each among ordinary
  probabilities in every lane of a vector and every element of the longest tail after it (blockSize 15 or 7, one
  case per position), in the one-element call, in a lane of a second vector and in the tail after two vectors;
- 160 calls per type with two special pairs at random positions, blockSize 2 to 17 (2 to 9), of which one
  float32 call is left out (see below);
- 84 probability vectors per type, four at each blockSize from 0 to 17 and at 23, 32 and 33, half of them with
  most of their mass in a few elements.
A case is left out when its class is not the same in every arithmetic a path may use: a product beyond the type's
range is an infinity, which meets the opposite infinity as NaN, but added to that infinity before it is rounded (a
fused multiply-add, which the compiler may form in the plain C loop) it leaves it; and a finite sum beyond half
the range (3e4, or 1.5e38) could overflow in one order of its terms only. Each input is followed by eight NaN elements, so a path that reads past
blockSize does not return a finite result.

The sweeps put each pattern into one lane of a vector of ordinary probabilities, as pA and as pB, against a zero,
a subnormal, 0.25 and the largest finite value in the other vector: every float16 bit pattern (in the lane its
bits choose; 8 × 65 536 calls) and each float32 sign and exponent with four mantissas, in each of the four lanes
(8 × 8192 calls). A sweep vector whose finite reference is beyond the same half of the type's range is skipped
and counted: 2967 float16 and 32 float32 ones.

A finite result is also held to the bound of Arm's suite for the type, |result − reference| ≤ abs + rel·|reference|
with abs 1e-2 and rel 5e-3 for float16 (`ABS_KULLBACK_ERROR`, `REL_KULLBACK_ERROR` of `StatsTestsF16`) and rel 1e-5
for float32 (`REL_ERROR` of `StatsTestsF32`; abs 4e-6, the rounding of 33 terms below 1, for a reference at zero).
That bound is one for probabilities, and the float16 loop, whose logarithm is float16 arithmetic, does not meet it
everywhere: with a pA above 1 (−17200 for 8192·logf(65504 / 8192) = −17024) and, by up to 3.9 times, with a pA
near its pB. So a float16 case with a pA above 1 in the loop's range is not held to it (253 cases), and a float16
sweep vector only when the pA of its swept lane is outside the loop's range, where the kernel computes the
block as plain C does whatever the quotient. The image counts the finite results outside the bound on inputs that are not held to
it, and prints the result farthest from its reference among those that are:
`INFO: arm_kullback_leibler_f16: farthest finite result at 883 thousandths of the bound, 767 outside it on inputs
not held to it, 2967 sweep vectors skipped` (Helium, Arm GNU 14.3.1 at `-O3`; 0 outside it in the scalar image and
for float32).

The scalar image builds the float16 kernel for `-mcpu=cortex-m55` with `ARM_MATH_AUTOVECTORIZE`, its plain C path
as the test framework's variant F builds it, and the object that calls it (the kernel returns a float16) with the
same flags: under `-mcpu=cortex-m55+nomve` Arm GNU 14.3.1 loads a float16 with the Advanced SIMD `VLD1`, which is
undefined on the M55. The rest of the test handles float16 values as bits. A fault ends the run with
`FAIL: HardFault (<image>)`. It takes the options of the min/max runner (`--compiler`, `--linker`, `--opt`,
`--source`). The negative control passes the upstream `arm_kullback_leibler_f16.c` and
`arm_kullback_leibler_f32.c` through `--source`; the runner accepts it only when the Helium image prints one
`FAIL: <kernel> <n> of <cases> cases, <k> of <vectors> sweep vectors` line for each replaced kernel, with n and k
above zero, no other `FAIL:` line and no `PASS:`, and the scalar image passes. With Arm GNU 14.3.1 at `-O3` the
lines are `FAIL: arm_kullback_leibler_f16 580 of 3988 cases, 126450 of 524288 sweep vectors` and
`FAIL: arm_kullback_leibler_f32 461 of 2323 cases, 17324 of 65536 sweep vectors` (ATfE 20.1.0: 126455 sweep vectors for float16, the rest the same).
`test_run_mve_kullback_leibler_special.py` pins the model, the case plan and the verdict.

The coverage gate reads the framework suites only. `StatsClassF16` and `StatsClassF32`
(`Testing/Source/Tests`, patterns from `PatternGeneration/StatsClass.py`, which imports the model here) call each
kernel with every special pair in a lane of a vector, in the tail after a vector, alone, and in a lane of a second
vector (780 and 832 calls); both are in `Testing/cmake/ci_suites.txt` and, with Arm's `StatsTestsF16` and
`StatsTestsF32`, run every changed line of the two kernels on the Helium variant.

## Q31 Clarke and Park sum saturation

`clarke_park_q31_saturation.c` checks both outputs of the four Q31 Clarke and Park transforms against the
Python integer model in `run_clarke_park_q31_saturation.py`. The model shifts each product as the kernel does,
keeps it in 64 bits, adds or subtracts the two products of an output in 64 bits and saturates the result once to
1.31. The 7644 input quadruples include the Cartesian product of nine full-scale and small values for each input
and sine/cosine, the five `CANCELLATION` cases (one per output of forward Clarke, Park and inverse Park where a
product leaves the Q31 range and the sum does not, among them `arm_clarke_q31(-0x40000000, 0x7fffffff)`, beta
1859775391, which saturating the product first gives as 1527558516), both signs of the first forward Clarke
product overflow and their immediate neighbors, and 1024 seeded quadruples. Each image checks 30576 calls.

The runner takes the common Corstone-300 options, `--compiler`, `--linker`, `--opt`, and `--source`. It builds
two Cortex-M55 `+nomve` images: one with DSP intrinsics, and one using the plain C implementations. Both must
pass. With an unmodified upstream `controller_functions.h` passed through `--source`, both images must report
the first full-scale case failing for forward Clarke and both Park transforms, and no other failure. Inverse
Clarke's products cannot exceed the Q31 range. `test_run_clarke_park_q31_saturation.py` pins the model, case
plan, boundary thresholds and control verdict, and checks that wherever no product of a transform overflows the
model gives the bits of the upstream header (`wrap`) and of per-product saturation (`clip`).

## Gaussian Bayes tail regression

`mve_bayes_tail.c` checks that the Helium `arm_gaussian_naive_bayes_predict_f32` and `_f16` read no element past
their buffers. The input, theta and sigma in turn end at an MPU guard, for every `vectorDimension` below two vectors
that leaves a partial one (float32 1-3 and 5-7, float16 1-7 and 9-15): 60 cases. There are two classes, and the
second one's row of theta and sigma touches the guard. The classes differ in their last element only, so the
predicted class, which is checked too, depends on the partial vector.

`run_mve_bayes_tail.py` takes the common Corstone-300 options, `--compiler`, `--linker`, `--opt` and `--source`, and
expects `PASS: 60 Gaussian Bayes tail cases`. For the negative control, pass the upstream kernels through `--source`:
every case of a replaced kernel must print `FAIL: <type> vectorDimension=<n> <buffer> read past its end` (18 for
float32, 42 for float16), with no other `FAIL:` line and no `PASS:`. `test_run_mve_bayes_tail.py` pins the verdict.

## Clip tail-load regression

`mve_clip_tail_loads.c` checks that the Helium `arm_clip_q7`, `_q15`, `_q31`, `_f32` and `_f16` read no element past
the source. The kernels load one vector ahead of the one they clip; before the fix, the first load, the look-ahead
load of the last pair of vectors and that of the tail read a whole vector, so every length, 0 and whole multiples of
the vector included, read past the source. For n = 0 to three vectors and 64, 100, 255 and 257 elements (145 cases),
the source ends at an MPU guard; a fault in the guard is recovered and reported. The output is compared bit for bit
with a scalar clip, and the element on each side of it must keep its canary.

`run_mve_clip_tail_loads.py` takes the common Corstone-300 options, `--compiler`, `--linker`, `--opt` and `--source`,
and expects `PASS: 145 MVE clip tail-load cases`. For the negative control, pass upstream `arm_clip_<type>.c` files
through `--source`: every case of a replaced kernel must print `FAIL: arm_clip_<type> n=<n> read past its end` (53
for q7, 29 for q15 and f16, 17 for q31 and f32), with no other `FAIL:` line and no `PASS:`.
`test_run_mve_clip_tail_loads.py` pins the verdict.
## Float16 atan2 signed-zero regression

`fast_math_atan2_f16_zero.c` checks the zero operands of `arm_atan2_f16`, which has one path, plain C. For x < 0 and
y = −0 it returned +π: under the library's `-ffast-math` (`-fno-signed-zeros`) Arm GNU drops its `signbit(y)` test.
The kernel now takes the sign of y from its bits, as `arm_atan2_f32` does since #125.

`run_fast_math_atan2_f16_zero.py` builds it for `-mcpu=cortex-m55` with the library's `-ffast-math` (under
`+nomve` Arm GNU 14.3.1 cannot run scalar float16 code) and expects `PASS: 18 atan2_f16 zero-operand cases`:
(±0, x < 0) gives ±`PIF16` (0x4248) exactly for x = −2^−24, −2^−14, −1, −2.5 and −65504; (±0, ±0) returns
`ARM_MATH_NANINF` and leaves the output untouched; (±1.25, ±0) gives ±`PI16HALF`. It takes the options of the
min/max runner (`--compiler`, `--linker`, `--opt`, `--source`). For the negative control, pass the upstream
`arm_atan2_f16.c` through `--source`: with Arm GNU the image must print
`FAIL: atan2_f16 (0x8000, <x>): expected 0 0xC248, got 0 0x4248` for each of the five negative x and nothing else.
ATfE keeps the `signbit(y)` test, so with it the upstream kernel passes and the control expects the `PASS:` line.
`test_run_fast_math_atan2_f16_zero.py` pins the cases and the verdict.
## LMS post-shift regression

`arm_lms_q15`, `arm_lms_norm_q15`, `arm_lms_q31` and `arm_lms_norm_q31` form each output from the 64-bit
accumulator. Upstream does it as `(uint32_t) acc_l >> lShift | acc_h << uShift` on the two 32-bit halves, which
shifts by 32 at postShift 15 (q15) or 31 (q31) and shifts a negative high half left at every postShift; both are
undefined. The kernels now take the low 32 bits of `acc >> lShift`, the value the upstream expression gives on the
target wherever it is defined, and at 15 and 31 the low word of the accumulator, which a Cortex-M register shift by
32 (result 0) gives too.

`lms_post_shift.c` runs each kernel at every postShift (0 to 15 for q15, 0 to 31 for q31) with numTaps 1, 2, 3, 4,
5 and 8, a block of 6 samples and five kinds of data: seeded full-range, endpoint values, values scaled to the
postShift, and every product at its largest positive or negative magnitude. With mu = 0 the coefficients do not
change, so `run_lms_post_shift.py` computes every output and error in Python and the image checks them and the
coefficients exactly: 960 q15 and 1920 q31 cases. Q31 coefficients are limited so that a sum of products stays
within 64 bits, and the normalized cases never pass 0 or the most negative value to `arm_recip_q15` or
`arm_recip_q31`, whose shifts are undefined there.

The runner builds four Corstone-300 images (`helium_unroll`, `cortex-m55` with `-DARM_MATH_LOOPUNROLL`;
`dsp_unroll` and `dsp`, `+nomve` with and without it; `plain_c`, `+nomve+nodsp`), each expecting
`PASS: 960 q15 and 1920 q31 LMS post-shift cases (<image>)`. It then builds the same cases for the host with
`--host-cc` (default `cc`) and `-fsanitize=shift-exponent`, with and without loop unrolling (`host_unroll`,
`host`), which must pass with no sanitizer report. It takes the common Corstone-300 options, `--compiler`,
`--linker`, `--opt` and `--build-dir`.

For the negative control, pass all four upstream kernels through `--source`. On the target the upstream kernels
must pass every case: there they compute what the fix does, at every postShift. On the host each of the four
upstream kernels must report `shift exponent 32`, and any mismatch must be at postShift 15 (q15) or 31 (q31),
where the host's shift by 32 leaves the high word in place (`FAIL: post_shift masks q15 lms=0x8000 ...`).
`test_run_lms_post_shift.py` checks the model against the upstream expression with target shift semantics at
every postShift, the case plan and both verdicts.
## Zero-length filter regression

`filter_zero_length.c` runs each biquad cascade (`df1` f32, q31, q15, fast q31 and q15, `df1_32x64` q31, `df2T` f64
and f32, stereo `df2T` f32, and the float16 `df1`, `df2T` and stereo `df2T`) with no stage, and `arm_fir_f64`,
`_f32`, `_f16`, `_q31`, `_q7` and `arm_fir_fast_q31` with no tap, at block sizes 4 and 17: each must return and leave
the state, the source and the destination as they were. The void FIR inits (f64, f32, f16, q31, q7) given 0 taps
and a block size of 0 must write nothing and set the fields; `arm_fir_init_q15`, the decimator inits (f64, f32, q31,
q15) and the interpolator inits (f32, q31, q15) must return `ARM_MATH_ARGUMENT_ERROR` for 0 taps and leave the
instance and the state alone. The state, source and destination sit between MPU guards and the coefficient pointer
points into one; a fault, or a case that does not return within a SysTick budget, is recovered and reported. Four
images: plain C and the DSP extension with `ARM_MATH_LOOPUNROLL` (both without float16, 40 cases), and Helium and
the auto-vectorized plain C build (`ARM_MATH_AUTOVECTORIZE`), both with `ARM_MATH_LOOPUNROLL` and float16 (49 cases).

`run_filter_zero_length.py` takes the common Corstone-300 options, `--compiler`, `--linker`, `--opt` and `--source`,
and expects `PASS: <n> zero-length filter cases (<image>)` from each image. For the negative control, pass upstream
kernel or init files through `--source`: every case of a replaced file must print `FAIL: <case> blockSize=<n>
(<reason>)` (a fault, a timeout, a write, or the wrong status), followed by the count, and no other case may fail.
`test_run_filter_zero_length.py` pins the case list and the verdict.
