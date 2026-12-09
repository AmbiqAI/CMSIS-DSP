/* ----------------------------------------------------------------------
 * Project:      CMSIS DSP Library
 * Title:        arm_biquad_cascade_df1_q15.c
 * Description:  Processing function for the Q15 Biquad cascade DirectFormI(DF1) filter
 *
 * $Date:        23 April 2021
 * $Revision:    V1.9.0
 *
 * Target Processor: Cortex-M and Cortex-A cores
 * -------------------------------------------------------------------- */

/*
 * Copyright (C) 2010-2021 ARM Limited or its affiliates. All rights reserved.
 *
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the License); you may
 * not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an AS IS BASIS, WITHOUT
 * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#include "arm_compiler_specific.h"


#include "dsp/filtering_functions.h"

/**
  @ingroup groupFilters
 */

/**
  @addtogroup BiquadCascadeDF1
  @{
 */

/**
  @brief         Processing function for the Q15 Biquad cascade filter.
  @param[in]     S         points to an instance of the Q15 Biquad cascade structure
  @param[in]     pSrc      points to the block of input data
  @param[out]    pDst      points to the location where the output result is written
  @param[in]     blockSize number of samples to process
  @par           Number of stages
                   <code>S->numStages</code> must be at least 1. With 0 stages the function returns without
                   writing <code>pDst</code> or the state.

  @par           Scaling and Overflow Behavior
                   The function is implemented using a 64-bit internal accumulator.
                   Both coefficients and state variables are represented in 1.15 format and multiplications yield a 2.30 result.
                   The 2.30 intermediate results are accumulated in a 64-bit accumulator in 34.30 format.
                   There is no risk of internal overflow with this approach and the full precision of intermediate multiplications is preserved.
                   The accumulator is then shifted by <code>postShift</code> bits to truncate the result to 1.15 format by discarding the low 16 bits.
                   Finally, the result is saturated to 1.15 format.
  @remark
                   Refer to \ref arm_biquad_cascade_df1_fast_q15() for a faster but less precise implementation of this filter.
 */

#if defined(ARM_MATH_MVEI) && !defined(ARM_MATH_AUTOVECTORIZE)

/*
 * One output: the eight products of a coefficient vector and the input vector, summed in 64 bits.
 * shift is negative, so sqrshrl shifts left and rounds nothing: the top 16 of the 48 saturated bits
 * are the sum shifted right by 15 - postShift, truncated, and saturated to 16 bits.
 */
__STATIC_FORCEINLINE q31_t arm_biquad_df1_q15_out(
    q15x8_t coeffs, q15x8_t in, int shift)
{
    int64_t acc = vmlaldavq(coeffs, in);

    acc = sqrshrl_sat48(acc, shift);
    return (q31_t) ((acc >> 32) & 0xffffffff);
}

/*
 * Four outputs from in = { x[n-2] ... x[n+5] }, y[n-1] and y[n-2]; lanes 6 and 7 of in are replaced
 * by outputs. y[n] and y[n+1] are stored; y[n+2] and y[n+3] are returned in *yn2 and *yn1.
 */
__STATIC_FORCEINLINE void arm_biquad_df1_q15_quad(
    q15x8_t in, q15x8_t coeffs0, q15x8_t coeffs1, q15x8_t coeffs2, q15x8_t coeffs3, int shift,
    q31_t *yn1, q31_t *yn2, q15_t *pOut)
{
    q31_t out;

    in[6] = *yn2;
    in[7] = *yn1;
    out = arm_biquad_df1_q15_out(coeffs0, in, shift);
    pOut[0] = (q15_t) out;

    in[6] = out;
    out = arm_biquad_df1_q15_out(coeffs1, in, shift);
    pOut[1] = (q15_t) out;

    in[7] = out;
    out = arm_biquad_df1_q15_out(coeffs2, in, shift);
    *yn2 = out;

    in[6] = out;
    *yn1 = arm_biquad_df1_q15_out(coeffs3, in, shift);
}

ARM_DSP_ATTRIBUTE void arm_biquad_cascade_df1_q15(
  const arm_biquad_casd_df1_inst_q15 * S,
  const q15_t * pSrc,
        q15_t * pDst,
        uint32_t blockSize)
{
    const q15_t    *pIn = pSrc;
    q15_t          *pOut = pDst;
    uint32_t        sample, stages = S->numStages;
    const int       shift = (15 - S->postShift) - 32;
    q15x8_t         bCoeffs0, bCoeffs1, bCoeffs2, bCoeffs3;
    q15_t          *pState = S->pState;
    q15x8_t         inVec;
    const q15_t    *pCoeffs = S->pCoeffs;
    q31_t           yn1, yn2;
    q15_t           last[8];

    if (S->numStages == 0U)
    {
        return;
    }

    if (blockSize == 0U)
    {
        return;
    }

    do {
        q15_t           a2 = pCoeffs[5];
        q15_t           a1 = pCoeffs[4];

        /*
         * bCoeffs0 { b2  b1  b0   0   0   0  a2  a1 }
         * bCoeffs1 {  0  b2  b1  b0   0   0  a1  a2 }
         * bCoeffs2 {  0   0  b2  b1  b0   0  a2  a1 }
         * bCoeffs3 {  0   0   0  b2  b1  b0  a1  a2 }
         */
        bCoeffs0 = vdupq_n_s16(0);
        bCoeffs0[0] = pCoeffs[3];
        bCoeffs0[1] = pCoeffs[2];
        bCoeffs0[2] = pCoeffs[0];

        uint32_t        carry = 0;
        bCoeffs1 = bCoeffs0;
        bCoeffs1 = vshlcq_s16(bCoeffs1, &carry, 16);

        bCoeffs2 = bCoeffs1;
        bCoeffs2 = vshlcq_s16(bCoeffs2, &carry, 16);

        bCoeffs3 = bCoeffs2;
        bCoeffs3 = vshlcq_s16(bCoeffs3, &carry, 16);

        bCoeffs0[6] = a2;
        bCoeffs0[7] = a1;
        bCoeffs1[7] = a2;
        bCoeffs1[6] = a1;

        bCoeffs2 =
            (q15x8_t)vsetq_lane_s32(vgetq_lane_s32((q31x4_t) bCoeffs0, 3), (q31x4_t) bCoeffs2, 3);
        bCoeffs3 =
            (q15x8_t)vsetq_lane_s32(vgetq_lane_s32((q31x4_t) bCoeffs1, 3), (q31x4_t) bCoeffs3, 3);

        /*
         * inVec { x[n-2]  x[n-1]  x[n] ... x[n+5] }: the history comes from the state and the
         * predicated loads read only samples of this block. Lanes 6 and 7 are replaced by outputs.
         */
        carry = (uint16_t) pState[1] | ((uint32_t) (uint16_t) pState[0] << 16);
        inVec = vldrhq_z_s16(pIn, vctp16q(blockSize));
        inVec = vshlcq_s16(inVec, &carry, 32);

        yn1 = pState[2];
        yn2 = pState[3];

        /*
         * Four outputs per vector. The next vector is loaded before y[n+2] and y[n+3] are stored,
         * because the later stages run in place and it starts at x[n+2]. It is loaded whole while
         * x[n+2] ... x[n+9] are inside the block.
         */
        sample = blockSize;
        if (sample >= 10U)
        {
            uint32_t        quads = (sample - 6U) >> 2U;

            sample -= 4U * quads;
            /* In this loop pIn is at x[n+2], where the next vector starts. */
            pIn += 2;
            do
            {
                arm_biquad_df1_q15_quad(inVec, bCoeffs0, bCoeffs1, bCoeffs2, bCoeffs3, shift,
                                        &yn1, &yn2, pOut);
                inVec = vld1q(pIn);
                pIn += 4;
                pOut[2] = (q15_t) yn2;
                pOut[3] = (q15_t) yn1;
                pOut += 4;
            }
            while (--quads != 0U);
            pIn -= 2;
        }
        while (sample >= 4U)
        {
            arm_biquad_df1_q15_quad(inVec, bCoeffs0, bCoeffs1, bCoeffs2, bCoeffs3, shift,
                                    &yn1, &yn2, pOut);
            pIn += 4;
            sample -= 4U;
            inVec = vldrhq_z_s16(pIn - 2, vctp16q(sample + 2U));
            pOut[2] = (q15_t) yn2;
            pOut[3] = (q15_t) yn1;
            pOut += 4;
        }

        /* One to three more outputs; inVec holds x[n-2], x[n-1] and the remaining samples. */
        if (sample > 0U)
        {
            inVec[6] = yn2;
            inVec[7] = yn1;
            yn2 = yn1;
            yn1 = arm_biquad_df1_q15_out(bCoeffs0, inVec, shift);
            *pOut++ = (q15_t) yn1;

            if (sample > 1U)
            {
                inVec[6] = yn1;
                yn2 = yn1;
                yn1 = arm_biquad_df1_q15_out(bCoeffs1, inVec, shift);
                *pOut++ = (q15_t) yn1;

                if (sample > 2U)
                {
                    inVec[7] = yn1;
                    yn2 = yn1;
                    yn1 = arm_biquad_df1_q15_out(bCoeffs2, inVec, shift);
                    *pOut++ = (q15_t) yn1;
                }
            }
        }

        /* Lanes sample and sample + 1 are the last two inputs (the old x[n-1] when blockSize is 1). */
        vst1q(last, inVec);
        pState[0] = last[sample + 1U];
        pState[1] = last[sample];
        pState[2] = (q15_t) yn1;
        pState[3] = (q15_t) yn2;

        pState += 4;
        pCoeffs += 6;

        /*
         * The first stage goes from the input buffer to the output buffer.
         * Subsequent stages occur in-place in the output buffer
         */
        pIn = pDst;
        pOut = pDst;
    }
    while (--stages);
}
#else
ARM_DSP_ATTRIBUTE void arm_biquad_cascade_df1_q15(
  const arm_biquad_casd_df1_inst_q15 * S,
  const q15_t * pSrc,
        q15_t * pDst,
        uint32_t blockSize)
{


#if defined (ARM_MATH_DSP)

  const q15_t *pIn = pSrc;                             /* Source pointer */
        q15_t *pOut = pDst;                            /* Destination pointer */
        q31_t in;                                      /* Temporary variable to hold input value */
        q31_t out;                                     /* Temporary variable to hold output value */
        q31_t b0;                                      /* Temporary variable to hold bo value */
        q31_t b1, a1;                                  /* Filter coefficients */
        q31_t state_in, state_out;                     /* Filter state variables */
        q31_t acc_l, acc_h;
        q63_t acc;                                     /* Accumulator */
        q15_t *pState = S->pState;                     /* State pointer */
  const q15_t *pCoeffs = S->pCoeffs;                   /* Coefficient pointer */
        int32_t lShift = (15 - (int32_t) S->postShift);       /* Post shift */
        uint32_t sample, stage = (uint32_t) S->numStages;     /* Stage loop counter */
        int32_t uShift = (32 - lShift);

  if (S->numStages == 0U)
  {
    return;
  }

  do
  {
    /* Read the b0 and 0 coefficients using SIMD  */
    b0 = read_q15x2_ia ((q15_t **) &pCoeffs);

    /* Read the b1 and b2 coefficients using SIMD */
    b1 = read_q15x2_ia ((q15_t **) &pCoeffs);

    /* Read the a1 and a2 coefficients using SIMD */
    a1 = read_q15x2_ia ((q15_t **) &pCoeffs);

    /* Read the input state values from the state buffer:  x[n-1], x[n-2] */
    state_in = read_q15x2_ia (&pState);

    /* Read the output state values from the state buffer:  y[n-1], y[n-2] */
    state_out = read_q15x2_da (&pState);

    /* Apply loop unrolling and compute 2 output values simultaneously. */
    /*      The variable acc hold output values that are being computed:
     *
     *    acc =  b0 * x[n] + b1 * x[n-1] + b2 * x[n-2] + a1 * y[n-1] + a2 * y[n-2]
     *    acc =  b0 * x[n] + b1 * x[n-1] + b2 * x[n-2] + a1 * y[n-1] + a2 * y[n-2]
     */
    sample = blockSize >> 1U;

    /* First part of the processing with loop unrolling.  Compute 2 outputs at a time.
     ** a second loop below computes the remaining 1 sample. */
    while (sample > 0U)
    {

      /* Read the input */
      in = read_q15x2_ia ((q15_t **) &pIn);

      /* out =  b0 * x[n] + 0 * 0 */
      out = __SMUAD(b0, in);

      /* acc +=  b1 * x[n-1] +  b2 * x[n-2] + out */
      acc = __SMLALD(b1, state_in, out);
      /* acc +=  a1 * y[n-1] +  a2 * y[n-2] */
      acc = __SMLALD(a1, state_out, acc);

      /* The result is converted from 3.29 to 1.31 if postShift = 1, and then saturation is applied */
      /* Calc lower part of acc */
      acc_l = acc & 0xffffffff;

      /* Calc upper part of acc */
      acc_h = (acc >> 32) & 0xffffffff;

      /* Apply shift for lower part of acc and upper part of acc */
      out = (uint32_t) acc_l >> lShift | acc_h << uShift;

      out = __SSAT(out, 16);

      /* Every time after the output is computed state should be updated. */
      /* The states should be updated as:  */
      /* Xn2 = Xn1 */
      /* Xn1 = Xn  */
      /* Yn2 = Yn1 */
      /* Yn1 = acc */
      /* x[n-N], x[n-N-1] are packed together to make state_in of type q31 */
      /* y[n-N], y[n-N-1] are packed together to make state_out of type q31 */

#ifndef  ARM_MATH_BIG_ENDIAN
      state_in  = __PKHBT(in, state_in, 16);
      state_out = __PKHBT(out, state_out, 16);
#else
      state_in  = __PKHBT(state_in >> 16, (in >> 16), 16);
      state_out = __PKHBT(state_out >> 16, (out), 16);
#endif /* #ifndef  ARM_MATH_BIG_ENDIAN */

      /* out =  b0 * x[n] + 0 * 0 */
      out = __SMUADX(b0, in);
      /* acc +=  b1 * x[n-1] +  b2 * x[n-2] + out */
      acc = __SMLALD(b1, state_in, out);
      /* acc +=  a1 * y[n-1] + a2 * y[n-2] */
      acc = __SMLALD(a1, state_out, acc);

      /* The result is converted from 3.29 to 1.31 if postShift = 1, and then saturation is applied */
      /* Calc lower part of acc */
      acc_l = acc & 0xffffffff;

      /* Calc upper part of acc */
      acc_h = (acc >> 32) & 0xffffffff;

      /* Apply shift for lower part of acc and upper part of acc */
      out = (uint32_t) acc_l >> lShift | acc_h << uShift;

      out = __SSAT(out, 16);

      /* Store the output in the destination buffer. */
#ifndef  ARM_MATH_BIG_ENDIAN
      write_q15x2_ia (&pOut, __PKHBT(state_out, out, 16));
#else
      write_q15x2_ia (&pOut, __PKHBT(out, state_out >> 16, 16));
#endif /* #ifndef  ARM_MATH_BIG_ENDIAN */

      /* Every time after the output is computed state should be updated. */
      /* The states should be updated as:  */
      /* Xn2 = Xn1 */
      /* Xn1 = Xn  */
      /* Yn2 = Yn1 */
      /* Yn1 = acc */
      /* x[n-N], x[n-N-1] are packed together to make state_in of type q31 */
      /* y[n-N], y[n-N-1] are packed together to make state_out of type q31 */
#ifndef  ARM_MATH_BIG_ENDIAN
      state_in  = __PKHBT(in >> 16, state_in, 16);
      state_out = __PKHBT(out, state_out, 16);
#else
      state_in  = __PKHBT(state_in >> 16, in, 16);
      state_out = __PKHBT(state_out >> 16, out, 16);
#endif /* #ifndef  ARM_MATH_BIG_ENDIAN */

      /* Decrement loop counter */
      sample--;
    }

    /* If the blockSize is not a multiple of 2, compute any remaining output samples here.
     ** No loop unrolling is used. */

    if ((blockSize & 0x1U) != 0U)
    {
      /* Read the input */
      in = *pIn++;

      /* out =  b0 * x[n] + 0 * 0 */
#ifndef  ARM_MATH_BIG_ENDIAN
      out = __SMUAD(b0, in);
#else
      out = __SMUADX(b0, in);
#endif /* #ifndef  ARM_MATH_BIG_ENDIAN */

      /* acc =  b1 * x[n-1] + b2 * x[n-2] + out */
      acc = __SMLALD(b1, state_in, out);
      /* acc +=  a1 * y[n-1] + a2 * y[n-2] */
      acc = __SMLALD(a1, state_out, acc);

      /* The result is converted from 3.29 to 1.31 if postShift = 1, and then saturation is applied */
      /* Calc lower part of acc */
      acc_l = acc & 0xffffffff;

      /* Calc upper part of acc */
      acc_h = (acc >> 32) & 0xffffffff;

      /* Apply shift for lower part of acc and upper part of acc */
      out = (uint32_t) acc_l >> lShift | acc_h << uShift;

      out = __SSAT(out, 16);

      /* Store the output in the destination buffer. */
      *pOut++ = (q15_t) out;

      /* Every time after the output is computed state should be updated. */
      /* The states should be updated as:  */
      /* Xn2 = Xn1 */
      /* Xn1 = Xn  */
      /* Yn2 = Yn1 */
      /* Yn1 = acc */
      /* x[n-N], x[n-N-1] are packed together to make state_in of type q31 */
      /* y[n-N], y[n-N-1] are packed together to make state_out of type q31 */
#ifndef  ARM_MATH_BIG_ENDIAN
      state_in = __PKHBT(in, state_in, 16);
      state_out = __PKHBT(out, state_out, 16);
#else
      state_in = __PKHBT(state_in >> 16, in, 16);
      state_out = __PKHBT(state_out >> 16, out, 16);
#endif /* #ifndef  ARM_MATH_BIG_ENDIAN */
    }

    /* The first stage goes from the input wire to the output wire.  */
    /* Subsequent numStages occur in-place in the output wire  */
    pIn = pDst;

    /* Reset the output pointer */
    pOut = pDst;

    /* Store the updated state variables back into the state array */
    write_q15x2_ia (&pState, state_in);
    write_q15x2_ia (&pState, state_out);

    /* Decrement loop counter */
    stage--;

  } while (stage > 0U);

#else

  const q15_t *pIn = pSrc;                             /* Source pointer */
        q15_t *pOut = pDst;                            /* Destination pointer */
        q15_t b0, b1, b2, a1, a2;                      /* Filter coefficients */
        q15_t Xn1, Xn2, Yn1, Yn2;                      /* Filter state variables */
        q15_t Xn;                                      /* temporary input */
        q63_t acc;                                     /* Accumulator */
        int32_t shift = (15 - (int32_t) S->postShift); /* Post shift */
        q15_t *pState = S->pState;                     /* State pointer */
  const q15_t *pCoeffs = S->pCoeffs;                   /* Coefficient pointer */
        uint32_t sample, stage = (uint32_t) S->numStages;     /* Stage loop counter */

  if (S->numStages == 0U)
  {
    return;
  }

  do
  {
    /* Reading the coefficients */
    b0 = *pCoeffs++;
    pCoeffs++;  // skip the 0 coefficient
    b1 = *pCoeffs++;
    b2 = *pCoeffs++;
    a1 = *pCoeffs++;
    a2 = *pCoeffs++;

    /* Reading the state values */
    Xn1 = pState[0];
    Xn2 = pState[1];
    Yn1 = pState[2];
    Yn2 = pState[3];

    /* The variables acc holds the output value that is computed:
     *    acc =  b0 * x[n] + b1 * x[n-1] + b2 * x[n-2] + a1 * y[n-1] + a2 * y[n-2]
     */

    sample = blockSize;

    while (sample > 0U)
    {
      /* Read the input */
      Xn = *pIn++;

      /* acc =  b0 * x[n] + b1 * x[n-1] + b2 * x[n-2] + a1 * y[n-1] + a2 * y[n-2] */
      /* acc =  b0 * x[n] */
      acc = (q31_t) b0 *Xn;

      /* acc +=  b1 * x[n-1] */
      acc += (q31_t) b1 *Xn1;
      /* acc +=  b[2] * x[n-2] */
      acc += (q31_t) b2 *Xn2;
      /* acc +=  a1 * y[n-1] */
      acc += (q31_t) a1 *Yn1;
      /* acc +=  a2 * y[n-2] */
      acc += (q31_t) a2 *Yn2;

      /* The result is converted to 1.31  */
      acc = __SSAT((acc >> shift), 16);

      /* Every time after the output is computed state should be updated. */
      /* The states should be updated as:  */
      /* Xn2 = Xn1 */
      /* Xn1 = Xn  */
      /* Yn2 = Yn1 */
      /* Yn1 = acc */
      Xn2 = Xn1;
      Xn1 = Xn;
      Yn2 = Yn1;
      Yn1 = (q15_t) acc;

      /* Store the output in the destination buffer. */
      *pOut++ = (q15_t) acc;

      /* decrement the loop counter */
      sample--;
    }

    /*  The first stage goes from the input buffer to the output buffer. */
    /*  Subsequent stages occur in-place in the output buffer */
    pIn = pDst;

    /* Reset to destination pointer */
    pOut = pDst;

    /*  Store the updated state variables back into the pState array */
    *pState++ = Xn1;
    *pState++ = Xn2;
    *pState++ = Yn1;
    *pState++ = Yn2;

  } while (--stage);

#endif /* #if defined (ARM_MATH_DSP) */

}
#endif /* defined(ARM_MATH_MVEI) */

/**
  @} end of BiquadCascadeDF1 group
 */
