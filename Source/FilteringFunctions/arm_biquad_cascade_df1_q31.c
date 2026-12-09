/* ----------------------------------------------------------------------
 * Project:      CMSIS DSP Library
 * Title:        arm_biquad_cascade_df1_q31.c
 * Description:  Processing function for the Q31 Biquad cascade filter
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
  @brief         Processing function for the Q31 Biquad cascade filter.
  @param[in]     S         points to an instance of the Q31 Biquad cascade structure
  @param[in]     pSrc      points to the block of input data
  @param[out]    pDst      points to the block of output data
  @param[in]     blockSize  number of samples to process
  @par           Number of stages
                   <code>S->numStages</code> must be at least 1. With 0 stages the function returns without
                   writing <code>pDst</code> or the state.

  @par           Scaling and Overflow Behavior
                   The function is implemented using an internal 64-bit accumulator.
                   The accumulator has a 2.62 format and maintains full precision of the intermediate multiplication results but provides only a single guard bit.
                   Thus, if the accumulator result overflows it wraps around rather than clip.
                   In order to avoid overflows completely the input signal must be scaled down by 2 bits and lie in the range [-0.25 +0.25).
                   After all 5 multiply-accumulates are performed, the 2.62 accumulator is shifted by <code>postShift</code> bits and the result truncated to
                   1.31 format by discarding the low 32 bits.
  @remark
                   Refer to \ref arm_biquad_cascade_df1_fast_q31() for a faster but less precise implementation of this filter.
 */
#if defined(ARM_MATH_MVEI) && !defined(ARM_MATH_AUTOVECTORIZE)

/*
 * Two outputs from in = { x[n-2], x[n-1], x[n], x[n+1] } and st = { 0, 0, y[n-2], y[n-1] };
 * returns { 0, 0, y[n], y[n+1] }.
 */
__STATIC_FORCEINLINE q31x4_t arm_biquad_df1_q31_pair(
    q31x4_t in, q31x4_t st, q31x4_t b0Coeffs, q31x4_t b1Coeffs, q31x4_t a0Coeffs, q31x4_t a1Coeffs, int shift,
    q31_t *y)
{
    int64_t acc;

    acc = vmlaldavaq(vmlaldavq(b0Coeffs, in), a0Coeffs, st);
    y[0] = (q31_t) (lsll((uint64_t) acc, shift) >> 32);
    st = vsetq_lane_s32(y[0], st, 2);
    acc = vmlaldavaq(vmlaldavq(b1Coeffs, in), a1Coeffs, st);
    y[1] = (q31_t) (lsll((uint64_t) acc, shift) >> 32);
    return vsetq_lane_s32(y[1], st, 3);
}

ARM_DSP_ATTRIBUTE void arm_biquad_cascade_df1_q31(
  const arm_biquad_casd_df1_inst_q31 * S,
  const q31_t * pSrc,
        q31_t * pDst,
        uint32_t blockSize)
{
    const q31_t    *pIn = pSrc;
    q31_t          *pOut = pDst;
    uint32_t        stages = S->numStages;
    int             shift = S->postShift + 1;
    q31x4_t         b0Coeffs, b1Coeffs, a0Coeffs, a1Coeffs;
    q31x4_t         stateVec, inVec;
    q31_t          *pState = S->pState;
    const q31_t    *pCoeffs = S->pCoeffs;
    const uint32_t  pairs = blockSize >> 1U;
    int64_t         acc;
    q31_t           out;
    q31_t           y[2];

    if (S->numStages == 0U)
    {
        return;
    }

    if (blockSize == 0U)
    {
        return;
    }

    do {
        /*
         * b0Coeffs { b2  b1  b0  0  }
         * b1Coeffs { 0   b2  b1  b0 }
         * a0Coeffs { 0   0   a2  a1 }
         * a1Coeffs { 0   0   a1  a2 }
         */
        b0Coeffs = vdupq_n_s32(0);
        a0Coeffs = vdupq_n_s32(0);

        b0Coeffs[0] = pCoeffs[2];       // b2
        b0Coeffs[1] = pCoeffs[1];       // b1
        b0Coeffs[2] = pCoeffs[0];       // b0

        b1Coeffs = b0Coeffs;
        uint32_t        zero = 0;
        b1Coeffs = vshlcq_s32(b1Coeffs, &zero, 32);

        a0Coeffs[2] = pCoeffs[4];
        a0Coeffs[3] = pCoeffs[3];
        a1Coeffs = vrev64q_s32(a0Coeffs);

        stateVec = vdupq_n_s32(0);
        stateVec[2] = pState[3];
        stateVec[3] = pState[2];

        inVec = vdupq_n_s32(0);
        inVec[0] = pState[1];
        inVec[1] = pState[0];
        inVec[2] = pIn[0];

        if (pairs == 0U)
        {
            acc = vmlaldavaq(vmlaldavq(b0Coeffs, inVec), a0Coeffs, stateVec);
            out = (q31_t) (lsll((uint64_t) acc, shift) >> 32);
            *pOut = out;

            pState[1] = pState[0];
            pState[0] = vgetq_lane_s32(inVec, 2);
            pState[3] = pState[2];
            pState[2] = out;
        }
        else
        {
            inVec[3] = pIn[1];
            stateVec = arm_biquad_df1_q31_pair(inVec, stateVec, b0Coeffs, b1Coeffs, a0Coeffs, a1Coeffs, shift, y);

            /* Each vector is loaded before the previous pair is stored: the later stages run in place. */
            uint32_t        sample = (pairs - 1U) >> 1U;
            while (sample > 0U)
            {
                inVec = vld1q(pIn);
                pIn += 2;
                *pOut++ = y[0];
                *pOut++ = y[1];
                stateVec = arm_biquad_df1_q31_pair(inVec, stateVec, b0Coeffs, b1Coeffs, a0Coeffs, a1Coeffs, shift, y);

                inVec = vld1q(pIn);
                pIn += 2;
                *pOut++ = y[0];
                *pOut++ = y[1];
                stateVec = arm_biquad_df1_q31_pair(inVec, stateVec, b0Coeffs, b1Coeffs, a0Coeffs, a1Coeffs, shift, y);

                sample--;
            }
            if (((pairs - 1U) & 1U) != 0U)
            {
                inVec = vld1q(pIn);
                pIn += 2;
                *pOut++ = y[0];
                *pOut++ = y[1];
                stateVec = arm_biquad_df1_q31_pair(inVec, stateVec, b0Coeffs, b1Coeffs, a0Coeffs, a1Coeffs, shift, y);
            }

            if ((blockSize & 1U) != 0U)
            {
                /* { x[n-3], x[n-2], x[n-1] }: the fourth lane is past the input and its coefficient is 0. */
                inVec = vldrwq_z_s32(pIn, vctp32q(3U));
                *pOut++ = y[0];
                *pOut++ = y[1];

                acc = vmlaldavaq(vmlaldavq(b0Coeffs, inVec), a0Coeffs, stateVec);
                out = (q31_t) (lsll((uint64_t) acc, shift) >> 32);
                *pOut = out;

                pState[0] = vgetq_lane_s32(inVec, 2);
                pState[1] = vgetq_lane_s32(inVec, 1);
                pState[2] = out;
                pState[3] = vgetq_lane_s32(stateVec, 3);
            }
            else
            {
                *pOut++ = y[0];
                *pOut = y[1];

                pState[0] = vgetq_lane_s32(inVec, 3);
                pState[1] = vgetq_lane_s32(inVec, 2);
                pState[2] = vgetq_lane_s32(stateVec, 3);
                pState[3] = vgetq_lane_s32(stateVec, 2);
            }
        }

        pCoeffs += 5;
        pState += 4;

        /*  The first stage goes from the input buffer to the output buffer. */
        /*  Subsequent stages occur in-place in the output buffer */
        pIn = pDst;
        pOut = pDst;
    }
    while (--stages);
}
#else
ARM_DSP_ATTRIBUTE void arm_biquad_cascade_df1_q31(
  const arm_biquad_casd_df1_inst_q31 * S,
  const q31_t * pSrc,
        q31_t * pDst,
        uint32_t blockSize)
{
  const q31_t *pIn = pSrc;                             /* Source pointer */
        q31_t *pOut = pDst;                            /* Destination pointer */
        q31_t *pState = S->pState;                     /* pState pointer */
  const q31_t *pCoeffs = S->pCoeffs;                   /* Coefficient pointer */
        q63_t acc;                                     /* Accumulator */
        q31_t b0, b1, b2, a1, a2;                      /* Filter coefficients */
        q31_t Xn1, Xn2, Yn1, Yn2;                      /* Filter pState variables */
        q31_t Xn;                                      /* Temporary input */
        uint32_t uShift = ((uint32_t) S->postShift + 1U);
        uint32_t lShift = 32U - uShift;                /* Shift to be applied to the output */
        uint32_t sample, stage = S->numStages;         /* Loop counters */

#if defined (ARM_MATH_LOOPUNROLL)
        q31_t acc_l, acc_h;                            /* temporary output variables */
#endif

  if (S->numStages == 0U)
  {
    return;
  }

  do
  {
    /* Reading the coefficients */
    b0 = *pCoeffs++;
    b1 = *pCoeffs++;
    b2 = *pCoeffs++;
    a1 = *pCoeffs++;
    a2 = *pCoeffs++;

    /* Reading the pState values */
    Xn1 = pState[0];
    Xn2 = pState[1];
    Yn1 = pState[2];
    Yn2 = pState[3];

#if defined (ARM_MATH_LOOPUNROLL)

    /* Apply loop unrolling and compute 4 output values simultaneously. */
    /* Variable acc hold output values that are being computed:
     *
     * acc =  b0 * x[n] + b1 * x[n-1] + b2 * x[n-2] + a1 * y[n-1] + a2 * y[n-2]
     */

    /* Loop unrolling: Compute 4 outputs at a time */
    sample = blockSize >> 2U;

    while (sample > 0U)
    {
      /* Read the first input */
      Xn = *pIn++;

      /* acc =  b0 * x[n] + b1 * x[n-1] + b2 * x[n-2] + a1 * y[n-1] + a2 * y[n-2] */
      acc = ((q63_t) b0 * Xn) + ((q63_t) b1 * Xn1) + ((q63_t) b2 * Xn2) + ((q63_t) a1 * Yn1) + ((q63_t) a2 * Yn2);

      /* The result is converted to 1.31 , Yn2 variable is reused */
      acc_l = (acc      ) & 0xffffffff; /* Calc lower part of acc */
      acc_h = (acc >> 32) & 0xffffffff; /* Calc upper part of acc */

      /* Apply shift for lower part of acc and upper part of acc */
      Yn2 = (uint32_t) acc_l >> lShift | acc_h << uShift;

      /* Store output in destination buffer. */
      *pOut++ = Yn2;

      /* Read the second input */
      Xn2 = *pIn++;

      /* acc =  b0 * x[n] + b1 * x[n-1] + b2 * x[n-2] + a1 * y[n-1] + a2 * y[n-2] */
      acc = ((q63_t) b0 * Xn2) + ((q63_t) b1 * Xn) + ((q63_t) b2 * Xn1) + ((q63_t) a1 * Yn2) + ((q63_t) a2 * Yn1);

      /* The result is converted to 1.31, Yn1 variable is reused  */
      acc_l = (acc      ) & 0xffffffff; /* Calc lower part of acc */
      acc_h = (acc >> 32) & 0xffffffff; /* Calc upper part of acc */

      /* Apply shift for lower part of acc and upper part of acc */
      Yn1 = (uint32_t) acc_l >> lShift | acc_h << uShift;

      /* Store output in destination buffer. */
      *pOut++ = Yn1;

      /* Read the third input */
      Xn1 = *pIn++;

      /* acc =  b0 * x[n] + b1 * x[n-1] + b2 * x[n-2] + a1 * y[n-1] + a2 * y[n-2] */
      acc = ((q63_t) b0 * Xn1) + ((q63_t) b1 * Xn2) + ((q63_t) b2 * Xn) + ((q63_t) a1 * Yn1) + ((q63_t) a2 * Yn2);

      /* The result is converted to 1.31, Yn2 variable is reused  */
      acc_l = (acc      ) & 0xffffffff; /* Calc lower part of acc */
      acc_h = (acc >> 32) & 0xffffffff; /* Calc upper part of acc */

      /* Apply shift for lower part of acc and upper part of acc */
      Yn2 = (uint32_t) acc_l >> lShift | acc_h << uShift;

      /* Store output in destination buffer. */
      *pOut++ = Yn2;

      /* Read the forth input */
      Xn = *pIn++;

      /* acc =  b0 * x[n] + b1 * x[n-1] + b2 * x[n-2] + a1 * y[n-1] + a2 * y[n-2] */
      acc = ((q63_t) b0 * Xn) + ((q63_t) b1 * Xn1) + ((q63_t) b2 * Xn2) + ((q63_t) a1 * Yn2) + ((q63_t) a2 * Yn1);

      /* The result is converted to 1.31, Yn1 variable is reused  */
      acc_l = (acc      ) & 0xffffffff; /* Calc lower part of acc */
      acc_h = (acc >> 32) & 0xffffffff; /* Calc upper part of acc */

      /* Apply shift for lower part of acc and upper part of acc */
      Yn1 = (uint32_t) acc_l >> lShift | acc_h << uShift;

      /* Store output in destination buffer. */
      *pOut++ = Yn1;

      /* Every time after the output is computed state should be updated. */
      /* The states should be updated as: */
      /* Xn2 = Xn1 */
      /* Xn1 = Xn  */
      /* Yn2 = Yn1 */
      /* Yn1 = acc */
      Xn2 = Xn1;
      Xn1 = Xn;

      /* decrement loop counter */
      sample--;
    }

    /* Loop unrolling: Compute remaining outputs */
    sample = blockSize & 0x3U;

#else

    /* Initialize blkCnt with number of samples */
    sample = blockSize;

#endif /* #if defined (ARM_MATH_LOOPUNROLL) */

    while (sample > 0U)
    {
      /* Read the input */
      Xn = *pIn++;

      /* acc =  b0 * x[n] + b1 * x[n-1] + b2 * x[n-2] + a1 * y[n-1] + a2 * y[n-2] */
      acc = ((q63_t) b0 * Xn) + ((q63_t) b1 * Xn1) + ((q63_t) b2 * Xn2) + ((q63_t) a1 * Yn1) + ((q63_t) a2 * Yn2);

      /* The result is converted to 1.31  */
      acc = acc >> lShift;

      /* Store output in destination buffer. */
      *pOut++ = (q31_t) acc;

      /* Every time after the output is computed state should be updated. */
      /* The states should be updated as: */
      /* Xn2 = Xn1 */
      /* Xn1 = Xn  */
      /* Yn2 = Yn1 */
      /* Yn1 = acc */
      Xn2 = Xn1;
      Xn1 = Xn;
      Yn2 = Yn1;
      Yn1 = (q31_t) acc;

      /* decrement loop counter */
      sample--;
    }

    /* Store the updated state variables back into the pState array */
    *pState++ = Xn1;
    *pState++ = Xn2;
    *pState++ = Yn1;
    *pState++ = Yn2;

    /* The first stage goes from the input buffer to the output buffer. */
    /* Subsequent numStages occur in-place in the output buffer */
    pIn = pDst;

    /* Reset output pointer */
    pOut = pDst;

    /* decrement loop counter */
    stage--;

  } while (stage > 0U);

}
#endif /* defined(ARM_MATH_MVEI) */

/**
  @} end of BiquadCascadeDF1 group
 */
