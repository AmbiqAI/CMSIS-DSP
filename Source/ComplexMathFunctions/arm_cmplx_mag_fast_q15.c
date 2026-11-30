/* ----------------------------------------------------------------------
 * Project:      CMSIS DSP Library
 * Title:        arm_cmplx_mag_fast_q15.c
 * Description:  Q15 complex magnitude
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


#include "dsp/complex_math_functions.h"

/**
  @ingroup groupCmplxMath
 */

/**
  @addtogroup cmplx_mag
  @{
 */

/**
  @brief         Q15 complex magnitude.
  @param[in]     pSrc        points to input vector
  @param[out]    pDst        points to output vector
  @param[in]     numSamples  number of samples in each vector

  @par           Scaling and Overflow Behavior
                   The function implements 1.15 by 1.15 multiplications and finally output is converted into 2.14 format.
                   Fast functions are less accurate. This function will tend to clamp to 0
                   the too small values. So sqrt(x*x) = x will not always be true.
 */
#if defined(ARM_MATH_MVEI) && !defined(ARM_MATH_AUTOVECTORIZE)

#include "arm_helium_utils.h"

/* One Newton step of arm_sqrt_q15 per lane. For every input in [1, 32767],
   var1 stays in [4090, 8192] and number in [8192, 32767], so each product
   shift is one high-half multiply: var1 << 2 fits u16, (number * temp) >> 15
   is VQDMULH without saturation, and 2 * (0x3000 - temp) fits u16. No value
   wraps, as none of the scalar q15_t assignments do. */
__STATIC_FORCEINLINE q15x8_t cmplx_mag_fast_q15_newton(q15x8_t var1, q15x8_t number,
                                                       q15x8_t minus2)
{
    const uint16x8_t var1x4 = vreinterpretq_u16_s16(vshlq_n_s16(var1, 2));
    const uint16x8_t square = vmulhq(var1x4, var1x4);
    const q15x8_t temp = vqdmulhq(number, vreinterpretq_s16_u16(square));
    const uint16x8_t twice = vreinterpretq_u16_s16(vmlasq(temp, minus2, 0x6000));

    return vreinterpretq_s16_u16(vmulhq(var1x4, twice));
}

/* arm_sqrt_q15 per lane for inputs in [0, 32767]: the same normalisation,
   seed, three Newton steps and truncations. An input of 0 normalises to
   number 0, whose final product is 0 whatever the seed; the mask keeps its
   table index (-4) in range. */
__STATIC_INLINE q15x8_t cmplx_mag_fast_q15_vsqrt(q15x8_t in)
{
    const q15x8_t minus2 = vdupq_n_s16(-2);
    const q15x8_t halfShift = vshrq(vclsq(in), 1);
    const q15x8_t number = vshlq(in, vaddq(halfShift, halfShift));
    const q15x8_t index = vandq(vsubq_n_s16(vshrq(number, 11), 0x2000 >> 11),
                                vdupq_n_s16(15));
    q15x8_t var1 = vldrhq_gather_shifted_offset_s16(sqrt_initial_lut_q15, (uint16x8_t) index);

    var1 = cmplx_mag_fast_q15_newton(var1, number, minus2);
    var1 = cmplx_mag_fast_q15_newton(var1, number, minus2);
    var1 = cmplx_mag_fast_q15_newton(var1, number, minus2);

    /* (number * var1) >> 12 reaches 32767, so take the full products */
    var1 = vshrntq(vshrnbq(var1, vmullbq_int(number, var1), 12),
                   vmulltq_int(number, var1), 12);
    return vshlq(var1, vnegq(halfShift));
}

ARM_DSP_ATTRIBUTE void arm_cmplx_mag_fast_q15(
  const q15_t * pSrc,
        q15_t * pDst,
        uint32_t numSamples)
{

    int32_t blockSize = numSamples;  /* loop counters */
    uint32_t  blkCnt;           /* loop counters */
    q15x8x2_t vecSrc;
    q31x4_t sumEven, sumOdd;
    q15x8_t sum;
    q31_t in;
    q31_t acc0;

    blkCnt = blockSize >> 3;
    while (blkCnt > 0U)
    {
        /* (re^2 + im^2) >> 17 in full precision, as arm_cmplx_mag_squared_q15 */
        vecSrc = vld2q(pSrc);  
        pSrc += 16;
        sumEven = vhaddq(vmullbq_int(vecSrc.val[0], vecSrc.val[0]),
                         vmullbq_int(vecSrc.val[1], vecSrc.val[1]));
        sumOdd = vhaddq(vmulltq_int(vecSrc.val[0], vecSrc.val[0]),
                        vmulltq_int(vecSrc.val[1], vecSrc.val[1]));
        sum = vshrnbq(vecSrc.val[0], sumEven, 16);
        sum = vshrntq(sum, sumOdd, 16);

        sum = cmplx_mag_fast_q15_vsqrt(sum);

        vst1q(pDst, sum); 
        pDst += 8;
        /*
         * Decrement the blockSize loop counter
         */
        blkCnt--;
    }

    /*
     * tail
     */
    blkCnt = blockSize & 7;

    while (blkCnt > 0U)
    {
      /* C[0] = sqrt(A[0] * A[0] + A[1] * A[1]) */
  
      in = read_q15x2_ia ((q15_t **) &pSrc);
      acc0 = __SMUAD(in, in);
  
      /* store result in 2.14 format in destination buffer. */
      arm_sqrt_q15((q15_t) ((uint32_t) acc0 >> 17), pDst++);
  
  
      /* Decrement loop counter */
      blkCnt--;
    }
}

#else
ARM_DSP_ATTRIBUTE void arm_cmplx_mag_fast_q15(
  const q15_t * pSrc,
        q15_t * pDst,
        uint32_t numSamples)
{
        uint32_t blkCnt;                               /* Loop counter */

#if defined (ARM_MATH_DSP)
        q31_t in;
        q31_t acc0;                                    /* Accumulators */
#else
       q15_t real, imag;                              /* Temporary input variables */
       q31_t acc0, acc1;                              /* Accumulators */
#endif

#if defined (ARM_MATH_LOOPUNROLL)

  /* Loop unrolling: Compute 4 outputs at a time */
  blkCnt = numSamples >> 2U;

  while (blkCnt > 0U)
  {
    /* C[0] = sqrt(A[0] * A[0] + A[1] * A[1]) */

#if defined (ARM_MATH_DSP)
    in = read_q15x2_ia (&pSrc);
    acc0 = __SMUAD(in, in);
    /* store result in 2.14 format in destination buffer. */
    arm_sqrt_q15((q15_t) ((uint32_t) acc0 >> 17), pDst++);

    in = read_q15x2_ia (&pSrc);
    acc0 = __SMUAD(in, in);
    arm_sqrt_q15((q15_t) ((uint32_t) acc0 >> 17), pDst++);

    in = read_q15x2_ia (&pSrc);
    acc0 = __SMUAD(in, in);
    arm_sqrt_q15((q15_t) ((uint32_t) acc0 >> 17), pDst++);

    in = read_q15x2_ia (&pSrc);
    acc0 = __SMUAD(in, in);
    arm_sqrt_q15((q15_t) ((uint32_t) acc0 >> 17), pDst++);
#else
    real = *pSrc++;
    imag = *pSrc++;
    acc0 = ((q31_t) real * real);
    acc1 = ((q31_t) imag * imag);

    /* store result in 2.14 format in destination buffer. */
    arm_sqrt_q15((q15_t) (((q63_t) acc0 + acc1) >> 17), pDst++);

    real = *pSrc++;
    imag = *pSrc++;
    acc0 = ((q31_t) real * real);
    acc1 = ((q31_t) imag * imag);
    arm_sqrt_q15((q15_t) (((q63_t) acc0 + acc1) >> 17), pDst++);

    real = *pSrc++;
    imag = *pSrc++;
    acc0 = ((q31_t) real * real);
    acc1 = ((q31_t) imag * imag);
    arm_sqrt_q15((q15_t) (((q63_t) acc0 + acc1) >> 17), pDst++);

    real = *pSrc++;
    imag = *pSrc++;
    acc0 = ((q31_t) real * real);
    acc1 = ((q31_t) imag * imag);
    arm_sqrt_q15((q15_t) (((q63_t) acc0 + acc1) >> 17), pDst++);
#endif /* #if defined (ARM_MATH_DSP) */

    /* Decrement loop counter */
    blkCnt--;
  }

  /* Loop unrolling: Compute remaining outputs */
  blkCnt = numSamples % 0x4U;

#else

  /* Initialize blkCnt with number of samples */
  blkCnt = numSamples;

#endif /* #if defined (ARM_MATH_LOOPUNROLL) */

  while (blkCnt > 0U)
  {
    /* C[0] = sqrt(A[0] * A[0] + A[1] * A[1]) */

#if defined (ARM_MATH_DSP)
    in = read_q15x2_ia (&pSrc);
    /* the sum reaches 2^31 at (-32768, -32768), which __SMUAD wraps to
       INT32_MIN: shift it unsigned */
    acc0 = __SMUAD(in, in);

    /* store result in 2.14 format in destination buffer. */
    arm_sqrt_q15((q15_t) ((uint32_t) acc0 >> 17), pDst++);
#else
    real = *pSrc++;
    imag = *pSrc++;
    acc0 = ((q31_t) real * real);
    acc1 = ((q31_t) imag * imag);

    /* store result in 2.14 format in destination buffer. */
    arm_sqrt_q15((q15_t) (((q63_t) acc0 + acc1) >> 17), pDst++);
#endif

    /* Decrement loop counter */
    blkCnt--;
  }

}
#endif /* defined(ARM_MATH_MVEI) */

/**
  @} end of cmplx_mag group
 */
