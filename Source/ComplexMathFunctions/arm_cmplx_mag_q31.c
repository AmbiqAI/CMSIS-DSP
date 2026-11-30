/* ----------------------------------------------------------------------
 * Project:      CMSIS DSP Library
 * Title:        arm_cmplx_mag_q31.c
 * Description:  Q31 complex magnitude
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
  @brief         Q31 complex magnitude.
  @param[in]     pSrc        points to input vector
  @param[out]    pDst        points to output vector
  @param[in]     numSamples  number of samples in each vector

  @par           Scaling and Overflow Behavior
                   The function implements 1.31 by 1.31 multiplications and finally output is converted into 2.30 format.
                   Input down scaling is not required.
 */

#if defined(ARM_MATH_MVEI) && !defined(ARM_MATH_AUTOVECTORIZE)

#include "arm_helium_utils.h"
#include "arm_common_tables.h"

/* (q31_t)(((q63_t)a * b) >> k), 0 < k < 32: bits k..k+31 of the 64-bit product. */
#define MUL_SHR_Q31(a, b, k) \
    vsriq_n_s32(vshlq_n_s32(vmulhq_s32((a), (b)), 32 - (k)), vmulq_s32((a), (b)), (k))

/* One Newton-Raphson step of arm_sqrt_q31. number > 0, so vqdmulhq neither
   saturates nor differs from ((q63_t)number * t) >> 31. */
__STATIC_FORCEINLINE q31x4_t arm_cmplx_mag_q31_nr(q31x4_t number, q31x4_t var1)
{
    q31x4_t temp = MUL_SHR_Q31(var1, var1, 28);
    temp = vqdmulhq_s32(number, temp);
    temp = vsubq_s32(vdupq_n_s32(0x30000000), temp);
    return MUL_SHR_Q31(var1, temp, 29);
}

/* arm_sqrt_q31 on four lanes, bit for bit. */
__STATIC_FORCEINLINE q31x4_t arm_cmplx_mag_q31_sqrt(q31x4_t in)
{
    mve_pred16_t positive = vcmpgtq_n_s32(in, 0);
    q31x4_t signBits = vclsq_s32(in);
    q31x4_t number = vshlq_s32(in, vbicq_n_s32(signBits, 1));
    q31x4_t index = vsubq_n_s32(vshrq_n_s32(number, 26), 8);
    q31x4_t var1 = vldrwq_gather_shifted_offset_z_s32(sqrt_initial_lut_q31, vreinterpretq_u32_s32(index), positive);

    var1 = arm_cmplx_mag_q31_nr(number, var1);
    var1 = arm_cmplx_mag_q31_nr(number, var1);
    var1 = arm_cmplx_mag_q31_nr(number, var1);
    var1 = MUL_SHR_Q31(number, var1, 28);
    var1 = vshlq_s32(var1, vnegq_s32(vshrq_n_s32(signBits, 1)));
    return vpselq_s32(var1, vdupq_n_s32(0), positive);
}

ARM_DSP_ATTRIBUTE void arm_cmplx_mag_q31(
  const q31_t * pSrc,
        q31_t * pDst,
        uint32_t numSamples)
{
    uint32_t  blkCnt;           /* loop counters */

    q31x4x2_t vecSrc;
    q31x4_t sum;

    q31_t real, imag;                              /* Temporary input variables */
    q31_t acc0, acc1;                              /* Accumulators */

    /* Compute 4 complex samples at a time */
    blkCnt = numSamples >> 2;
    while (blkCnt > 0U)
    {
        vecSrc = vld2q(pSrc);

        /* (real * real) >> 33 + (imag * imag) >> 33, as the scalar path */
        sum = vaddq(vshrq(vmulhq(vecSrc.val[0], vecSrc.val[0]), 1),
                    vshrq(vmulhq(vecSrc.val[1], vecSrc.val[1]), 1));

        sum = arm_cmplx_mag_q31_sqrt(sum);

        vst1q(pDst, sum);

        blkCnt--;
        pSrc += 8;
        pDst += 4;
    }

    /*
     * tail
     */
    blkCnt = numSamples & 3;
    while (blkCnt > 0U)
    {
      /* C[0] = sqrt(A[0] * A[0] + A[1] * A[1]) */
  
      real = *pSrc++;
      imag = *pSrc++;
      acc0 = (q31_t) (((q63_t) real * real) >> 33);
      acc1 = (q31_t) (((q63_t) imag * imag) >> 33);
  
      /* store result in 2.30 format in destination buffer. */
      arm_sqrt_q31(acc0 + acc1, pDst++);
  
      /* Decrement loop counter */
      blkCnt--;
    }
}

#undef MUL_SHR_Q31

#else
ARM_DSP_ATTRIBUTE void arm_cmplx_mag_q31(
  const q31_t * pSrc,
        q31_t * pDst,
        uint32_t numSamples)
{
        uint32_t blkCnt;                               /* Loop counter */
        q31_t real, imag;                              /* Temporary input variables */
        q31_t acc0, acc1;                              /* Accumulators */

#if defined (ARM_MATH_LOOPUNROLL)

  /* Loop unrolling: Compute 4 outputs at a time */
  blkCnt = numSamples >> 2U;

  while (blkCnt > 0U)
  {
    /* C[0] = sqrt(A[0] * A[0] + A[1] * A[1]) */

    real = *pSrc++;
    imag = *pSrc++;
    acc0 = (q31_t) (((q63_t) real * real) >> 33);
    acc1 = (q31_t) (((q63_t) imag * imag) >> 33);

    /* store result in 2.30 format in destination buffer. */
    arm_sqrt_q31(acc0 + acc1, pDst++);

    real = *pSrc++;
    imag = *pSrc++;
    acc0 = (q31_t) (((q63_t) real * real) >> 33);
    acc1 = (q31_t) (((q63_t) imag * imag) >> 33);
    arm_sqrt_q31(acc0 + acc1, pDst++);

    real = *pSrc++;
    imag = *pSrc++;
    acc0 = (q31_t) (((q63_t) real * real) >> 33);
    acc1 = (q31_t) (((q63_t) imag * imag) >> 33);
    arm_sqrt_q31(acc0 + acc1, pDst++);

    real = *pSrc++;
    imag = *pSrc++;
    acc0 = (q31_t) (((q63_t) real * real) >> 33);
    acc1 = (q31_t) (((q63_t) imag * imag) >> 33);
    arm_sqrt_q31(acc0 + acc1, pDst++);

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

    real = *pSrc++;
    imag = *pSrc++;
    acc0 = (q31_t) (((q63_t) real * real) >> 33);
    acc1 = (q31_t) (((q63_t) imag * imag) >> 33);

    /* store result in 2.30 format in destination buffer. */
    arm_sqrt_q31(acc0 + acc1, pDst++);

    /* Decrement loop counter */
    blkCnt--;
  }

}
#endif /* defined(ARM_MATH_MVEI) */

/**
  @} end of cmplx_mag group
 */
