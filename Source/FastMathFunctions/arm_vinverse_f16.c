/* ----------------------------------------------------------------------
 * Project:      CMSIS DSP Library
 * Title:        arm_vinverse_f16.c
 * Description:  Fast vectorized inverse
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


#include "dsp/fast_math_functions_f16.h"

#if defined(ARM_FLOAT16_SUPPORTED)

#include "arm_common_tables.h"

#include "arm_vec_math_f16.h"

/* Bits of the smallest normal float16, 2^-14, and of 2^14. */
#define VINVERSE_F16_MIN_NORMAL 0x0400
#define VINVERSE_F16_TWO_POW_14 0x7400
/* Bits of 1.0 and the exponent field. */
#define VINVERSE_F16_ONE 0x3C00
#define VINVERSE_F16_EXPONENT 0x7C00

ARM_DSP_ATTRIBUTE void arm_vinverse_f16(
  const float16_t * pSrc,
        float16_t * pDst,
        uint32_t blockSize)
{
   uint32_t blkCnt; 

#if defined(ARM_MATH_MVE_FLOAT16) && !defined(ARM_MATH_AUTOVECTORIZE)

   f16x8_t src;
   f16x8_t dst;
   q15x8_t mag;
   q15x8_t scale;
   mve_pred16_t extreme;

   blkCnt = blockSize >> 3;

   while (blkCnt > 0U)
   {
      src = vld1q(pSrc);
      /* Zeros, subnormals, magnitudes from 2^14 (a subnormal or zero reciprocal), infinities and NaN take the
         plain C expression, which the iteration does not reproduce there. */
      mag = vandq((q15x8_t)src, vdupq_n_s16(0x7FFF));
      extreme = vcmpltq_n_s16(mag, VINVERSE_F16_MIN_NORMAL) | vcmpgeq_n_s16(mag, VINVERSE_F16_TWO_POW_14);
      if (extreme != 0U)
      {
         for (uint32_t i = 0; i < 8U; i++)
         {
            pDst[i] = 1.0f16 / (_Float16)pSrc[i];
         }
      }
      else
      {
         /* A linear estimate of 1/m for the significand m in [1, 2), two Newton steps and one residual step
            give the correctly rounded reciprocal, except for a significand of all ones, whose reciprocal lies
            just above a tie the residual step rounds to the even power of two. */
         scale = vsubq(vdupq_n_s16(VINVERSE_F16_ONE), vandq(mag, vdupq_n_s16(VINVERSE_F16_EXPONENT)));
         dst = (f16x8_t)vaddq(mag, scale);
         dst = vfmsq(vdupq_n_f16(1.41176471f16), vdupq_n_f16(0.47058824f16), dst);
         dst = (f16x8_t)vaddq((q15x8_t)dst, scale);
         dst = vmulq(dst, vfmsq(vdupq_n_f16(2.0f16), (f16x8_t)mag, dst));
         dst = vmulq(dst, vfmsq(vdupq_n_f16(2.0f16), (f16x8_t)mag, dst));
         dst = vfmaq(dst, dst, vfmsq(vdupq_n_f16(1.0f16), (f16x8_t)mag, dst));
         dst = (f16x8_t)vaddq_m_n_s16((q15x8_t)dst, (q15x8_t)dst, 1,
                                      vcmpeqq_n_s16(vandq(mag, vdupq_n_s16(0x03FF)), 0x03FF));
         dst = (f16x8_t)vorrq((q15x8_t)dst, vandq((q15x8_t)src, vdupq_n_s16((int16_t)0x8000)));
         vst1q(pDst, dst);
      }

      pSrc += 8;
      pDst += 8;
      /* Decrement loop counter */
      blkCnt--;
   }

   blkCnt = blockSize & 7;
#else
   blkCnt = blockSize;
#endif

   while (blkCnt > 0U)
   {
      
      *pDst++ = 1.0f16 / (_Float16)*pSrc++;
  
      /* Decrement loop counter */
      blkCnt--;
   }
}

#endif /* #if defined(ARM_FLOAT16_SUPPORTED) */ 

