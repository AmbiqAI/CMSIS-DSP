/* ----------------------------------------------------------------------
 * Project:      CMSIS DSP Library
 * Title:        arm_mse_q31.c
 * Description:  Mean square error between two Q31 vectors
 *
 * $Date:        04 April 2022
 * $Revision:    V1.10.0
 *
 * Target Processor: Cortex-M and Cortex-A cores
 * -------------------------------------------------------------------- */

/*
 * Copyright (C) 2010-2022 ARM Limited or its affiliates. All rights reserved.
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


#include "dsp/statistics_functions.h"

/**
  @ingroup groupStats
 */


/**
  @addtogroup MSE
  @{
 */

/**
  @brief         Mean square error between two Q31 vectors.
  @param[in]     pSrcA       points to the first input vector
  @param[in]     pSrcB       points to the second input vector
  @param[in]     blockSize  number of samples in input vector
  @param[out]    pResult    mean square error
 */
#if defined(ARM_MATH_MVEI) && !defined(ARM_MATH_AUTOVECTORIZE)
ARM_DSP_ATTRIBUTE void arm_mse_q31(
  const q31_t * pSrcA,
  const q31_t * pSrcB,
        uint32_t blockSize,
        q31_t * pResult)
{
    uint32_t  blkCnt;
    uint32_t  remaining = blockSize;
    q31x4_t   vecSrcA, vecSrcB, vecDiff, vecHigh;
    uint32x4_t vecLow;
    q63_t     sum = 0LL;
    uint64_t  low = 0ULL;

    /*
     * Each square is truncated by 14 bits, as in the scalar variant.
     * With d = dh * 2^14 + dl (dl in [0, 2^14)):
     * (d * d) >> 14 = d * dh + dh * dl + ((dl * dl) >> 14), all exact.
     */
    blkCnt = (blockSize >> 2U) + ((blockSize & 3U) != 0U);
    while (blkCnt > 0U)
    {
        mve_pred16_t p0 = vctp32q(remaining);
        vecSrcA = vld1q_z(pSrcA, p0);
        vecSrcB = vld1q_z(pSrcB, p0);

        vecDiff = vqsubq(vshrq(vecSrcA, 1), vshrq(vecSrcB, 1));

        vecLow = vandq(vreinterpretq_u32_s32(vecDiff), vdupq_n_u32(0x3FFFU));
        vecHigh = vshrq(vecDiff, 14);

        sum = vmlaldavaq(sum, vecDiff, vecHigh);
        sum = vmlaldavaq(sum, vecHigh, vreinterpretq_s32_u32(vecLow));
        low = vaddlvaq(low, vshrq(vmulq(vecLow, vecLow), 14));

        remaining -= 4U;
        blkCnt--;
        pSrcA += 4;
        pSrcB += 4;
    }

    sum += (q63_t) low;
    *pResult = (q31_t) ((sum / blockSize)>>15);
}
#else
ARM_DSP_ATTRIBUTE void arm_mse_q31(
  const q31_t * pSrcA,
  const q31_t * pSrcB,
        uint32_t blockSize,
        q31_t * pResult)
{
        uint32_t blkCnt;                               /* Loop counter */
        q63_t sum = 0;                                 /* Temporary result storage */

        q31_t inA32,inB32;                                    /* Temporary variable to store packed input value */

#if defined (ARM_MATH_LOOPUNROLL)

  /* Loop unrolling: Compute 4 outputs at a time */
  blkCnt = blockSize >> 2U;

  while (blkCnt > 0U)
  {
    inA32 = *pSrcA++ >> 1;
    inB32 = *pSrcB++ >> 1;
    inA32 = __QSUB(inA32, inB32);
    sum += ((q63_t) inA32 * inA32) >> 14U;

    inA32 = *pSrcA++ >> 1;
    inB32 = *pSrcB++ >> 1;
    inA32 = __QSUB(inA32, inB32);
    sum += ((q63_t) inA32 * inA32) >> 14U;

    inA32 = *pSrcA++ >> 1;
    inB32 = *pSrcB++ >> 1;
    inA32 = __QSUB(inA32, inB32);
    sum += ((q63_t) inA32 * inA32) >> 14U;

    inA32 = *pSrcA++ >> 1;
    inB32 = *pSrcB++ >> 1;
    inA32 = __QSUB(inA32, inB32);
    sum += ((q63_t) inA32 * inA32) >> 14U;


    /* Decrement loop counter */
    blkCnt--;
  }

  /* Loop unrolling: Compute remaining outputs */
  blkCnt = blockSize % 0x4U;

#else

  /* Initialize blkCnt with number of samples */
  blkCnt = blockSize;

#endif /* #if defined (ARM_MATH_LOOPUNROLL) */

  while (blkCnt > 0U)
  {
    inA32 = *pSrcA++ >> 1;
    inB32 = *pSrcB++ >> 1;
    inA32 = __QSUB(inA32, inB32);
    sum += ((q63_t) inA32 * inA32) >> 14U;

    /* Decrement loop counter */
    blkCnt--;
  }

  /* Store result in q31 format */
  *pResult = (q31_t) ((sum / blockSize)>>15);
}
#endif /* defined(ARM_MATH_MVEI) */

/**
  @} end of MSE group
 */
