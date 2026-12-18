/* Copyright (c) 2026 Ambiq Micro, Inc.
 * SPDX-License-Identifier: Apache-2.0
 */
/* Arm's one-sample loop of arm_cmplx_mag_f32, the reference of
 * cmplx_mag_f32_exact.c; compiled with the kernel's flags. */
#include "arm_math.h"

void cmplx_mag_f32_reference(const float32_t *pSrc, float32_t *pDst, uint32_t numSamples)
{
    while (numSamples > 0U) {
        float32_t real = *pSrc++;
        float32_t imag = *pSrc++;
        arm_sqrt_f32((real * real) + (imag * imag), pDst++);
        numSamples--;
    }
}
