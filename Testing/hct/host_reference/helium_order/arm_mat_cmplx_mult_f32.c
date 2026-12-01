/* arm_mat_cmplx_mult_f32 as its Helium path sums it, in plain C, for the host reference built with
   CMSISDSP_HOST_REFERENCE_ORDER=helium (see ../CMakeLists.txt).

   Helium holds two complex partial sums per output element: the terms of A's even columns in one, those of
   its odd columns in the other. A term a*b is added in two fused steps, VCMLA #0 (a.re*b.re, a.re*b.im) and
   VCMLA #90 (-a.im*b.im, a.im*b.re), and the element is the sum of the two partial sums. The 2x2, 3x3 and
   4x4 kernels start each partial sum with VCMUL, a rounded product, where the general one fuses onto +0.
   1x1 is scalar code there, as in the plain C path, which sums every term in column order.

   With an odd number of columns in A the last vector holds one term, and its other lanes of A and B are
   loaded as zeros: the odd partial sum takes +0 * +0, which turns a -0 into +0. */
#if !defined(CMSISDSP_HOST_REFERENCE_ORDER_HELIUM)
#error "this file is part of the helium-order host reference only"
#endif

#include <math.h>

#include "dsp/matrix_functions.h"

/* The plain C kernel, which ../CMakeLists.txt compiles under this name. */
extern arm_status arm_mat_cmplx_mult_f32_source_order(const arm_matrix_instance_f32 *pSrcA,
                                                      const arm_matrix_instance_f32 *pSrcB,
                                                      arm_matrix_instance_f32 *pDst);

arm_status arm_mat_cmplx_mult_f32(const arm_matrix_instance_f32 *pSrcA, const arm_matrix_instance_f32 *pSrcB,
                                  arm_matrix_instance_f32 *pDst)
{
    const uint32_t numRowsA = pSrcA->numRows;
    const uint32_t numColsA = pSrcA->numCols;
    const uint32_t numColsB = pSrcB->numCols;
    const float32_t *pA = pSrcA->pData;
    const float32_t *pB = pSrcB->pData;
    float32_t *pOut = pDst->pData;
    const int square = (numRowsA == numColsB) && (numColsB == numColsA);
    const int startsWithProduct = square && (numRowsA <= 4U);
    uint32_t i, j, k;

    if (square && (numRowsA == 1U)) {
        return arm_mat_cmplx_mult_f32_source_order(pSrcA, pSrcB, pDst);
    }
    for (i = 0U; i < numRowsA; i++) {
        for (j = 0U; j < numColsB; j++) {
            float32_t re[2] = {0.0f, 0.0f};
            float32_t im[2] = {0.0f, 0.0f};

            for (k = 0U; k < numColsA; k++) {
                const float32_t a = pA[2U * (i * numColsA + k)];
                const float32_t b = pA[2U * (i * numColsA + k) + 1U];
                const float32_t c = pB[2U * (k * numColsB + j)];
                const float32_t d = pB[2U * (k * numColsB + j) + 1U];
                const uint32_t lane = k & 1U;

                if (startsWithProduct && (k < 2U)) {
                    re[lane] = a * c;
                    im[lane] = a * d;
                } else {
                    re[lane] = fmaf(a, c, re[lane]);
                    im[lane] = fmaf(a, d, im[lane]);
                }
                re[lane] = fmaf(-b, d, re[lane]);
                im[lane] = fmaf(b, c, im[lane]);
            }
            if ((numColsA & 1U) != 0U) {
                re[1] = fmaf(0.0f, 0.0f, re[1]);
                im[1] = fmaf(0.0f, 0.0f, im[1]);
            }
            pOut[2U * (i * numColsB + j)] = re[0] + re[1];
            pOut[2U * (i * numColsB + j) + 1U] = im[0] + im[1];
        }
    }
    return ARM_MATH_SUCCESS;
}
