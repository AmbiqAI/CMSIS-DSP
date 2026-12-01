/* arm_mat_vec_mult_f32 as its Helium path sums it, in plain C, for the host reference built with
   CMSISDSP_HOST_REFERENCE_ORDER=helium (see ../CMakeLists.txt).

   Helium keeps four partial sums per row: lane j takes columns j, j + 4, j + 8, ..., each product fused into
   the lane (VFMA). A last partial vector is loaded with its unused lanes zeroed, so those lanes take
   +0 * +0. The row's result is ((lane0 + lane1) + lane2) + lane3. The plain C path sums the columns in order. */
#if !defined(CMSISDSP_HOST_REFERENCE_ORDER_HELIUM)
#error "this file is part of the helium-order host reference only"
#endif

#include <math.h>

#include "dsp/matrix_functions.h"

void arm_mat_vec_mult_f32(const arm_matrix_instance_f32 *pSrcMat, const float32_t *pVec, float32_t *pDst)
{
    const uint32_t numRows = pSrcMat->numRows;
    const uint32_t numCols = pSrcMat->numCols;
    const float32_t *pRow = pSrcMat->pData;
    uint32_t row, col;

    for (row = 0U; row < numRows; row++) {
        float32_t lane[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        for (col = 0U; col < numCols; col++) {
            lane[col & 3U] = fmaf(pVec[col], pRow[col], lane[col & 3U]);
        }
        if ((numCols & 3U) != 0U) {
            for (col = numCols & 3U; col < 4U; col++) {
                lane[col] = fmaf(0.0f, 0.0f, lane[col]);
            }
        }
        pDst[row] = ((lane[0] + lane[1]) + lane[2]) + lane[3];
        pRow += numCols;
    }
}
