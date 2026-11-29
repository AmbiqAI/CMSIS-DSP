/* Copyright (c) 2026 Ambiq Micro, Inc.
 * SPDX-License-Identifier: Apache-2.0
 */
/* Links arm_std_f64, whose result is a call to sqrt(), against CMSISDSP alone. */
#include "dsp/statistics_functions.h"

int main(void)
{
    static const float64_t values[3] = {1.0, 2.0, 4.0};
    float64_t result = 0.0;
    arm_std_f64(values, 3, &result);
    return result > 0.0 ? 0 : 1;
}
