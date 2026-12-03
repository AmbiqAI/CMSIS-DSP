#include "dsp/matrix_functions_f16.h"
#include <stdio.h>

int main(void)
{
    float16_t a[16] = {3, 4}, r[16] = {0}, q[16] = {0};
    float16_t tau[16] = {0, 1}, t1[16] = {0}, t2[16] = {0};
    arm_matrix_instance_f16 A = {2, 1, a}, R = {2, 1, r}, Q = {2, 2, q};
    arm_status status = arm_mat_qr_f16(&A, 0, &R, &Q, tau, t1, t2);
    printf("status=%d tau=%g q=[%g,%g;%g,%g]\n", status, (double)tau[0],
           (double)q[0], (double)q[1], (double)q[2], (double)q[3]);
    return 0;
}
