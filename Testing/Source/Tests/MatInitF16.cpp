#include "MatInitF16.h"
#include <stdio.h>
#include "Error.h"
#include "MatInitCheck.h"

    void MatInitF16::test_mat_init_f16()
    {
        MatInitCheck::check<arm_matrix_instance_f16, float16_t>(arm_mat_init_f16);
    }

    void MatInitF16::setUp(Testing::testID_t id,std::vector<Testing::param_t>& params,Client::PatternMgr *mgr)
    {
        (void)id;
        (void)params;
        (void)mgr;
    }

    void MatInitF16::tearDown(Testing::testID_t id,Client::PatternMgr *mgr)
    {
        (void)id;
        (void)mgr;
    }
