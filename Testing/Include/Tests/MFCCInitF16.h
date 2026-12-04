#ifndef MFCC_INIT_F16_H
#define MFCC_INIT_F16_H

#include "Test.h"
#include "Pattern.h"
#include "dsp/transform_functions_f16.h"

class MFCCInitF16 : public Client::Suite
{
public:
    MFCCInitF16(Testing::testID_t id);
    virtual void setUp(Testing::testID_t, std::vector<Testing::param_t> &params, Client::PatternMgr *mgr);
    virtual void tearDown(Testing::testID_t, Client::PatternMgr *) {}

private:
    #include "MFCCInitF16_decl.h"
    Client::Pattern<float16_t> inputs;
};

#endif
