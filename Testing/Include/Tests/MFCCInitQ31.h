#ifndef MFCC_INIT_Q31_H
#define MFCC_INIT_Q31_H

#include "Test.h"
#include "Pattern.h"
#include "dsp/transform_functions.h"

class MFCCInitQ31 : public Client::Suite
{
public:
    MFCCInitQ31(Testing::testID_t id);
    virtual void setUp(Testing::testID_t, std::vector<Testing::param_t> &params, Client::PatternMgr *mgr);
    virtual void tearDown(Testing::testID_t, Client::PatternMgr *) {}

private:
    #include "MFCCInitQ31_decl.h"
    Client::Pattern<q31_t> inputs;
};

#endif
