#ifndef MFCC_INIT_Q15_H
#define MFCC_INIT_Q15_H

#include "Test.h"
#include "Pattern.h"
#include "dsp/transform_functions.h"

class MFCCInitQ15 : public Client::Suite
{
public:
    MFCCInitQ15(Testing::testID_t id);
    virtual void setUp(Testing::testID_t, std::vector<Testing::param_t> &params, Client::PatternMgr *mgr);
    virtual void tearDown(Testing::testID_t, Client::PatternMgr *) {}

private:
    #include "MFCCInitQ15_decl.h"
    Client::Pattern<q15_t> inputs;
};

#endif
