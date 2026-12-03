#ifndef MFCC_INIT_F32_H
#define MFCC_INIT_F32_H

#include "Test.h"
#include "Pattern.h"
#include "dsp/transform_functions.h"

class MFCCInitF32 : public Client::Suite
{
public:
    MFCCInitF32(Testing::testID_t id);
    virtual void setUp(Testing::testID_t, std::vector<Testing::param_t> &params, Client::PatternMgr *mgr);
    virtual void tearDown(Testing::testID_t, Client::PatternMgr *) {}

private:
    #include "MFCCInitF32_decl.h"
    Client::Pattern<float32_t> inputs;
};

#endif
