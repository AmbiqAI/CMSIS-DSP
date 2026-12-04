#include "Test.h"
#include "Pattern.h"

#include "dsp/bayes_functions.h"
#include "dsp/support_functions.h"

class TrackGSupportBayesF32 : public Client::Suite
{
public:
    TrackGSupportBayesF32(Testing::testID_t id);
    virtual void setUp(Testing::testID_t, std::vector<Testing::param_t> &params, Client::PatternMgr *mgr);
    virtual void tearDown(Testing::testID_t, Client::PatternMgr *mgr);

private:
    #include "TrackGSupportBayesF32_decl.h"

    Client::Pattern<float32_t> inputs;
    Client::Pattern<float32_t> weights;
    Client::Pattern<int16_t> sizes;
    Client::Pattern<float32_t> copyRef;
    Client::Pattern<float32_t> fillRef;
    Client::Pattern<float64_t> convertRef;
    Client::Pattern<float64_t> averageRef;
    Client::Pattern<float32_t> bayesParams;
    Client::Pattern<float64_t> bayesRef;
    Client::Pattern<int16_t> predictRef;

    Client::LocalPattern<float32_t> copyOutput;
    Client::LocalPattern<float32_t> fillOutput;
    Client::LocalPattern<float64_t> convertOutput;
    Client::LocalPattern<float32_t> averageOutput;
    Client::LocalPattern<float32_t> bayesOutput;
    Client::LocalPattern<float32_t> bayesTemp;
    Client::LocalPattern<int16_t> predictOutput;
};
