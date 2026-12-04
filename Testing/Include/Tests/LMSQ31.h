#include "Test.h"
#include "Pattern.h"
#include "dsp/filtering_functions.h"

class LMSQ31 : public Client::Suite {
public:
    LMSQ31(Testing::testID_t id);
    void setUp(Testing::testID_t, std::vector<Testing::param_t>&, Client::PatternMgr *);
    void tearDown(Testing::testID_t, Client::PatternMgr *);
private:
    #include "LMSQ31_decl.h"
    Client::Pattern<q31_t> inputs, desired, coefs, refs, normrefs, zero;
    Client::Pattern<uint32_t> configs;
    Client::LocalPattern<q31_t> output;
};
