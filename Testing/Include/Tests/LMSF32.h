#include "Test.h"
#include "Pattern.h"
#include "dsp/filtering_functions.h"

class LMSF32 : public Client::Suite {
public:
    LMSF32(Testing::testID_t id);
    void setUp(Testing::testID_t, std::vector<Testing::param_t>&, Client::PatternMgr *);
    void tearDown(Testing::testID_t, Client::PatternMgr *);
private:
    #include "LMSF32_decl.h"
    Client::Pattern<float32_t> inputs, desired, coefs, refs, normrefs, zero;
    Client::Pattern<uint32_t> configs;
    Client::LocalPattern<float32_t> output;
};
