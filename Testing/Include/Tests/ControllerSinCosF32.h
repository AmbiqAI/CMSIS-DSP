#include "Test.h"
#include "Pattern.h"
#include "dsp/controller_functions.h"

class ControllerSinCosF32:public Client::Suite
{
    public:
        ControllerSinCosF32(Testing::testID_t id);
        virtual void setUp(Testing::testID_t, std::vector<Testing::param_t>&, Client::PatternMgr *);
        virtual void tearDown(Testing::testID_t, Client::PatternMgr *);
    private:
        #include "ControllerSinCosF32_decl.h"
        Client::Pattern<float32_t> inputs;
        // Loaded in dump mode too, for checking and sizing the interleaved output.
        Client::Pattern<float64_t> ref;
        Client::LocalPattern<float32_t> output;
};
