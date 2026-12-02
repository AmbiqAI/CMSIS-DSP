#include "Test.h"
#include "Pattern.h"
#include "dsp/controller_functions.h"

class ControllerSinCosQ31:public Client::Suite
{
    public:
        ControllerSinCosQ31(Testing::testID_t id);
        virtual void setUp(Testing::testID_t, std::vector<Testing::param_t>&, Client::PatternMgr *);
        virtual void tearDown(Testing::testID_t, Client::PatternMgr *);
    private:
        #include "ControllerSinCosQ31_decl.h"
        Client::Pattern<q31_t> inputs;
        // Both references must be loaded in dump mode too.
        Client::Pattern<q31_t> exact;
        Client::Pattern<float64_t> ref;
        Client::LocalPattern<q31_t> output;
};
