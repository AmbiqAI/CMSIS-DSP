#include "Test.h"
#include "Pattern.h"
#include "dsp/controller_functions.h"

class ControllerPIDQ31:public Client::Suite
    {
        public:
            ControllerPIDQ31(Testing::testID_t id);
            virtual void setUp(Testing::testID_t,std::vector<Testing::param_t>& params,Client::PatternMgr *mgr);
            virtual void tearDown(Testing::testID_t,Client::PatternMgr *mgr);
        private:
            #include "ControllerPIDQ31_decl.h"
            Client::Pattern<q31_t> gains;
            Client::Pattern<q31_t> inputs;
            Client::Pattern<uint32_t> configs;
            Client::LocalPattern<q31_t> output;
            // Loaded in dump mode too: the output is sized from it
            Client::Pattern<q31_t> ref;
    };
