#include "Test.h"
#include "Pattern.h"
#include "dsp/controller_functions.h"

class ControllerPIDQ15:public Client::Suite
    {
        public:
            ControllerPIDQ15(Testing::testID_t id);
            virtual void setUp(Testing::testID_t,std::vector<Testing::param_t>& params,Client::PatternMgr *mgr);
            virtual void tearDown(Testing::testID_t,Client::PatternMgr *mgr);
        private:
            #include "ControllerPIDQ15_decl.h"
            Client::Pattern<q15_t> gains;
            Client::Pattern<q15_t> inputs;
            Client::Pattern<uint32_t> configs;
            Client::LocalPattern<q15_t> output;
            // Loaded in dump mode too: the output is sized from it
            Client::Pattern<q15_t> ref;
    };
