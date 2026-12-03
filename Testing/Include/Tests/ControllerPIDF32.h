#include "Test.h"
#include "Pattern.h"
#include "dsp/controller_functions.h"

class ControllerPIDF32:public Client::Suite
    {
        public:
            ControllerPIDF32(Testing::testID_t id);
            virtual void setUp(Testing::testID_t,std::vector<Testing::param_t>& params,Client::PatternMgr *mgr);
            virtual void tearDown(Testing::testID_t,Client::PatternMgr *mgr);
        private:
            #include "ControllerPIDF32_decl.h"
            Client::Pattern<float32_t> gains;
            Client::Pattern<float32_t> inputs;
            Client::Pattern<uint32_t> configs;
            Client::LocalPattern<float32_t> output;
            // Loaded in dump mode too: the output is sized from it
            Client::Pattern<float32_t> ref;
    };
