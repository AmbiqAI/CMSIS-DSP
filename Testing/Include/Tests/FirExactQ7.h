#include "Test.h"
#include "Pattern.h"

#include "dsp/filtering_functions.h"

class FirExactQ7:public Client::Suite
    {
        public:
            FirExactQ7(Testing::testID_t id);
            virtual void setUp(Testing::testID_t,std::vector<Testing::param_t>& params,Client::PatternMgr *mgr);
            virtual void tearDown(Testing::testID_t,Client::PatternMgr *mgr);
        private:
            #include "FirExactQ7_decl.h"

            Client::Pattern<q7_t> inputs;
            Client::Pattern<q7_t> coefs;
            Client::Pattern<uint32_t> configs;

            Client::LocalPattern<q7_t> output;
            // Reference patterns are not loaded when we are in dump mode
            Client::RefPattern<q7_t> ref;
    };
