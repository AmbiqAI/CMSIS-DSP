#include "Test.h"
#include "Pattern.h"

#include "dsp/filtering_functions.h"

class FilterExactQ15:public Client::Suite
    {
        public:
            FilterExactQ15(Testing::testID_t id);
            virtual void setUp(Testing::testID_t,std::vector<Testing::param_t>& params,Client::PatternMgr *mgr);
            virtual void tearDown(Testing::testID_t,Client::PatternMgr *mgr);
        private:
            #include "FilterExactQ15_decl.h"

            Client::Pattern<q15_t> inputs;
            Client::Pattern<q15_t> coefs;
            Client::Pattern<uint32_t> configs;

            Client::LocalPattern<q15_t> output;
            // Reference patterns are not loaded when we are in dump mode
            Client::RefPattern<q15_t> ref;
    };
