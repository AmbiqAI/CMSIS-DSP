#include "Test.h"
#include "Pattern.h"

#include "dsp/filtering_functions.h"

class FilterExactQ31:public Client::Suite
    {
        public:
            FilterExactQ31(Testing::testID_t id);
            virtual void setUp(Testing::testID_t,std::vector<Testing::param_t>& params,Client::PatternMgr *mgr);
            virtual void tearDown(Testing::testID_t,Client::PatternMgr *mgr);
        private:
            #include "FilterExactQ31_decl.h"

            Client::Pattern<q31_t> inputs;
            Client::Pattern<q31_t> coefs;
            Client::Pattern<uint32_t> configs;

            Client::LocalPattern<q31_t> output;
            // Reference patterns are not loaded when we are in dump mode
            Client::RefPattern<q31_t> ref;
    };
