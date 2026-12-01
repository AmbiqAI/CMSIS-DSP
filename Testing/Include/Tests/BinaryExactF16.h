#include "Test.h"
#include "Pattern.h"

#include "dsp/matrix_functions_f16.h"

class BinaryExactF16:public Client::Suite
    {
        public:
            BinaryExactF16(Testing::testID_t id);
            virtual void setUp(Testing::testID_t,std::vector<Testing::param_t>& params,Client::PatternMgr *mgr);
            virtual void tearDown(Testing::testID_t,Client::PatternMgr *mgr);
        private:
            #include "BinaryExactF16_decl.h"

            Client::Pattern<float16_t> inputsA;
            Client::Pattern<float16_t> inputsB;
            Client::Pattern<uint32_t> configs;

            Client::LocalPattern<float16_t> output;
            // Reference patterns are not loaded when we are in dump mode
            Client::RefPattern<float16_t> ref;
    };
