#include "Test.h"
#include "Pattern.h"

#include "dsp/svm_functions_f16.h"

class SVMExactF16:public Client::Suite
    {
        public:
            SVMExactF16(Testing::testID_t id);
            virtual void setUp(Testing::testID_t,std::vector<Testing::param_t>& params,Client::PatternMgr *mgr);
            virtual void tearDown(Testing::testID_t,Client::PatternMgr *mgr);
        private:
            #include "SVMExactF16_decl.h"

            struct Call
            {
                uint32_t count, dim;
                int32_t degree;
                float16_t intercept, coef0, gamma;
                const float16_t *dual, *sv, *in;
            };
            typedef void (*Predict)(const Call &call, int32_t *result);
            void cases(Predict predict);

            Client::Pattern<float16_t> inputs;
            Client::Pattern<int16_t> configs;

            Client::LocalPattern<int32_t> output;
            // Reference patterns are not loaded when we are in dump mode
            Client::RefPattern<int32_t> ref;
    };
