#include "Test.h"
#include "Pattern.h"

#include "dsp/transform_functions.h"

class TransformRFFTFixedQ31:public Client::Suite
    {
        public:
            TransformRFFTFixedQ31(Testing::testID_t id);
            virtual void setUp(Testing::testID_t,std::vector<Testing::param_t>& params,Client::PatternMgr *mgr);
            virtual void tearDown(Testing::testID_t,Client::PatternMgr *mgr);
        private:
            #include "TransformRFFTFixedQ31_decl.h"

#if !defined(ARM_MATH_NEON)
            arm_status (*fixedInit)(arm_rfft_instance_q31 *S, uint32_t n, uint32_t ifft, uint32_t bitrev);
#endif

            Client::Pattern<q31_t> inputs;
            Client::Pattern<uint32_t> configs;

            Client::LocalPattern<q31_t> output;
            // Loaded in dump mode too: each row is checked against it and the output is sized from it
            Client::Pattern<q31_t> ref;
    };
