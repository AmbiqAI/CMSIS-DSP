#include "Test.h"
#include "Pattern.h"

#include "dsp/filtering_functions.h"

class LatticeFilters:public Client::Suite
    {
        public:
            LatticeFilters(Testing::testID_t id);
            virtual void setUp(Testing::testID_t,std::vector<Testing::param_t>& params,Client::PatternMgr *mgr);
            virtual void tearDown(Testing::testID_t,Client::PatternMgr *mgr);
        private:
            #include "LatticeFilters_decl.h"

            Client::Pattern<uint32_t> configs;
            Client::Pattern<float32_t> inputsFirF32;
            Client::Pattern<float32_t> inputsIirF32;
            Client::Pattern<float32_t> coefsF32;
            Client::Pattern<float32_t> ladderF32;
            Client::Pattern<float32_t> refsFirF32;
            Client::Pattern<float32_t> refsIirF32;
            Client::Pattern<q15_t> inputsFirQ15;
            Client::Pattern<q15_t> inputsIirQ15;
            Client::Pattern<q15_t> coefsQ15;
            Client::Pattern<q15_t> ladderQ15;
            Client::Pattern<q15_t> refsFirQ15;
            Client::Pattern<q15_t> refsIirQ15;
            Client::Pattern<q31_t> inputsFirQ31;
            Client::Pattern<q31_t> inputsIirQ31;
            Client::Pattern<q31_t> coefsQ31;
            Client::Pattern<q31_t> ladderQ31;
            Client::Pattern<q31_t> refsFirQ31;
            Client::Pattern<q31_t> refsIirQ31;

            Client::LocalPattern<float32_t> outputF32;
            Client::LocalPattern<q15_t> outputQ15;
            Client::LocalPattern<q31_t> outputQ31;
    };
