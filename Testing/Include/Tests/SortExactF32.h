#include "Test.h"
#include "Pattern.h"

#include "dsp/support_functions.h"

class SortExactF32:public Client::Suite
    {
        public:
            SortExactF32(Testing::testID_t id);
            virtual void setUp(Testing::testID_t,std::vector<Testing::param_t>& params,Client::PatternMgr *mgr);
            virtual void tearDown(Testing::testID_t,Client::PatternMgr *mgr);
        private:
            #include "SortExactF32_decl.h"

            typedef void (*SortCall)(uint32_t dir, float32_t *src, float32_t *dst, uint32_t n);
            void sortCases(SortCall sort, bool keepsInput);

            Client::Pattern<float32_t> inputs;
            Client::Pattern<uint32_t> configs;

            Client::LocalPattern<float32_t> output;
            // Reference patterns are not loaded when we are in dump mode
            Client::RefPattern<float32_t> ref;
    };
