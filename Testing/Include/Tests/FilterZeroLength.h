#include "Test.h"
#include "Pattern.h"

#include "dsp/filtering_functions.h"

class FilterZeroLength:public Client::Suite
    {
        public:
            FilterZeroLength(Testing::testID_t id);
            virtual void setUp(Testing::testID_t,std::vector<Testing::param_t>& params,Client::PatternMgr *mgr);
            virtual void tearDown(Testing::testID_t,Client::PatternMgr *mgr);
        private:
            #include "FilterZeroLength_decl.h"
    };
