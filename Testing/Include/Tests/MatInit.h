#include "Test.h"
#include "Pattern.h"

#include "dsp/matrix_functions.h"

class MatInit:public Client::Suite
    {
        public:
            MatInit(Testing::testID_t id);
            virtual void setUp(Testing::testID_t,std::vector<Testing::param_t>& params,Client::PatternMgr *mgr);
            virtual void tearDown(Testing::testID_t,Client::PatternMgr *mgr);
        private:
            #include "MatInit_decl.h"
    };
