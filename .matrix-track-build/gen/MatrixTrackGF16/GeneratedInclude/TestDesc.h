#include "Test.h"
#include "Pattern.h"
#include "MatrixTrackGF16.h"
class MatrixTests : public Client::Group
{
   public:
     MatrixTests(Testing::testID_t id):Client::Group(id)
 ,MatrixTrackGF16Var(4)

     { 
        this->addContainer(NULL);this->addContainer(NULL);this->addContainer(NULL);this->addContainer(&MatrixTrackGF16Var);

     }
    private:
        MatrixTrackGF16 MatrixTrackGF16Var;

};
class DSPTests : public Client::Group
{
   public:
     DSPTests(Testing::testID_t id):Client::Group(id)
 ,MatrixTestsVar(12)

     { 
        this->addContainer(NULL);this->addContainer(NULL);this->addContainer(NULL);this->addContainer(NULL);this->addContainer(NULL);this->addContainer(NULL);this->addContainer(NULL);this->addContainer(NULL);this->addContainer(NULL);this->addContainer(NULL);this->addContainer(NULL);this->addContainer(&MatrixTestsVar);
this->addContainer(NULL);
     }
    private:
        MatrixTests MatrixTestsVar;

};
class Root : public Client::Group
{
   public:
     Root(Testing::testID_t id):Client::Group(id)
 ,DSPTestsVar(1)

     { 
        this->addContainer(&DSPTestsVar);

     }
    private:
        DSPTests DSPTestsVar;

};
