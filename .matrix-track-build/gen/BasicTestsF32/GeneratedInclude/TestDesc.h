#include "Test.h"
#include "Pattern.h"
#include "BasicTestsF32.h"
class BasicTests : public Client::Group
{
   public:
     BasicTests(Testing::testID_t id):Client::Group(id)
 ,BasicTestsF32Var(2)

     { 
        this->addContainer(NULL);this->addContainer(&BasicTestsF32Var);
this->addContainer(NULL);this->addContainer(NULL);this->addContainer(NULL);
     }
    private:
        BasicTestsF32 BasicTestsF32Var;

};
class DSPTests : public Client::Group
{
   public:
     DSPTests(Testing::testID_t id):Client::Group(id)
 ,BasicTestsVar(7)

     { 
        this->addContainer(NULL);this->addContainer(NULL);this->addContainer(NULL);this->addContainer(NULL);this->addContainer(NULL);this->addContainer(NULL);this->addContainer(&BasicTestsVar);
this->addContainer(NULL);this->addContainer(NULL);this->addContainer(NULL);this->addContainer(NULL);this->addContainer(NULL);this->addContainer(NULL);this->addContainer(NULL);this->addContainer(NULL);this->addContainer(NULL);
     }
    private:
        BasicTests BasicTestsVar;

};
class Root : public Client::Group
{
   public:
     Root(Testing::testID_t id):Client::Group(id)
 ,DSPTestsVar(1)

     { 
        this->addContainer(&DSPTestsVar);
this->addContainer(NULL);
     }
    private:
        DSPTests DSPTestsVar;

};
