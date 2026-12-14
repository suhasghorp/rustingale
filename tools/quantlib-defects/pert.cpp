#include <ql/quantlib.hpp>
#include <ql/experimental/barrieroption/perturbativebarrieroptionengine.hpp>
#include <iostream>
using namespace QuantLib;
int main(){ std::cout<<std::unitbuf; std::cout.precision(12);
 Date today(8,December,2026); Settings::instance().evaluationDate()=today; DayCounter dc=Actual360();
 for(Real H:{101.,110.}) for(Real K:{95.,101.,108.}) for(Real al:{0.02,0.01,0.005}){
  auto mk=[&](Real r,Real q){return ext::make_shared<BlackScholesMertonProcess>(Handle<Quote>(ext::make_shared<SimpleQuote>(100.)),
   Handle<YieldTermStructure>(ext::make_shared<FlatForward>(today,q,dc)),Handle<YieldTermStructure>(ext::make_shared<FlatForward>(today,r,dc)),
   Handle<BlackVolTermStructure>(ext::make_shared<BlackConstantVol>(today,NullCalendar(),0.2,dc)));};
  auto p=mk(0.03,0.03-al);
  BarrierOption o(Barrier::UpOut,H,0.0,ext::make_shared<PlainVanillaPayoff>(Option::Put,K),ext::make_shared<EuropeanExercise>(today+360));
  o.setPricingEngine(ext::make_shared<AnalyticBarrierEngine>(p)); Real ex=o.NPV();
  Real e[3]; for(int k=0;k<3;k++){o.setPricingEngine(ext::make_shared<PerturbativeBarrierOptionEngine>(p,k,true,k==1?1000:60,20)); e[k]=o.NPV();}
  std::cout<<H<<" "<<K<<" "<<al<<" exact "<<ex<<" err "<<e[0]-ex<<" "<<e[1]-ex<<" "<<e[2]-ex<<" v2 "<<e[2]-e[1]<<std::endl;
 }}
