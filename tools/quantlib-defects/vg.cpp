#include <ql/quantlib.hpp>
#include <ql/experimental/variancegamma/all.hpp>
#include <ql/experimental/varianceoption/all.hpp>
#include <iostream>
#include <iomanip>
#include <functional>
using namespace QuantLib;
void p(const char*n,std::function<Real()> f){std::cout<<n<<" ";try{std::cout<<std::setprecision(15)<<f()<<"\n";}catch(std::exception&e){std::cout<<"ERR "<<e.what()<<"\n";}}
int main(){
 Date today(15,May,2025);Settings::instance().evaluationDate()=today;DayCounter dc=Actual360();
 auto flat=[&](Real r){return Handle<YieldTermStructure>(ext::make_shared<FlatForward>(today,r,dc));};
 auto vg=[&](Real s,Real q,Real r,Real sig,Real nu,Real th,Option::Type ty,Real k,int days){
  auto pr=ext::make_shared<VarianceGammaProcess>(Handle<Quote>(ext::make_shared<SimpleQuote>(s)),flat(q),flat(r),sig,nu,th);
  VanillaOption o(ext::make_shared<PlainVanillaPayoff>(ty,k),ext::make_shared<EuropeanExercise>(today+days));
  std::cout<<s<<" "<<q<<" "<<r<<" "<<sig<<" nu="<<nu<<" "<<th<<" "<<ty<<" K="<<k<<" d="<<days<<"\n";
  p(" an",[&]{o.setPricingEngine(ext::make_shared<VarianceGammaEngine>(pr));return o.NPV();});
  p(" an1e-9",[&]{o.setPricingEngine(ext::make_shared<VarianceGammaEngine>(pr,1e-9));return o.NPV();});
  p(" fft",[&]{o.setPricingEngine(ext::make_shared<FFTVarianceGammaEngine>(pr));return o.NPV();});
 };
 vg(6000,0,.05,.2,.05,-.5,Option::Call,6000,360);
 vg(6000,.02,.05,.15,.01,-.5,Option::Put,5550,360);
 vg(100,.02,.05,.2,.3,-.1,Option::Call,110,180);
 vg(100,.02,.05,.2,.3,-.1,Option::Put,90,180);
 vg(100,0,.05,.12,.2,-.14,Option::Call,98,9);
 vg(100,0,.05,.12,.2,-.14,Option::Put,98,9);
 vg(100,.02,.05,.2,.002,-.1,Option::Call,100,360);
 vg(100,.02,.05,.2,.001,-.1,Option::Call,100,360);
 vg(1,.02,.05,.2,.3,-.1,Option::Call,1.1,180);
 vg(5,.02,.05,.2,.3,-.1,Option::Call,5.5,180);
 auto bs=[&](Real s,Real k){auto pr=ext::make_shared<BlackScholesMertonProcess>(Handle<Quote>(ext::make_shared<SimpleQuote>(s)),flat(.02),flat(.05),Handle<BlackVolTermStructure>(ext::make_shared<BlackConstantVol>(today,NullCalendar(),.3,dc)));
  VanillaOption o(ext::make_shared<PlainVanillaPayoff>(Option::Call,k),ext::make_shared<EuropeanExercise>(today+180));
  std::cout<<"BS "<<s<<" "<<k<<"\n";
  p(" fft",[&]{o.setPricingEngine(ext::make_shared<FFTVanillaEngine>(pr));return o.NPV();});
  p(" an",[&]{o.setPricingEngine(ext::make_shared<AnalyticEuropeanEngine>(pr));return o.NPV();});};
 bs(100,110);bs(5,5.5);bs(2,2.2);bs(1,1.1);bs(1,.9);
 { auto pr=ext::make_shared<BlackScholesMertonProcess>(Handle<Quote>(ext::make_shared<SimpleQuote>(100.)),flat(.02),flat(.05),Handle<BlackVolTermStructure>(ext::make_shared<BlackConstantVol>(today,NullCalendar(),.3,dc)));
  VanillaOption o(ext::make_shared<CashOrNothingPayoff>(Option::Call,100.,10.),ext::make_shared<EuropeanExercise>(today+180));
  p("digital fft",[&]{o.setPricingEngine(ext::make_shared<FFTVanillaEngine>(pr));return o.NPV();});
  p("digital an",[&]{o.setPricingEngine(ext::make_shared<AnalyticEuropeanEngine>(pr));return o.NPV();});}
 auto vo=[&](Real v0,Real ka,Real th,Real sg,Real r,ext::shared_ptr<Payoff> pay,int d){
  auto pr=ext::make_shared<HestonProcess>(flat(r),Handle<YieldTermStructure>(),Handle<Quote>(ext::make_shared<SimpleQuote>(1.)),v0,ka,th,sg,-.5);
  VarianceOption o(pay,10.,today,today+d);o.setPricingEngine(ext::make_shared<IntegralHestonVarianceOptionEngine>(pr));
  std::cout<<"VO "<<v0<<" "<<ka<<" "<<th<<" "<<sg<<" "<<r<<" "<<pay->description()<<" "<<d<<"\n";
  p(" v",[&]{return o.NPV();});};
 auto C=[](Real k){return ext::make_shared<PlainVanillaPayoff>(Option::Call,k);};auto P=[](Real k){return ext::make_shared<PlainVanillaPayoff>(Option::Put,k);};
 vo(2,2,.01,.1,0,C(.05),540);vo(1.5,2,.01,.1,0,P(.7),360);vo(1.5,2,.01,.1,0,C(.7),360);
 vo(.09,1.5,.06,.4,.03,C(.07),360);vo(.09,1.5,.06,.4,.03,P(.07),360);
 vo(1.5,2,.2,.5,.03,C(.7),360);vo(1.5,2,.2,.5,.03,P(.7),360);
 vo(1.5,2,.2,.5,.03,ext::make_shared<CashOrNothingPayoff>(Option::Call,.7,1.),360);
 vo(1.5,2,.01,.5,.03,C(.7),360);
}
