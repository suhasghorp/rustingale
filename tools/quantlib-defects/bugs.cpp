#include <ql/quantlib.hpp>
#include <ql/experimental/all.hpp>
#include <iostream>
using namespace QuantLib;
template<class F> void pr(const char*n,F f){ std::cout<<n<<": "; try{std::cout<<f();}catch(std::exception&e){std::cout<<"throws: "<<e.what();} std::cout<<"\n";}
int main(){ std::cout.precision(10);
 Date d(15,May,2025); Settings::instance().evaluationDate()=d; Actual365Fixed dc;
 auto fl=[&](Real r){return Handle<YieldTermStructure>(ext::make_shared<FlatForward>(d,r,dc));};
 auto vol=[&](Real v){return Handle<BlackVolTermStructure>(ext::make_shared<BlackConstantVol>(d,NullCalendar(),v,dc));};
 auto P=[&](Real s,Real q,Real r,Real v){return ext::make_shared<BlackScholesMertonProcess>(Handle<Quote>(ext::make_shared<SimpleQuote>(s)),fl(q),fl(r),vol(v));};
 auto ex=ext::make_shared<EuropeanExercise>(d+365);
 auto pay=[](Option::Type t,Real k){return ext::make_shared<PlainVanillaPayoff>(t,k);};
 {BlackCalculator b(pay(Option::Put,90),100,0.0); pr("Black OTM put zero vol deltaForward (want 0)",[&]{return b.deltaForward();}); pr("  value",[&]{return b.value();});}
 {BlackCalculator b(pay(Option::Put,90),100,0.01); pr("Black OTM put stdev .01 deltaForward",[&]{return b.deltaForward();});}
 {BachelierCalculator b(pay(Option::Put,90),100,0.0); pr("Bachelier OTM put zero vol value (want 0)",[&]{return b.value();});pr("  deltaForward",[&]{return b.deltaForward();});}
 {BachelierCalculator b(pay(Option::Put,90),100,1.0); pr("Bachelier put 10 sd OTM value (want ~0)",[&]{return b.value();});}
 auto p=P(95,.0,.1,.25);
 for(auto t:{Option::Call,Option::Put}){ Real v[2]; int i=0; for(auto b:{Barrier::DownIn,Barrier::DownOut}){PartialTimeBarrierOption o(b,PartialBarrier::Start,80,0,d+90,pay(t,110),ex); o.setPricingEngine(ext::make_shared<AnalyticPartialTimeBarrierOptionEngine>(p)); try{v[i++]=o.NPV();}catch(std::exception&e){std::cout<<e.what()<<"\n";v[i-1]=0;}}
  VanillaOption o(pay(t,110),ex); o.setPricingEngine(ext::make_shared<AnalyticEuropeanEngine>(p)); std::cout<<"PartialTime "<<t<<" in "<<v[0]<<" out "<<v[1]<<" sum "<<v[0]+v[1]<<" vanilla "<<o.NPV()<<"\n";}
 {auto p1=P(100,.06,.05,.2),p2=P(100,.0,.05,.2); auto rho=Handle<Quote>(ext::make_shared<SimpleQuote>(.5)); Real v[2];int i=0; for(auto b:{Barrier::DownIn,Barrier::DownOut}){TwoAssetBarrierOption o(b,90,pay(Option::Call,100),ex); o.setPricingEngine(ext::make_shared<AnalyticTwoAssetBarrierEngine>(p1,p2,rho)); v[i++]=o.NPV();}
  VanillaOption o(pay(Option::Call,100),ex); o.setPricingEngine(ext::make_shared<AnalyticEuropeanEngine>(p1)); std::cout<<"TwoAsset in "<<v[0]<<" out "<<v[1]<<" sum "<<v[0]+v[1]<<" vanilla "<<o.NPV()<<"\n";}
 {std::vector<Real> l; auto p=P(100,0,.05,.2); ReplicatingVarianceSwapEngine* e=nullptr; for(Real k0:{50.,2.}){std::vector<Real> c,q; for(Real k=100;k<=150;k+=5)c.push_back(k); for(Real k=100;k>=k0;k-=(k0<10?7.:5.))q.push_back(k); VarianceSwap s(Position::Long,.04,1,d,d+365); s.setPricingEngine(ext::make_shared<ReplicatingVarianceSwapEngine>(p,5.0,c,q)); std::cout<<"varswap lowest put "<<q.back(); pr(" variance",[&]{return s.variance();});}}
 {Array x={2.,1.,0.},y={5.,3.,1.}; LagrangeInterpolation l(x.begin(),x.end(),y.begin()); pr("Lagrange decreasing at node 1",[&]{return l(1.0);}); pr(" off node .5",[&]{return l(.5);});}
 {SwingExercise s(d,d+14,7*86400); std::cout<<"SwingExercise weekly, 2 weeks: "<<s.dates().size()<<" dates (want 3)\n";}
 {BetaRisk r(100,1.0/3,50,20); auto sim=r.newSimulation(d,d+365); std::vector<std::pair<Date,Real>> path; double n=0;int ooo=0,N=20000; for(int i=0;i<N;i++){sim->nextPath(path); n+=path.size(); for(size_t j=1;j<path.size();j++) if(path[j].first<path[j-1].first){ooo++;break;}} std::cout<<"BetaRisk events/yr "<<n/N<<" (want 3), paths out of order "<<double(ooo)/N<<"\n";}
 {MakeMCAmericanBasketEngine<> *m=nullptr;}
}
