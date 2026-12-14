#include <ql/quantlib.hpp>
#include <ql/experimental/barrieroption/perturbativebarrieroptionengine.hpp>
#include <iostream>
#include <iomanip>
using namespace QuantLib;
DayCounter dc=Actual360(); Date today(8,December,2026);
template<class T> auto H_(T p){return Handle<typename T::element_type>(p);}
ext::shared_ptr<BlackScholesMertonProcess> mk(Real s,Real q,Real r,Real v){return ext::make_shared<BlackScholesMertonProcess>(Handle<Quote>(ext::make_shared<SimpleQuote>(s)),
 Handle<YieldTermStructure>(ext::make_shared<FlatForward>(today,q,dc)),Handle<YieldTermStructure>(ext::make_shared<FlatForward>(today,r,dc)),
 Handle<BlackVolTermStructure>(ext::make_shared<BlackConstantVol>(today,NullCalendar(),v,dc)));}
int main(){ std::cout<<std::unitbuf<<std::setprecision(17); Settings::instance().evaluationDate()=today;
 auto pl=[](Option::Type t,Real k){return ext::make_shared<PlainVanillaPayoff>(t,k);};
 auto eu=[](int d){return ext::make_shared<EuropeanExercise>(today+d);};
 std::cout<<"suo wang\n";
 struct R{DoubleBarrier::Type b;Real lo,hi;Option::Type t;Real k,s,q,r;int d;Real v,reb;};
 auto KI=DoubleBarrier::KnockIn,KO=DoubleBarrier::KnockOut,KIKO=DoubleBarrier::KIKO,KOKI=DoubleBarrier::KOKI; auto C=Option::Call,P=Option::Put;
 for(R x:{R{KO,80,120,C,100,100,.0,.1,90,.25,0},{KO,90,115,P,105,100,.03,.05,180,.15,2},{KI,90,115,P,105,100,.03,.05,180,.15,2},{KI,80,120,C,95,104,.07,.01,360,.3,5},{KO,80,120,C,130,100,.0,.1,90,.25,0},{KO,80,120,P,70,100,.0,.1,90,.25,0}}){
  DoubleBarrierOption o(x.b,x.lo,x.hi,x.reb,pl(x.t,x.k),eu(x.d)); o.setPricingEngine(ext::make_shared<SuoWangDoubleBarrierEngine>(mk(x.s,x.q,x.r,x.v)));
  std::cout<<o.NPV()<<" "<<o.result<Real>("vanilla")<<" "<<o.result<Real>("barrierOut")<<" "<<o.result<Real>("rebateIn")<<"\n";}
 std::cout<<"binomial\n";
 auto bin=[&](auto o,auto p,int n,bool dk,bool jr){ ext::shared_ptr<PricingEngine> e;
  if(jr) e=ext::make_shared<BinomialDoubleBarrierEngine<LeisenReimer>>(p,n);
  else if(dk) e=ext::make_shared<BinomialDoubleBarrierEngine<CoxRossRubinstein,DiscretizedDermanKaniDoubleBarrierOption>>(p,n);
  else e=ext::make_shared<BinomialDoubleBarrierEngine<CoxRossRubinstein,DiscretizedDoubleBarrierOption>>(p,n);
  o.setPricingEngine(e); std::cout<<o.NPV()<<", "<<o.delta()<<", "<<o.gamma()<<", "<<o.theta()<<"\n";};
 auto p=mk(100,.02,.05,.25); ext::shared_ptr<Exercise> am=ext::make_shared<AmericanExercise>(today,today+180);
 ext::shared_ptr<Exercise> bm=ext::make_shared<BermudanExercise>(std::vector<Date>{today+60,today+120,today+180});
 for(auto b:{KI,KO,KIKO,KOKI}) for(ext::shared_ptr<Exercise> ex:{ext::shared_ptr<Exercise>(eu(180)),am,bm}) bin(DoubleBarrierOption(b,85,120,3,pl(P,102),ex),p,101,false,false);
 std::cout<<"dk\n"; for(auto b:{KI,KO}) for(ext::shared_ptr<Exercise> ex:{ext::shared_ptr<Exercise>(eu(180)),am,bm}) bin(DoubleBarrierOption(b,85,120,3,pl(P,102),ex),p,101,true,false);
 std::cout<<"lr\n"; bin(DoubleBarrierOption(KO,85,120,3,pl(P,102),eu(180)),p,101,false,true);
 std::cout<<"mc\n";
 for(auto b:{KI,KO}) for(bool bb:{false,true}) {DoubleBarrierOption o(b,85,120,3,pl(P,102),eu(180)); 
  ext::shared_ptr<PricingEngine> e=MakeMCDoubleBarrierEngine<PseudoRandom>(p).withStepsPerYear(40).withAntitheticVariate(bb).withBrownianBridge(bb).withSamples(2000).withSeed(42); o.setPricingEngine(e); std::cout<<o.NPV()<<", "<<o.errorEstimate()<<"\n";}
 std::cout<<"vv\n"; today=Date(5,March,2013); Settings::instance().evaluationDate()=today; DayCounter d5=Actual365Fixed();
 auto q=[](Real v){return Handle<Quote>(ext::make_shared<SimpleQuote>(v));};
 for(bool adapt:{false,true}) for(int dt=0;dt<2;dt++){ auto D= dt? DeltaVolQuote::PaSpot:DeltaVolQuote::Fwd; 
  Handle<DeltaVolQuote> a(ext::make_shared<DeltaVolQuote>(q(.08925),D,1.0,DeltaVolQuote::AtmDeltaNeutral)),pu(ext::make_shared<DeltaVolQuote>(-.25,q(.10087),1.0,D)),c(ext::make_shared<DeltaVolQuote>(.25,q(.08463),1.0,D));
  Handle<YieldTermStructure> r(ext::make_shared<FlatForward>(today,.0033871,d5)),f(ext::make_shared<FlatForward>(today,.0203541,d5));
  auto show=[](auto&o){std::cout<<o.NPV(); for(auto k:{"VanillaPrice","BarrierInPrice","BarrierOutPrice","lambda"}) std::cout<<", "<<o.template result<Real>(k); std::cout<<"\n";};
  for(auto b:{Barrier::UpOut,Barrier::DownIn}){BarrierOption o(b,b==Barrier::UpOut?1.5:1.2,0,pl(C,1.25),ext::make_shared<EuropeanExercise>(today+365)); o.setPricingEngine(ext::make_shared<VannaVolgaBarrierEngine>(a,pu,c,q(1.30265),r,f,adapt,.08)); show(o); std::cout<<"  fwd "<<o.result<Real>("Forward")<<", "<<o.result<Real>("StrikeVol")<<"\n";}
  DoubleBarrierOption o(KO,1.15,1.5,0,pl(C,1.25),ext::make_shared<EuropeanExercise>(today+365)); o.setPricingEngine(ext::make_shared<VannaVolgaDoubleBarrierEngine<SuoWangDoubleBarrierEngine>>(a,pu,c,q(1.30265),r,f,adapt,.08)); show(o);
 }
 std::cout<<"pert\n"; today=Date(8,December,2026); Settings::instance().evaluationDate()=today;
 for(bool z:{false,true}) for(int k=0;k<2;k++) for(Real K:{95.,101.,108.}){ std::vector<Date> ds{today+90,today+180}; std::vector<Volatility> vs{.105,.11};
  auto pr=ext::make_shared<BlackScholesMertonProcess>(q(100.),Handle<YieldTermStructure>(ext::make_shared<FlatForward>(today,.02,dc)),Handle<YieldTermStructure>(ext::make_shared<FlatForward>(today,.03,dc)),Handle<BlackVolTermStructure>(ext::make_shared<BlackVarianceCurve>(today,ds,vs,dc)));
  BarrierOption o(Barrier::UpOut,105,0,pl(P,K),eu(180)); o.setPricingEngine(ext::make_shared<PerturbativeBarrierOptionEngine>(pr,k,z,200,10)); std::cout<<z<<" "<<k<<" "<<K<<" "<<o.NPV()<<"\n";}
}
