#include <ql/quantlib.hpp>
#include <iostream>
#include <iomanip>
using namespace QuantLib;
#define P(n,x) try{std::cout<<n<<" "<<std::setprecision(15)<<(x)<<std::endl;}catch(std::exception&e){std::cout<<n<<" ERR "<<e.what()<<std::endl;}
int main(){
  Date today(15,February,2002), settle(19,February,2002);
  Settings::instance().evaluationDate()=today;
  Handle<YieldTermStructure> ts(ext::make_shared<FlatForward>(settle,0.04875825,Actual365Fixed()));
  auto idx=ext::make_shared<Euribor6M>(ts);
  auto hw=ext::make_shared<HullWhite>(ts,0.05,0.01);
  auto gsr=ext::make_shared<Gsr>(ts,std::vector<Date>(),std::vector<Real>{0.01},0.05,60.0);
  auto g2=ext::make_shared<G2>(ts);
  auto vas=ext::make_shared<Vasicek>(0.05,0.1,0.05,0.01);
  auto bk=ext::make_shared<BlackKarasinski>(ts);
  for(int k=0;k<2;k++){
    CapFloor::Type t=k?CapFloor::Floor:CapFloor::Cap;
    ext::shared_ptr<CapFloor> c=MakeCapFloor(t,5*Years,idx,0.05).withNominal(100.0);
    std::cout<<"n "<<c->floatingLeg().size()<<" "<<c->startDate()<<" "<<c->maturityDate()<<std::endl;
    c->setPricingEngine(ext::make_shared<AnalyticCapFloorEngine>(hw)); P("an",c->NPV());
    c->setPricingEngine(ext::make_shared<AnalyticCapFloorEngine>(g2)); P("ang2",c->NPV());
    c->setPricingEngine(ext::make_shared<AnalyticCapFloorEngine>(vas,ts)); P("anvas",c->NPV());
    c->setPricingEngine(ext::make_shared<TreeCapFloorEngine>(hw,100)); P("tree",c->NPV());
    c->setPricingEngine(ext::make_shared<TreeCapFloorEngine>(bk,100)); P("treebk",c->NPV());
    c->setPricingEngine(ext::make_shared<Gaussian1dCapFloorEngine>(gsr)); P("g1d",c->NPV());
    c->setPricingEngine(MakeMCHullWhiteCapFloorEngine<PseudoRandom>(hw).withSamples(1000).withSeed(42)); P("mc",c->NPV()); P("mcerr",c->errorEstimate());
    c->setPricingEngine(MakeMCHullWhiteCapFloorEngine<PseudoRandom>(hw).withSamples(1000).withSeed(42).withBrownianBridge().withAntitheticVariate()); P("mcbbav",c->NPV());
    c->setPricingEngine(MakeMCHullWhiteCapFloorEngine<LowDiscrepancy>(hw).withSamples(65535)); P("mcld",c->NPV());
  }
  { // collar
    ext::shared_ptr<CapFloor> c=MakeCapFloor(CapFloor::Cap,5*Years,idx,0.05).withNominal(100.0);
    Collar col(c->floatingLeg(),{0.055},{0.04}); Cap cap(c->floatingLeg(),{0.055}); Floor fl(c->floatingLeg(),{0.04});
    auto r=[&](const char*n,ext::shared_ptr<PricingEngine>e){ col.setPricingEngine(e);cap.setPricingEngine(e);fl.setPricingEngine(e); std::cout<<n<<" "; P("col",col.NPV()); P(" cap",cap.NPV()); P(" floor",fl.NPV());};
    r("an",ext::make_shared<AnalyticCapFloorEngine>(hw)); r("tree",ext::make_shared<TreeCapFloorEngine>(hw,100)); r("g1d",ext::make_shared<Gaussian1dCapFloorEngine>(gsr));
    r("mc",MakeMCHullWhiteCapFloorEngine<LowDiscrepancy>(hw).withSamples(65535));
  }
  { // forward start, optionlet, atm
    auto e=ext::make_shared<BlackCapFloorEngine>(ts,0.2);
    ext::shared_ptr<CapFloor> a=MakeCapFloor(CapFloor::Cap,5*Years,idx,Null<Rate>(),6*Months).withPricingEngine(e);
    std::cout<<"fwd "<<a->floatingLeg().size()<<" "<<a->startDate()<<" "<<a->maturityDate()<<" "; P("k",a->capRates()[0]); P("npv",a->NPV());
    ext::shared_ptr<CapFloor> b=MakeCapFloor(CapFloor::Floor,5*Years,idx).withPricingEngine(e).asOptionlet().withNominal(1000.);
    std::cout<<"opt "<<b->floatingLeg().size()<<" "<<b->startDate()<<" "<<b->maturityDate()<<" "; P("k",b->floorRates()[0]); P("npv",b->NPV());
    ext::shared_ptr<CapFloor> d=MakeCapFloor(CapFloor::Cap,3*Years,idx,0.05).withEffectiveDate(Date(1,March,2002),false).withTenor(3*Months).withPricingEngine(e);
    std::cout<<"eff "<<d->floatingLeg().size()<<" "<<d->startDate()<<" "<<d->maturityDate()<<" "; P("npv",d->NPV());
  }
  { // running cap: start three months ago
    idx->addFixing(Date(15,November,2001),0.06);
    ext::shared_ptr<CapFloor> c=MakeCapFloor(CapFloor::Cap,3*Years,idx,0.05).withNominal(100.0).withEffectiveDate(Date(19,November,2001),false);
    std::cout<<"run "<<c->floatingLeg().size()<<" "<<c->startDate()<<std::endl;
    c->setPricingEngine(ext::make_shared<AnalyticCapFloorEngine>(hw)); P("an",c->NPV());
    c->setPricingEngine(ext::make_shared<TreeCapFloorEngine>(hw,100)); P("tree",c->NPV());
    c->setPricingEngine(ext::make_shared<Gaussian1dCapFloorEngine>(gsr)); P("g1d",c->NPV());
    c->setPricingEngine(MakeMCHullWhiteCapFloorEngine<LowDiscrepancy>(hw).withSamples(65535)); P("mcld",c->NPV());
    auto o=c->optionlet(0); o->setPricingEngine(ext::make_shared<Gaussian1dCapFloorEngine>(gsr)); P("g1d first",o->NPV());
    o->setPricingEngine(ext::make_shared<AnalyticCapFloorEngine>(hw)); P("an first",o->NPV());
    std::cout<<c->maturityDate()<<std::endl;
  }
}
