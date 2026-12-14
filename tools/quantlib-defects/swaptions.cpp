#include <ql/quantlib.hpp>
#include <iostream>
#include <iomanip>
using namespace QuantLib;
#define P(n,x) try{std::cout<<n<<" "<<std::setprecision(15)<<(x)<<std::endl;}catch(std::exception&e){std::cout<<n<<" ERR "<<e.what()<<std::endl;}
int main(){
  Date today(15,February,2002), settle(19,February,2002);
  Settings::instance().evaluationDate()=today;
  Handle<YieldTermStructure> ts(ext::make_shared<FlatForward>(settle,0.04875825,Actual365Fixed()));
  Handle<YieldTermStructure> ds(ext::make_shared<FlatForward>(settle,0.04,Actual365Fixed()));
  auto idx=ext::make_shared<Euribor6M>(ts);
  auto hw=ext::make_shared<HullWhite>(ts,0.05,0.01);
  auto gsr=ext::make_shared<Gsr>(ts,std::vector<Date>(),std::vector<Real>{0.01},0.05,60.0);
  auto g2=ext::make_shared<G2>(ts);
  auto vas=ext::make_shared<Vasicek>(0.05,0.1,0.05,0.01);
  for(Real spread:{0.0,0.002}) for(int k=0;k<2;k++){
    ext::shared_ptr<VanillaSwap> s=MakeVanillaSwap(5*Years,idx,0.05,1*Years).withNominal(100.0).withFloatingLegSpread(spread).withType(k?Swap::Receiver:Swap::Payer);
    Date ex=idx->fixingDate(s->startDate());
    std::cout<<"== "<<spread<<" "<<k<<" start "<<s->startDate()<<" ex "<<ex<<std::endl;
    Swaption w(s,ext::make_shared<EuropeanExercise>(ex));
    w.setPricingEngine(ext::make_shared<JamshidianSwaptionEngine>(hw)); P("jam",w.NPV());
    w.setPricingEngine(ext::make_shared<JamshidianSwaptionEngine>(vas,ts)); P("jamvas",w.NPV());
    w.setPricingEngine(ext::make_shared<Gaussian1dJamshidianSwaptionEngine>(gsr)); P("gjam",w.NPV());
    w.setPricingEngine(ext::make_shared<G2SwaptionEngine>(g2,6.0,64)); P("g2",w.NPV());
    w.setPricingEngine(ext::make_shared<Gaussian1dSwaptionEngine>(gsr)); P("g1d",w.NPV());
    w.setPricingEngine(ext::make_shared<Gaussian1dSwaptionEngine>(gsr,64,7.0,true,false,ds)); P("g1dds",w.NPV());
    w.setPricingEngine(ext::make_shared<TreeSwaptionEngine>(hw,50)); P("tree",w.NPV());
    std::vector<Date> dd; for(Size i=0;i<5;i++) dd.push_back(idx->fixingDate(s->fixedSchedule().date(i)));
    Swaption b(s,ext::make_shared<BermudanExercise>(dd));
    for(int p=0;p<3;p++){
      b.setPricingEngine(ext::make_shared<Gaussian1dSwaptionEngine>(gsr,64,7.0,true,p==2,Handle<YieldTermStructure>(),Gaussian1dSwaptionEngine::Probabilities(p))); P("berm"<<p,b.NPV());
      if(p){ auto v=b.result<std::vector<Real>>("probabilities"); for(Real x:v) std::cout<<std::setprecision(15)<<x<<", "; std::cout<<std::endl;}
    }
  }
  { // CVA
    Handle<DefaultProbabilityTermStructure> c(ext::make_shared<FlatHazardRate>(today,0.03,Actual365Fixed())), inv(ext::make_shared<FlatHazardRate>(today,0.01,Actual365Fixed()));
    ext::shared_ptr<VanillaSwap> s=MakeVanillaSwap(5*Years,idx,0.05).withNominal(100.0);
    ext::shared_ptr<VanillaSwap> r=MakeVanillaSwap(5*Years,idx,0.045).withNominal(100.0).withType(Swap::Receiver);
    ext::shared_ptr<VanillaSwap> sp=MakeVanillaSwap(5*Years,idx,0.05).withNominal(100.0).withFloatingLegSpread(0.005);
    for(auto x:{s,r,sp}){
      x->setPricingEngine(ext::make_shared<CounterpartyAdjSwapEngine>(ts,0.2,c,0.4)); P("cva",x->NPV()); P(" fair",x->fairRate()); P(" spread",x->fairSpread());
      x->setPricingEngine(ext::make_shared<CounterpartyAdjSwapEngine>(ts,0.2,c,0.4,inv,0.3)); P("bcva",x->NPV()); P(" fair",x->fairRate());
      x->setPricingEngine(ext::make_shared<CounterpartyAdjSwapEngine>(ts,Handle<PricingEngine>(ext::make_shared<BachelierSwaptionEngine>(ts,0.01)),c,0.4,inv,0.3)); P("bach",x->NPV()); P(" fair",x->fairRate());
      x->setPricingEngine(ext::make_shared<DiscountingSwapEngine>(ts)); P("free",x->NPV()); P(" fair",x->fairRate());
    }
    idx->addFixing(Date(15,November,2001),0.06);
    ext::shared_ptr<VanillaSwap> o=MakeVanillaSwap(5*Years,idx,0.05).withNominal(100.0).withEffectiveDate(Date(19,November,2001));
    o->setPricingEngine(ext::make_shared<CounterpartyAdjSwapEngine>(ts,0.2,c,0.4)); P("old",o->NPV()); P(" fair",o->fairRate());
  }
  { // YoY
    Handle<YieldTermStructure> nom=ts;
    std::vector<Date> d{Date(1,December,2001),Date(1,December,2005),Date(1,December,2031)}; std::vector<Rate> y{0.02,0.025,0.03};
    auto yts=ext::make_shared<InterpolatedYoYInflationCurve<Linear>>(today,d,y,Monthly,Actual365Fixed());
    auto yi=ext::make_shared<YoYInflationIndex>(ext::make_shared<UKRPI>(),Handle<YoYInflationTermStructure>(yts));
    for(int m=10;m<=12;m++) ext::make_shared<UKRPI>()->addFixing(Date(1,Month(m),2000),100.0+m);
    for(int m=10;m<=12;m++) ext::make_shared<UKRPI>()->addFixing(Date(1,Month(m),2001),103.0+m);
    Handle<YoYOptionletVolatilitySurface> vol(ext::make_shared<ConstantYoYOptionletVolatility>(0.01,0,TARGET(),ModifiedFollowing,Actual365Fixed(),2*Months,Monthly,false));
    auto e=ext::make_shared<YoYInflationBachelierCapFloorEngine>(yi,vol,nom);
    ext::shared_ptr<YoYInflationCapFloor> a=MakeYoYInflationCapFloor(YoYInflationCapFloor::Cap,yi,5,UnitedKingdom(),2*Months,CPI::Flat).withStrike(0.025).withPricingEngine(e);
    P("yoy",a->NPV()); std::cout<<a->yoyLeg().size()<<" "<<a->startDate()<<" "<<a->maturityDate()<<std::endl;
    ext::shared_ptr<YoYInflationCapFloor> b=MakeYoYInflationCapFloor(YoYInflationCapFloor::Floor,yi,5,UnitedKingdom(),2*Months,CPI::Flat).withAtmStrike(nom).withNominal(1000.).withFixingDays(2).withForwardStart(6*Months).withPricingEngine(e);
    P("yoyatm",b->NPV()); P("k",b->floorRates()[0]); std::cout<<b->yoyLeg().size()<<" "<<b->startDate()<<" "<<b->maturityDate()<<std::endl;
    ext::shared_ptr<YoYInflationCapFloor> c=MakeYoYInflationCapFloor(YoYInflationCapFloor::Cap,yi,5,UnitedKingdom(),2*Months,CPI::Flat).withStrike(0.025).withEffectiveDate(Date(1,March,2002)).asOptionlet().withPaymentDayCounter(Actual360()).withPaymentAdjustment(Following).withPricingEngine(e);
    P("yoylast",c->NPV()); std::cout<<c->yoyLeg().size()<<" "<<c->startDate()<<" "<<c->maturityDate()<<std::endl;
  }
}
