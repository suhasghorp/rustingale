#include <ql/quantlib.hpp>
#include <ql/experimental/swaptions/all.hpp>
#include <iostream>
#include <iomanip>
using namespace QuantLib;
int main() {
  std::cout<<std::setprecision(15);
  Date today(15,May,2023); Settings::instance().evaluationDate()=today;
  DayCounter dc=Actual365Fixed();
  std::vector<Date> d{today,today+Period(2,Years),today+Period(5,Years),today+Period(12,Years)};
  std::vector<Rate> r{0.02,0.025,0.032,0.035};
  Handle<YieldTermStructure> fwd(ext::make_shared<ZeroCurve>(d,r,dc));
  Handle<YieldTermStructure> disc(ext::make_shared<FlatForward>(today,0.02,dc));
  auto idx=ext::make_shared<Euribor6M>(fwd);
  Calendar cal=TARGET();
  Date start=cal.adjust(today+Period(1,Years)), end=start+Period(5,Years);
  Schedule fs(start,end,Period(1,Years),cal,ModifiedFollowing,ModifiedFollowing,DateGeneration::Backward,false);
  Schedule vs(start,end,Period(6,Months),cal,ModifiedFollowing,ModifiedFollowing,DateGeneration::Backward,false);
  struct C{const char*n; std::vector<Real> nf; std::vector<Real> k; std::vector<Spread> s;} cs[]={
   {"flat",{100,100,100,100,100},{0.035},{0.0}},
   {"amort",{100,80,60,40,20},{0.035},{0.0}},
   {"accr",{100,120,150,170,200},{0.03,0.032,0.034,0.036,0.038},{0.0}},
   {"spread",{100,80,60,40,20},{0.035},{0.002}},
   {"spreads",{100,120,90,40,20},{0.03,0.035,0.04,0.035,0.03},{0.001,0.001,0.002,0.002,0.003}}};
  for (auto type:{Swap::Payer,Swap::Receiver}) for (auto&x:cs) {
    Leg fixed=FixedRateLeg(fs).withNotionals(x.nf).withCouponRates(x.k,Thirty360(Thirty360::BondBasis)).withPaymentAdjustment(ModifiedFollowing);
    std::vector<Real> nv; for (Real n:x.nf){nv.push_back(n);nv.push_back(n);}
    std::vector<Spread> sv; for (Real n:x.s){sv.push_back(n);sv.push_back(n);}
    Leg flt=IborLeg(vs,idx).withNotionals(nv).withSpreads(sv).withPaymentDayCounter(Actual360()).withPaymentAdjustment(ModifiedFollowing);
    auto swap=ext::make_shared<IrregularSwap>(type,fixed,flt);
    swap->setPricingEngine(ext::make_shared<DiscountingSwapEngine>(disc));
    std::cout<<x.n<<" "<<type<<" swap "<<swap->NPV()<<" "<<swap->fixedLegNPV()<<" "<<swap->floatingLegNPV()<<" "<<swap->fixedLegBPS()<<" "<<swap->floatingLegBPS()<<" fair "<<swap->fairRate()<<" "<<swap->fairSpread();
    auto ex=ext::make_shared<EuropeanExercise>(idx->fixingCalendar().advance(start,-2,Days));
    IrregularSwaption sw(swap,ex);
    Handle<SwaptionVolatilityStructure> vol(ext::make_shared<ConstantSwaptionVolatility>(today,cal,ModifiedFollowing,0.008,dc,Normal));
    sw.setPricingEngine(ext::make_shared<HaganIrregularSwaptionEngine>(vol,disc));
    try { std::cout<<" swaption "<<sw.NPV(); } catch(std::exception&e){std::cout<<" ERR "<<e.what();}
    try { std::cout<<" iv "<<sw.impliedVolatility(sw.NPV(),disc,0.2); } catch(std::exception&e){std::cout<<" IVERR "<<e.what();}
    HaganIrregularSwaptionEngine::Basket b(swap,disc,vol);
    Array w=b.compute(0.001); std::cout<<" w";for(Real q:w)std::cout<<" "<<q; std::cout<<" def "<<b(0.001)<<" comp3 "<<b.component(3)->fixedRate();
    std::cout<<"\n";
  }
  // a seasoned exercise and early exercise before swap start
}
