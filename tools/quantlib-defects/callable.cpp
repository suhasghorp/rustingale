#include <ql/quantlib.hpp>
#include <ql/experimental/callablebonds/callablebond.hpp>
#include <ql/experimental/callablebonds/treecallablebondengine.hpp>
#include <ql/experimental/callablebonds/blackcallablebondengine.hpp>
#include <iostream>
#include <iomanip>
using namespace QuantLib;
using C=Callability;
ext::shared_ptr<C> cb(Real p,C::Type t,Date d,Bond::Price::Type pt=Bond::Price::Clean){return ext::make_shared<C>(Bond::Price(p,pt),t,d);}
int main(){ std::cout<<std::unitbuf;
 std::cout<<std::setprecision(16);
 Date today(20,September,2022); Settings::instance().evaluationDate()=today; Calendar cal=TARGET(); DayCounter dc=Thirty360(Thirty360::BondBasis);
 Handle<YieldTermStructure> y(ext::make_shared<FlatForward>(today,0.03,Actual365Fixed()));
 Schedule s=MakeSchedule().from(Date(14,June,2019)).to(Date(14,June,2029)).withCalendar(cal).withFrequency(Semiannual).withConvention(ModifiedFollowing).withRule(DateGeneration::Backward);
 std::vector<Rate> c={0.05};
 auto hw=ext::make_shared<HullWhite>(y,0.05,0.012);
 auto te=ext::make_shared<TreeCallableFixedRateBondEngine>(hw,100);
 auto show=[&](const char*n,CallableFixedRateBond b,bool oas=true){b.setPricingEngine(te); std::cout<<n<<" "<<b.NPV()<<" "<<b.settlementValue()<<" "<<b.cleanPrice()<<"\n";
  if(oas){Real o=b.OAS(98.,y,dc,Compounded,Semiannual); std::cout<<" oas "<<o<<" price "<<b.cleanPriceOAS(0.01,y,dc,Compounded,Semiannual)<<" dur "<<b.effectiveDuration(0.01,y,dc,Compounded,Semiannual)<<" conv "<<b.effectiveConvexity(0.01,y,dc,Compounded,Semiannual)<<"\n";}};
 auto mk=[&](CallabilitySchedule k,Period ex=Period(),Real face=1000.){return CallableFixedRateBond(3,face,s,c,dc,ModifiedFollowing,100.,Date(14,June,2019),k,ex,NullCalendar());};
 CallabilitySchedule calls={cb(103,C::Call,Date(14,June,2024)),cb(102,C::Call,Date(10,December,2025)),cb(95,C::Put,Date(3,March,2027)),cb(101,C::Call,Date(14,June,2028),Bond::Price::Dirty)};
 show("live",mk(calls));
 show("excoupon",mk(calls,Period(14,Days)));
 CallabilitySchedule e=calls; e.insert(e.begin(),cb(90,C::Put,Date(14,June,2021)));
 show("expired put first",mk(e));
 CallabilitySchedule e2=calls; e2.insert(e2.begin(),cb(90,C::Call,Date(14,June,2021)));
 show("expired call first",mk(e2),false);
 show("none",mk({}));
 // Black
 auto black=[&](const char*n,CallableFixedRateBond b,Handle<YieldTermStructure> yy,Real v){b.setPricingEngine(ext::make_shared<BlackCallableFixedRateBondEngine>(Handle<Quote>(ext::make_shared<SimpleQuote>(v)),yy)); std::cout<<n<<" "<<b.NPV()<<" "<<b.settlementValue()<<" "<<b.cleanPrice()<<"\n";};
 Date st=cal.advance(today,3,Days);
 Handle<YieldTermStructure> ys(ext::make_shared<FlatForward>(st,0.03,Actual365Fixed()));
 black("black call, curve at settlement",mk({cb(101,C::Call,Date(14,June,2025))}),ys,0.2);
 black("black put, curve at settlement",mk({cb(101,C::Put,Date(1,April,2025))}),ys,0.2);
 black("black call, curve today",mk({cb(101,C::Call,Date(14,June,2025))}),y,0.2);
 Handle<YieldTermStructure> y10(ext::make_shared<FlatForward>(today,0.05,Actual365Fixed()));
 std::cout<<"deep itm, curve today: expected dirty "<<50.*y10->discount(Date(14,June,2025))/y10->discount(st)<<" "; black("",mk({cb(50,C::Call,Date(14,June,2025))}),y10,1e-10);
 CallableFixedRateBond b=mk({cb(101,C::Call,Date(14,June,2025))}); try{std::cout<<"iv "<<b.impliedVolatility(Bond::Price(104.,Bond::Price::Clean),ys,1e-10,200,1e-4,1.0)<<"\n";}catch(std::exception&e){std::cout<<e.what()<<"\n";}
 {CallabilitySchedule k={cb(50,C::Call,Date(14,June,2025))}; Settings::instance().evaluationDate()=Date(2,December,2022); Date st2=cal.advance(Date(2,December,2022),3,Days); Handle<YieldTermStructure> yx(ext::make_shared<FlatForward>(st2,0.03,Actual365Fixed()));
 black("deep itm cum, curve at settlement",mk(k),yx,1e-10); black("deep itm ex, curve at settlement",mk(k,Period(14,Days)),yx,1e-10); Settings::instance().evaluationDate()=today;}
 auto g2=ext::make_shared<G2>(y); CallableFixedRateBond b2=mk(calls); b2.setPricingEngine(ext::make_shared<TreeCallableFixedRateBondEngine>(g2,60)); std::cout<<"g2 "<<b2.NPV()<<"\n"; 
 auto bk=ext::make_shared<BlackKarasinski>(y,0.1,0.15); b2.setPricingEngine(ext::make_shared<TreeCallableFixedRateBondEngine>(bk,60)); std::cout<<"bk "<<b2.NPV()<<" "<<b2.cleanPriceOAS(0.01,y,dc,Compounded,Semiannual)<<"\n";
}
