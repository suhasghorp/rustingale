#include <ql/quantlib.hpp>
#include <ql/experimental/coupons/all.hpp>
#include <iostream>
#include <iomanip>
using namespace QuantLib;
#define P(x) try { std::cout<<" "<<(x); } catch(std::exception&e){std::cout<<" ERR("<<e.what()<<")";}
void rates(const std::string&n,const Leg&l){ std::cout<<n; for(auto&c:l){ auto f=ext::dynamic_pointer_cast<FloatingRateCoupon>(c); P(f->rate()) } std::cout<<"\n"; }
int main(){ std::cout<<std::setprecision(15);
 Date today(15,May,2023); Settings::instance().evaluationDate()=today; DayCounter dc=Actual365Fixed();
 Handle<YieldTermStructure> y(ext::make_shared<FlatForward>(today,0.03,dc));
 auto idx=ext::make_shared<Euribor6M>(y); idx->addFixing(today,0.031);
 Schedule s(Date(17,May,2023),Date(17,May,2026),6*Months,TARGET(),ModifiedFollowing,ModifiedFollowing,DateGeneration::Forward,false);
 Handle<OptionletVolatilityStructure> v(ext::make_shared<ConstantOptionletVolatility>(today,TARGET(),Following,0.25,dc)), vn(ext::make_shared<ConstantOptionletVolatility>(today,TARGET(),Following,0.008,dc,Normal)), vs(ext::make_shared<ConstantOptionletVolatility>(today,TARGET(),Following,0.2,dc,ShiftedLognormal,0.01));
 auto pr=ext::make_shared<BlackIborCouponPricer>(v);
 struct C{const char*n;Real g,sp;int k;}; 
 for (C c: {C{"cap",1.0,0.001,1},C{"floor",1.0,0.001,2},C{"collar",1.0,0.001,3},C{"cap-",-1.5,0.08,1},C{"floor-",-1.5,0.08,2},C{"collar-",-1.5,0.08,3}}) {
   IborLeg L(s,idx); L.withNotionals(100.0).withPaymentDayCounter(Actual360()).withGearings(c.g).withSpreads(c.sp);
   Leg plain=L; setCouponPricer(plain,pr);
   if(c.k&1) L.withCaps(0.035); if(c.k&2) L.withFloors(0.028);
   Leg l=L; Leg st=StrippedCappedFlooredCouponLeg(l); setCouponPricer(l,pr);
   std::cout<<"stripped "; rates(c.n,st); std::cout<<"  full-plain"; for(Size i=0;i<l.size();++i) std::cout<<" "<<ext::dynamic_pointer_cast<Coupon>(l[i])->rate()-ext::dynamic_pointer_cast<Coupon>(plain[i])->rate(); std::cout<<"\n  amount "<<st[3]->amount()<<"\n";
 }
 // quanto
 Handle<BlackVolTermStructure> fx(ext::make_shared<BlackConstantVol>(today,TARGET(),0.12,dc)); Handle<Quote> rho(ext::make_shared<SimpleQuote>(0.4));
 for(auto&vv:{v,vn,vs}) { IborLeg L(s,idx); L.withNotionals(100.0).withPaymentDayCounter(Actual360()).withSpreads(0.001);
  Leg p=L; setCouponPricer(p,ext::make_shared<BlackIborCouponPricer>(vv)); rates("plain",p);
  Leg l=L; setCouponPricer(l,ext::make_shared<BlackIborQuantoCouponPricer>(fx,rho,vv)); rates("quanto",l);
  Leg f=L.withFloors(0.028); setCouponPricer(f,ext::make_shared<BlackIborQuantoCouponPricer>(fx,rho,vv)); rates("quanto floored",f);
  Leg a=IborLeg(s,idx).withNotionals(100.0).withPaymentDayCounter(Actual360()).inArrears(true).withFixingDays(2); setCouponPricer(a,ext::make_shared<BlackIborQuantoCouponPricer>(fx,rho,vv)); rates("quanto arrears",a);}
 // proxy
 for(Real sp:{0.0,0.002}) { ProxyIbor px("Proxy",6*Months,2,EURCurrency(),TARGET(),ModifiedFollowing,false,Actual360(),Handle<Quote>(ext::make_shared<SimpleQuote>(1.1)),idx,Handle<Quote>(ext::make_shared<SimpleQuote>(sp)));
  Date d(15,May,2024); std::cout<<"proxy "<<sp<<" "<<px.fixing(d)<<" base "<<idx->fixing(d)<<" today "<<px.fixing(today)<<"\n"; }
 // digital cms spread
 auto i10=ext::make_shared<EuriborSwapIsdaFixA>(10*Years,y,y), i2=ext::make_shared<EuriborSwapIsdaFixA>(2*Years,y,y); auto sidx=ext::make_shared<SwapSpreadIndex>("s",i10,i2);
 Handle<Quote> rev(ext::make_shared<SimpleQuote>(0.01)), corr(ext::make_shared<SimpleQuote>(0.6));
 Handle<SwaptionVolatilityStructure> sv(ext::make_shared<ConstantSwaptionVolatility>(today,TARGET(),Following,0.2,dc));
 auto cp=ext::make_shared<LinearTsrPricer>(sv,rev); auto sp=ext::make_shared<LognormalCmsSpreadPricer>(cp,corr,y,32);
 Schedule sd(Date(17,May,2024),Date(17,May,2028),1*Years,TARGET(),ModifiedFollowing,ModifiedFollowing,DateGeneration::Forward,false);
 auto mk=[&](){ return DigitalCmsSpreadLeg(sd,sidx).withNotionals(100.0).withPaymentDayCounter(Actual360()).withGearings(2.0).withSpreads(0.005).withNakedOption(false); };
 auto show=[&](const char*n,Leg l){ setCouponPricer(l,sp); rates(n,l);} ;
 show("dig none",mk()); show("dig call cash",mk().withCallStrikes(0.006).withCallPayoffs(0.01)); show("dig call asset short",mk().withCallStrikes(0.006).withLongCallOption(Position::Short));
 show("dig put cash naked",mk().withPutStrikes(std::vector<Rate>{0.004,0.005}).withPutPayoffs(0.02).withNakedOption()); show("dig both sub",mk().withCallStrikes(0.008).withCallPayoffs(0.01).withPutStrikes(0.003).withPutPayoffs(0.02).withReplication(ext::make_shared<DigitalReplication>(Replication::Sub,1e-3)));
}
