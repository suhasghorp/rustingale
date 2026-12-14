#include <ql/quantlib.hpp>
#include <iostream>
#include <iomanip>
using namespace QuantLib; using std::vector; using std::cout; using std::endl; using std::setprecision;
using boost::shared_ptr;
#define P(x) cout<<#x<<" = "<<(x)<<endl
int main(){ cout<<setprecision(15);
 Date today(15,March,2011); Settings::instance().evaluationDate()=today;
 Handle<YieldTermStructure> fwd(ext::make_shared<FlatForward>(today,0.03,Actual365Fixed()));
 Handle<YieldTermStructure> disc(ext::make_shared<FlatForward>(today,0.025,Actual365Fixed()));
 // BTP
 BTP b(Date(1,August,2021),0.0375,Date(1,February,2011),Date(1,March,2011));
 P(b.settlementDate()); P(b.accruedAmount()); P(b.accruedAmount(Date(27,June,2011)));
 P(b.yield(91.5)); P(b.yield(91.5,Date(27,June,2011)));
 P(b.settlementValue(91.5));
 P(b.cleanPrice(0.05,ActualActual(ActualActual::ISMA),Compounded,Annual));
 P(b.cashflows().size()); P(b.cashflows()[0]->date()); P(b.cashflows()[0]->amount());
 BTP r(Date(1,August,2021),0.0375,99.999); // placeholder start
 P(r.startDate()); P(r.yield(91.5)); P(r.redemption()->amount());
 b.setPricingEngine(ext::make_shared<DiscountingBondEngine>(disc)); P(b.cleanPrice()); P(b.dirtyPrice());
 // CCTEU
 shared_ptr<IborIndex> e6=ext::make_shared<Euribor6M>(fwd);
 e6->addFixing(Date(13,October,2010),0.0124);
 CCTEU c(Date(15,October,2017),0.0080,fwd,Date(15,October,2010));
 c.setPricingEngine(ext::make_shared<DiscountingBondEngine>(disc));
 P(c.accruedAmount()); P(c.cleanPrice()); P(c.dirtyPrice()); P(c.cashflows().size()); P(c.cashflows()[0]->amount());P(c.cashflows()[1]->amount());
 // Amortizing floater
 Schedule s(Date(15,March,2011),Date(15,March,2014),Period(6,Months),TARGET(),ModifiedFollowing,ModifiedFollowing,DateGeneration::Backward,false);
 AmortizingFloatingRateBond af(2,{100.,90.,90.,60.,30.},s,e6,Actual360(),Following,2,{1.1},{0.002},{},{},false,Date(),Period(7,Days),TARGET(),Unadjusted,false,{100.,101.},1);
 e6->addFixing(Date(11,March,2011),0.013);
 af.setPricingEngine(ext::make_shared<DiscountingBondEngine>(disc));
 P(af.NPV()); P(af.cashflows().size()); for(auto&x:af.cashflows()) cout<<x->date()<<" "<<x->amount()<<endl;
 for(auto n:af.notionals()) cout<<n<<" "; cout<<endl;
 // amortizing CMS
 shared_ptr<SwapIndex> si=ext::make_shared<EuriborSwapIsdaFixA>(5*Years,fwd,disc);
 AmortizingCmsRateBond ac(2,{100.,80.,50.},Schedule(Date(15,September,2011),Date(15,September,2014),Period(1,Years),TARGET(),Following,Following,DateGeneration::Backward,false),si,Thirty360(Thirty360::BondBasis),Following,2,{0.9},{0.001},{},{},false,Date(),{100.,102.});
 Handle<SwaptionVolatilityStructure> v(ext::make_shared<ConstantSwaptionVolatility>(today,TARGET(),Following,0.2,Actual365Fixed()));
 setCouponPricer(ac.cashflows(),ext::make_shared<AnalyticHaganPricer>(v,GFunctionFactory::Standard,Handle<Quote>(ext::make_shared<SimpleQuote>(0.0))));
 ac.setPricingEngine(ext::make_shared<DiscountingBondEngine>(disc)); P(ac.NPV()); for(auto&x:ac.cashflows()) cout<<x->date()<<" "<<x->amount()<<endl;
 // Rendistato
 vector<shared_ptr<BTP>> btps={ext::make_shared<BTP>(Date(1,August,2014),0.0425,Date(1,February,2004)),ext::make_shared<BTP>(Date(1,March,2020),0.0425,Date(1,September,2009)),ext::make_shared<BTP>(Date(1,August,2023),0.0475,Date(1,February,2008))};
 vector<Handle<Quote>> q; for(Real x:{101.2,96.4,94.1}) q.push_back(Handle<Quote>(ext::make_shared<SimpleQuote>(x)));
 auto basket=ext::make_shared<RendistatoBasket>(btps,vector<Real>{20000.,15000.,10000.},q);
 P(basket->outstanding()); P(basket->weights()[1]);
 auto calc=ext::make_shared<RendistatoCalculator>(basket,ext::make_shared<Euribor6M>(fwd),disc);
 P(calc->yield()); P(calc->duration()); for(auto x:calc->yields()) cout<<x<<" "; cout<<endl; for(auto x:calc->durations()) cout<<x<<" "; cout<<endl;
 P(calc->equivalentSwapLength()); P(calc->equivalentSwapRate()); P(calc->equivalentSwapYield()); P(calc->equivalentSwapDuration()); P(calc->equivalentSwapSpread());
 for(auto x:calc->swapRates()) cout<<x<<" "; cout<<endl; for(auto x:calc->swapDurations()) cout<<x<<" "; cout<<endl;
 P(RendistatoEquivalentSwapLengthQuote(calc).value()); P(RendistatoEquivalentSwapSpreadQuote(calc).value());
 // Gaussian1d smile
 auto gsr=ext::make_shared<Gsr>(fwd,vector<Date>(),vector<Real>{0.01},0.02,60.0);
 Date fix(15,March,2016);
 Gaussian1dSmileSection sw(fix,si,gsr,Actual365Fixed());
 P(sw.atmLevel()); P(sw.exerciseTime());
 for(Real k:{0.01,0.02,0.03,0.05}) cout<<k<<" "<<sw.optionPrice(k,Option::Call)<<" "<<sw.optionPrice(k,Option::Put)<<" "<<sw.volatility(k)<<endl;
 try{Gaussian1dSmileSection ib(fix,e6,gsr,Actual365Fixed());}catch(std::exception&e){cout<<"ib fails: "<<e.what()<<endl;}
 { auto eng=ext::make_shared<Gaussian1dCapFloorEngine>(gsr); Real atm=gsr->forwardRate(fix,Date(),0.0,e6); P(atm);
   Date vd=e6->valueDate(fix), md=e6->maturityDate(vd); Real ann=e6->dayCounter().yearFraction(vd,md)*gsr->zerobond(md);
   for(Real k:{0.01,0.02,0.03,0.05}) { Real o[2]; for(int i=0;i<2;i++){ CapFloor c=MakeCapFloor(i?CapFloor::Floor:CapFloor::Cap,e6->tenor(),e6).withStrike(k).withEffectiveDate(vd,false).withPricingEngine(eng); o[i]=c.NPV()/ann;}
     cout<<k<<" "<<o[0]<<" "<<o[1]<<" parity "<<o[0]-o[1]-(atm-k)<<" "<<blackFormulaImpliedStdDev(k>=atm?Option::Call:Option::Put,k,atm,k>=atm?o[0]:o[1])/std::sqrt(Actual365Fixed().yearFraction(today,fix))<<endl; } }
 Gaussian1dSwaptionVolatility gv(TARGET(),Following,si,gsr,Actual365Fixed());
 P(gv.volatility(fix,Period(5,Years),0.03)); P(gv.volatility(Period(3,Years),Period(2,Years),0.03)); P(gv.volatility(4.0,7.0,0.025)); P(gv.volatility(4.5,0.5,0.025));
 P(gv.maxSwapTenor());P(sw.volatility(0.0001)); P(sw.volatility(0.5));
}
