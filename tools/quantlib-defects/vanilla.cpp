// Vanilla engines, the fixed local volatility surface.
#include <ql/quantlib.hpp>
#include <iostream>
using namespace QuantLib;
int main(){ Date d(13,March,2020); Settings::instance().evaluationDate()=d; DayCounter dc=Actual365Fixed();
 auto flat=[&](Rate r){return Handle<YieldTermStructure>(ext::make_shared<FlatForward>(d,r,dc));};
 auto vol=[&](Volatility v){return Handle<BlackVolTermStructure>(ext::make_shared<BlackConstantVol>(d,NullCalendar(),v,dc));};
 Handle<Quote> s(ext::make_shared<SimpleQuote>(100.0));
 auto price=[&](const ext::shared_ptr<PricingEngine>& e,const ext::shared_ptr<StrikedTypePayoff>& p,const ext::shared_ptr<Exercise>& x){VanillaOption o(p,x);o.setPricingEngine(e);return o.NPV();};
 auto van=[](Option::Type t,Real k){return ext::make_shared<PlainVanillaPayoff>(t,k);};
 auto eu=[&](int n){return ext::make_shared<EuropeanExercise>(d+n);};
 // density engine: low volatility, high rate, 10 years; against the Fourier engine
 auto hm=ext::make_shared<HestonModel>(ext::make_shared<HestonProcess>(flat(.1),flat(0.),s,.0025,1.,.0025,.01,0.));
 std::cout<<"pdf "<<price(ext::make_shared<AnalyticPDFHestonEngine>(hm,1e-8),van(Option::Call,100),eu(3650))<<" want "<<price(ext::make_shared<AnalyticHestonEngine>(hm,160),van(Option::Call,100),eu(3650))<<"\n";
 // Black-Vasicek with a nearly constant rate, against Black-Scholes
 auto va=ext::make_shared<Vasicek>(.05,.3,.05,1e-6);
 auto p=ext::make_shared<BlackScholesMertonProcess>(s,flat(.03),flat(.05),vol(.2));
 auto bv=ext::make_shared<AnalyticBlackVasicekEngine>(p,va,0.); auto bs=ext::make_shared<AnalyticEuropeanEngine>(p);
 std::cout<<"vasicek dividends "<<price(bv,van(Option::Call,100),eu(365))<<" want "<<price(bs,van(Option::Call,100),eu(365))<<"\n";
 auto dig=ext::make_shared<CashOrNothingPayoff>(Option::Call,100,10);
 std::cout<<"vasicek digital "<<price(bv,dig,eu(365))<<" want "<<price(bs,dig,eu(365))<<"\n";
 auto vc=ext::make_shared<BlackVarianceCurve>(d,std::vector<Date>{d+30,d+365},std::vector<Volatility>{.4,.2},dc,false); vc->enableExtrapolation();
 auto p2=ext::make_shared<BlackScholesMertonProcess>(s,flat(0.),flat(.05),Handle<BlackVolTermStructure>(vc));
 std::cout<<"vasicek term "<<price(ext::make_shared<AnalyticBlackVasicekEngine>(p2,va,0.),van(Option::Call,100),eu(365))<<" want "<<price(ext::make_shared<AnalyticEuropeanEngine>(p2),van(Option::Call,100),eu(365))<<"\n";
 // Longstaff-Schwartz on a digital, with and without control variate
 Handle<Quote> s36(ext::make_shared<SimpleQuote>(36.0)); auto p3=ext::make_shared<BlackScholesMertonProcess>(s36,flat(.01),flat(.06),vol(.2));
 auto be=ext::make_shared<BermudanExercise>(std::vector<Date>{d+90,d+180,d+270,d+360}); auto dp=ext::make_shared<CashOrNothingPayoff>(Option::Put,36,10);
 std::cout<<"digital plain "<<price(MakeMCAmericanEngine<PseudoRandom>(p3).withSteps(4).withSamples(20000).withSeed(42),dp,be)<<" control "<<price(MakeMCAmericanEngine<PseudoRandom>(p3).withSteps(4).withSamples(20000).withSeed(42).withControlVariate(),dp,be)<<"\n";
 // CIR engine with a nearly deterministic rate, with a quanto helper
 auto q=ext::make_shared<FdmQuantoHelper>(*flat(.06),*flat(.02),*vol(.15),.5,1.); auto cir=ext::make_shared<CoxIngersollRossProcess>(1.,1e-4,.06,.06);
 auto pd=van(Option::Put,40);
 std::cout<<"cir plain "<<price(MakeFdCIRVanillaEngine(cir,p3,0.).withTGrid(50).withXGrid(400).withRGrid(20),pd,eu(365))<<" quanto "<<price(MakeFdCIRVanillaEngine(cir,p3,0.).withTGrid(50).withXGrid(400).withRGrid(20).withQuantoHelper(q),pd,eu(365))<<" want "<<price(ext::make_shared<FdBlackScholesVanillaEngine>(p3,q,100,400),pd,eu(365))<<"\n";
 // constant extrapolation at and between the surface's times
 auto m=ext::make_shared<Matrix>(2,2); (*m)[0][0]=(*m)[0][1]=.2; (*m)[1][0]=(*m)[1][1]=.3;
 FixedLocalVolSurface f(d,std::vector<Time>{1.,2.},std::vector<Real>{90.,110.},m,dc);
 std::cout<<"fixed local vol at 130: t=1 "<<f.localVol(1.,130.,true)<<" t=1.001 "<<f.localVol(1.001,130.,true)<<"\n";
}
