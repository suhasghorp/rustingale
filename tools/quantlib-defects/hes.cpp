#include <ql/quantlib.hpp>
#include <iostream>
#include <iomanip>
using namespace QuantLib;
Date today(15,May,2025);
Handle<Quote> Qh(Real v){return Handle<Quote>(ext::make_shared<SimpleQuote>(v));}
Handle<YieldTermStructure> fl(Real r,DayCounter dc){return Handle<YieldTermStructure>(ext::make_shared<FlatForward>(today,r,dc));}
ext::shared_ptr<HestonProcess> hp(Real s,Real q,Real r,std::array<Real,5> p,DayCounter dc){return ext::make_shared<HestonProcess>(fl(r,dc),fl(q,dc),Qh(s),p[0],p[1],p[2],p[3],p[4]);}
template<class F> void pr(const char*n,F f){std::cout<<n<<" "; try{std::cout<<f();}catch(std::exception&e){std::cout<<"ERR "<<e.what();}std::cout<<"\n";}
int main(){std::cout<<std::unitbuf<<std::setprecision(17); Settings::instance().evaluationDate()=today; DayCounter a360=Actual360(),a365=Actual365Fixed();
 auto C=Option::Call,P=Option::Put; auto pl=[](Option::Type t,Real k){return ext::make_shared<PlainVanillaPayoff>(t,k);}; auto eu=[](Date d){return ext::make_shared<EuropeanExercise>(d);};
 std::cout<<"FWD resets\n";
 std::array<Real,5> A{.09,11.35,.022,.618,-.5},B{.060025,1.0,.08,.39,-.93},D{.04,.5,.04,1.0,.5};
 for(auto p:{A,B,D}) for(int rd:{0,1,2,7,30,90,182,300}) for(auto t:{C,P}){ ForwardVanillaOption o(1.0,today+rd,pl(t,0.0),eu(today+365));
  auto h=hp(100,.03,.005,p,a360); o.setPricingEngine(ext::make_shared<AnalyticHestonForwardEuropeanEngine>(h)); std::cout<<p[0]<<" "<<rd<<" "<<(t==C?"C ":"P "); pr("",[&]{return o.NPV();}); if(t==C) pr("   P1,P2",[&]{std::cout<<o.result<Real>("P1Hat")<<" ";return o.result<Real>("P2Hat");});}
 std::cout<<"FWD kappahat<=0\n"; for(Real k:{.5,.3}){ForwardVanillaOption o(1.0,today+182,pl(C,0.0),eu(today+365)); o.setPricingEngine(ext::make_shared<AnalyticHestonForwardEuropeanEngine>(hp(100,.03,.005,{.04,k,.04,1.0,.5},a360))); pr("",[&]{return o.NPV();});}
 std::cout<<"FWD mon\n"; for(Real m:{.8,1.,1.2}) for(auto t:{C,P}){ForwardVanillaOption o(m,today+184,pl(t,0.0),eu(today+365)); o.setPricingEngine(ext::make_shared<AnalyticHestonForwardEuropeanEngine>(hp(100,.03,.005,A,a360))); pr("",[&]{return o.NPV();});}
 std::cout<<"CONT\n"; std::array<Real,5> K1{.09,1.15,.348,.39,-.64},K2{.09,2.,.09,1.,-.3},K3{.09,1.15,.0348,.39,-.64};
 for(auto p:{K1,K2,K3}) for(int d:{30,73,548,1095}) for(auto t:{C,P}){ContinuousAveragingAsianOption o(Average::Geometric,pl(t,95),eu(today+d)); o.setPricingEngine(ext::make_shared<AnalyticContinuousGeometricAveragePriceAsianHestonEngine>(hp(100,.02,.05,p,a365))); std::cout<<p[3]<<" "<<d<<" "; pr("",[&]{return o.NPV();});}
 std::cout<<"DISC\n"; for(auto p:{K1,K2,K3}) for(int d:{30,91,365,1095}) for(auto t:{C,P}) for(int past:{0,3}){ std::vector<Date> f; for(int i=d/30-1;i>=0;i--) f.push_back(today+d-30*i); DiscreteAveragingAsianOption o(Average::Geometric,past?95*100*105.:1.,past,f,pl(t,95),eu(today+d)); o.setPricingEngine(ext::make_shared<AnalyticDiscreteGeometricAveragePriceAsianHestonEngine>(hp(100,.02,.05,p,a365))); std::cout<<p[3]<<" "<<d<<" "<<past<<" ";pr("",[&]{return o.NPV();});}
 std::cout<<"DISC kappa^2=2sigma^2\n"; for(Real k:{sqrt(2.)*.39-1e-6,sqrt(2.)*.39,sqrt(2.)*.39+1e-6}){ std::vector<Date> f; for(int i=11;i>=0;i--) f.push_back(today+365-30*i); DiscreteAveragingAsianOption o(Average::Geometric,1.,0,f,pl(C,95),eu(today+365)); o.setPricingEngine(ext::make_shared<AnalyticDiscreteGeometricAveragePriceAsianHestonEngine>(hp(100,.02,.05,{.09,k,.0348,.39,-.64},a365))); pr("",[&]{return o.NPV();});}
 std::cout<<"VECER vs Levy, dense FD\n";
 for(Real q:{0.,.03,.05,.08}) for(int start:{0,60}) for(auto t:{C,P}) { auto pc=ext::make_shared<BlackScholesMertonProcess>(Qh(2.),fl(q,a360),fl(.05,a360),Handle<BlackVolTermStructure>(ext::make_shared<BlackConstantVol>(today,NullCalendar(),.3,a360)));
  ContinuousAveragingAsianOption o(Average::Arithmetic,pl(t,2.),eu(today+360)); std::cout<<q<<" "<<start<<" ";
  for(int n:{200,800}){o.setPricingEngine(ext::make_shared<ContinuousArithmeticAsianVecerEngine>(pc,Qh(0),today+start,n,n,-1.,1.)); pr("",[&]{return o.NPV();});}
  std::vector<Date> f; for(int i=start;i<=360;i++) f.push_back(today+i); DiscreteAveragingAsianOption dd(Average::Arithmetic,0.,0,f,pl(t,2.),eu(today+360)); dd.setPricingEngine(ext::make_shared<TurnbullWakemanAsianEngine>(pc)); pr("    TW",[&]{return dd.NPV();});
  dd.setPricingEngine(MakeMCDiscreteArithmeticAPEngine<PseudoRandom>(pc).withSamples(40000).withSeed(1).withControlVariate()); pr("    MC",[&]{return dd.NPV();});}
}
