#include <ql/quantlib.hpp>
#include <iostream>
#include <iomanip>
using namespace QuantLib;
Date today(8,December,2026);
Handle<Quote> Qh(Real v){return Handle<Quote>(ext::make_shared<SimpleQuote>(v));}
Handle<YieldTermStructure> fl(Real r,DayCounter dc){return Handle<YieldTermStructure>(ext::make_shared<FlatForward>(today,r,dc));}
ext::shared_ptr<HestonProcess> hp(Real s,Real q,Real r,std::array<Real,5> p,DayCounter dc){return ext::make_shared<HestonProcess>(fl(r,dc),fl(q,dc),Qh(s),p[0],p[1],p[2],p[3],p[4]);}
template<class F> void pr(const char*n,F f){std::cout<<n<<" "; try{std::cout<<f();}catch(std::exception&e){std::cout<<"ERR "<<e.what();}std::cout<<"\n";}
int main(){std::cout<<std::unitbuf<<std::setprecision(17); Settings::instance().evaluationDate()=today; DayCounter a360=Actual360(),a365=Actual365Fixed();
 auto C=Option::Call,P=Option::Put; auto pl=[](Option::Type t,Real k){return ext::make_shared<PlainVanillaPayoff>(t,k);}; auto eu=[](Date d){return ext::make_shared<EuropeanExercise>(d);};

 {auto h=hp(120,0,.05,{.09,11.35,.022,.618,-.5},a360); std::vector<Date> f; Time dt=(11./12)/11; for(int i=0;i<12;i++) f.push_back(today+Integer((i*dt+1./12)*365.25)); DiscreteAveragingAsianOption o(Average::Arithmetic,0.,0,f,pl(C,100),eu(f.back()));
  o.setPricingEngine(MakeMCDiscreteArithmeticAPHestonEngine<LowDiscrepancy>(h).withSeed(42).withSteps(48).withSamples(4095).withControlVariate(true)); pr("CV1",[&]{return o.NPV();});}
 {auto h=hp(100,0,.03,{.0175,1.5768,.0398,.5751,-.5711},a365); std::vector<Date> f; for(int i=1;i<=120;i++) f.push_back(today+i*Months); for(Real k:{60.,80.,100.,120.,140.}){DiscreteAveragingAsianOption o(Average::Arithmetic,0.,0,f,pl(C,k),eu(f.back()));
  o.setPricingEngine(MakeMCDiscreteArithmeticAPHestonEngine<LowDiscrepancy>(h).withSeed(42).withSteps(180).withSamples(8191).withControlVariate(true)); pr("CV2",[&]{return o.NPV();}); DiscreteAveragingAsianOption g(Average::Geometric,1.,0,f,pl(C,k),eu(f.back())); g.setPricingEngine(ext::make_shared<AnalyticDiscreteGeometricAveragePriceAsianHestonEngine>(h)); pr("  geo",[&]{return g.NPV();});}}
 std::cout<<"VEC\n"; struct V{Real s,r,v;int l;}; for(V v:{V{1.9,.05,.5,1},{2.,.05,.5,1},{2.1,.05,.5,1},{2.,.02,.1,1},{2.,.18,.3,1},{2.,.0125,.25,2},{2.,.05,.5,2}}){auto pc=ext::make_shared<BlackScholesMertonProcess>(Qh(v.s),fl(0.,a360),fl(v.r,a360),Handle<BlackVolTermStructure>(ext::make_shared<BlackConstantVol>(today,NullCalendar(),v.v,a360))); ContinuousAveragingAsianOption o(Average::Arithmetic,pl(C,2.),eu(today+360*v.l)); o.setPricingEngine(ext::make_shared<ContinuousArithmeticAsianVecerEngine>(pc,Qh(0),today,200,200,-1.,1.)); pr("",[&]{return o.NPV();});}
}
