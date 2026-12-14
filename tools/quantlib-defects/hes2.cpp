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

 std::array<Real,5> K1{.09,1.15,.348,.39,-.64},K2{.09,2.,.09,1.,-.3},K3{.09,1.15,.0348,.39,-.64};
 std::cout<<"single fixing vs vanilla\n"; for(auto p:{K1,K2,K3}) for(int y:{1,3,5,10,20}){ auto h=hp(100,.02,.05,p,a365); Date e=today+365*y; DiscreteAveragingAsianOption o(Average::Geometric,1.,0,{e},pl(C,95),eu(e)); o.setPricingEngine(ext::make_shared<AnalyticDiscreteGeometricAveragePriceAsianHestonEngine>(h)); VanillaOption v(pl(C,95),eu(e)); v.setPricingEngine(ext::make_shared<AnalyticHestonEngine>(ext::make_shared<HestonModel>(h),192)); std::cout<<p[2]<<" "<<y<<" ";pr("",[&]{std::cout<<v.NPV()<<" ";return o.NPV();});}
 std::cout<<"continuous vs daily-ish discrete\n"; for(auto p:{K1,K2,K3}) for(int y:{1,3,5,10,20}){ auto h=hp(100,.02,.05,p,a365); Date e=today+365*y; std::vector<Date> f; for(int i=0;i<=365*y;i+=5) f.push_back(today+i); DiscreteAveragingAsianOption o(Average::Geometric,1.,0,f,pl(C,95),eu(e)); o.setPricingEngine(ext::make_shared<AnalyticDiscreteGeometricAveragePriceAsianHestonEngine>(h)); std::cout<<p[2]<<" "<<y<<" D "; pr("",[&]{return o.NPV();});
  for(int cut:{50,100,200}){ContinuousAveragingAsianOption c(Average::Geometric,pl(C,95),eu(e)); c.setPricingEngine(ext::make_shared<AnalyticContinuousGeometricAveragePriceAsianHestonEngine>(h,cut)); std::cout<<"   C"<<cut; pr("",[&]{return c.NPV();});}}
}
