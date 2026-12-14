#include <ql/quantlib.hpp>
#include <ql/experimental/credit/all.hpp>
#include <cstdio>
using namespace QuantLib;
template<class P> void run(const char*tag,typename P::initTraits ini,double corr,std::vector<double> lam,Protection::Side side){
 Date a(31,August,2006); Settings::instance().evaluationDate()=a; DayCounter dc=Actual365Fixed();
 Schedule sch=MakeSchedule().from(Date(1,September,2006)).to(Date(1,September,2011)).withTenor(3*Months).withCalendar(TARGET());
 Handle<YieldTermStructure> y(ext::make_shared<FlatForward>(a,0.05,dc,Continuous));
 Size n=lam.size(); auto pool=ext::make_shared<Pool>(); std::vector<std::string> ids;
 NorthAmericaCorpDefaultKey key(EURCurrency(),SeniorSec,Period(),1.);
 for(Size i=0;i<n;i++){ ids.push_back("N"+std::to_string(i));
  Handle<DefaultProbabilityTermStructure> p(ext::make_shared<FlatHazardRate>(a,Handle<Quote>(ext::make_shared<SimpleQuote>(lam[i])),dc));
  pool->add(ids[i],Issuer(std::vector<Issuer::key_curve_pair>(1,{key,p})),key);}
 auto b=ext::make_shared<Basket>(a,ids,std::vector<Real>(n,100.0/n),pool,0.,1.);
 ext::shared_ptr<DefaultLossModel> m(new ConstantLossModel<P>(Handle<Quote>(ext::make_shared<SimpleQuote>(corr)),std::vector<Real>(n,0.4),LatentModelIntegrationType::GaussianQuadrature,n,ini));
 b->setLossModel(m);
 for(Size i=1;i<=n;i++){ NthToDefault d(b,i,side,sch,0.0,0.02,Actual360(),1000.,true);
  d.setPricingEngine(ext::make_shared<IntegralNtdEngine>(1*Weeks,y));
  printf("%s %g %d: [%.17g, %.17g, %.17g, %.17g],\n",tag,corr,(int)i,d.NPV(),d.premiumLegNPV(),d.protectionLegNPV(),d.fairPremium());}
 printf("%s p3 %.17g dc %.17g\n",tag,b->probAtLeastNEvents(3,Date(1,September,2009)),b->defaultCorrelation(Date(1,September,2009),0,1));
}
int main(){
 std::vector<double> l(10,0.01);
 for(double c:{0.0,0.3,0.6}) run<GaussianCopulaPolicy>("G",0,c,l,Protection::Seller);
 TCopulaPolicy::initTraits t; t.tOrders={5,5}; run<TCopulaPolicy>("T",t,0.3,l,Protection::Seller);
 run<GaussianCopulaPolicy>("H",0,0.3,{0.005,0.01,0.02,0.04},Protection::Buyer);
 CumulativeBehrensFisher f({5,45},{0.4,0.7}); InverseCumulativeBehrensFisher g({5,45},{0.4,0.7},1e-12);
 for(double x:{-3.,-0.5,0.2,2.}) printf("F %g %.17g %.17g\n",x,f(x),f.density(x));
 for(double x:{0.001,0.3,0.9}) printf("I %g %.17g\n",x,g(x));
}
