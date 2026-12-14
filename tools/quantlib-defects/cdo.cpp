#include <ql/quantlib.hpp>
#include <ql/experimental/credit/all.hpp>
#include <cstdio>
using namespace QuantLib;
Date a(31,August,2006); std::vector<ext::shared_ptr<Basket>> keep;
void price(const char*tag,ext::shared_ptr<DefaultLossModel> m,std::vector<double> lam,std::vector<double> nom){
 Schedule sch=MakeSchedule().from(Date(1,September,2006)).to(Date(1,September,2011)).withTenor(3*Months).withCalendar(TARGET());
 Handle<YieldTermStructure> y(ext::make_shared<FlatForward>(a,0.05,Actual360(),Continuous));
 Size n=lam.size(); auto pool=ext::make_shared<Pool>(); std::vector<std::string> ids;
 NorthAmericaCorpDefaultKey key(EURCurrency(),SeniorSec,Period(),1.);
 for(Size i=0;i<n;i++){ ids.push_back("N"+std::to_string(1000+i));
  Handle<DefaultProbabilityTermStructure> p(ext::make_shared<FlatHazardRate>(a,Handle<Quote>(ext::make_shared<SimpleQuote>(lam[i])),ActualActual(ActualActual::ISDA)));
  pool->add(ids[i],Issuer(std::vector<Issuer::key_curve_pair>(1,{key,p})),key);}
 double A[]={0,.03,.06,.1},D[]={.03,.06,.1,1};
 for(int j=0;j<4;j++){
  auto b=ext::make_shared<Basket>(a,ids,nom,pool,A[j],D[j]); keep.push_back(b); b->setLossModel(m);
  SyntheticCDO c(b,Protection::Seller,sch,0.0,0.02,Actual360(),Following);
  c.setPricingEngine(ext::make_shared<MidPointCDOEngine>(y)); double v[6]={c.NPV(),c.premiumValue(),c.protectionValue(),c.fairPremium()*1e4};
  c.setPricingEngine(ext::make_shared<IntegralCDOEngine>(y)); v[4]=c.NPV(); v[5]=c.fairPremium()*1e4;
  printf("%s %d [%.15g, %.15g, %.15g, %.15g, %.15g, %.15g]\n",tag,j,v[0],v[1],v[2],v[3],v[4],v[5]);
 }
}
int main(){ Settings::instance().evaluationDate()=a;
 std::vector<double> l(100,.01),N(100,100.),R(100,.4); auto GQ=LatentModelIntegrationType::GaussianQuadrature;
 struct{double c;int m,z;} d[]={{.1,-1,-1},{.3,-1,-1},{.3,45,5},{.3,5,45},{.3,5,5}};
 for(auto&e:d){ Handle<Quote> q(ext::make_shared<SimpleQuote>(e.c)); char s[50];
  if(e.m<0){ auto g=ext::make_shared<GaussianConstantLossLM>(q,R,GQ,100,0);
   sprintf(s,"IH %g G",e.c); price(s,ext::make_shared<IHGaussPoolLossModel>(g,200,5.,-5.,15),l,N);
   sprintf(s,"HO %g G",e.c); price(s,ext::make_shared<HomogGaussPoolLossModel>(g,200,5.,-5.,15),l,N);
   sprintf(s,"RD %g G",e.c); price(s,ext::make_shared<RandomDefaultLM<GaussianCopulaPolicy>>(g,5000),l,N);
   sprintf(s,"LH %g G",e.c); price(s,ext::make_shared<GaussianLHPLossModel>(q,R),l,N);
  } else { TCopulaPolicy::initTraits t; t.tOrders={e.m,e.z}; auto g=ext::make_shared<TConstantLossLM>(q,R,GQ,100,t);
   sprintf(s,"IH %g %d/%d",e.c,e.m,e.z); price(s,ext::make_shared<IHStudentPoolLossModel>(g,200,5.,-5.,15),l,N);
   sprintf(s,"HO %g %d/%d",e.c,e.m,e.z); price(s,ext::make_shared<HomogTPoolLossModel>(g,200,5.,-5.,15),l,N);
   sprintf(s,"RD %g %d/%d",e.c,e.m,e.z); price(s,ext::make_shared<RandomDefaultLM<TCopulaPolicy>>(g,5000),l,N);
  }}
 // uneven pool
 std::vector<double> l2,N2,R2; for(int i=0;i<20;i++){l2.push_back(.005+.002*i);N2.push_back(50+10*(i%5));R2.push_back(.3+.02*(i%10));}
 Handle<Quote> q(ext::make_shared<SimpleQuote>(.2));
 auto g=ext::make_shared<GaussianConstantLossLM>(q,R2,GQ,20,0);
 price("UN",ext::make_shared<IHGaussPoolLossModel>(g,200,5.,-5.,50),l2,N2);
 price("UL",ext::make_shared<GaussianLHPLossModel>(q,R2),l2,N2);
}
