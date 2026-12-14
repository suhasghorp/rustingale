#include "credit.hpp"
#include <ql/experimental/credit/cdo.hpp>
#include <ql/experimental/credit/onefactorgaussiancopula.hpp>
#include <ql/experimental/credit/onefactorstudentcopula.hpp>
#include <ql/experimental/credit/randomdefaultmodel.hpp>
int main(){ cout<<setprecision(12);
 vector<Real> h{0.001,0.01,0.02,0.03,0.04,0.05,0.06,0.07,0.08,0.09}; vector<Real> n{100,50,200,80,120,150,60,90,110,40};
 Setup s(h,n); Handle<Quote> c(ext::make_shared<SimpleQuote>(0.3)); Handle<Quote> c6(ext::make_shared<SimpleQuote>(0.6));
 auto cops=[&](Handle<Quote> q,Real mx,Size st){ return vector<pair<string,ext::shared_ptr<OneFactorCopula>>>{{"gg",ext::make_shared<OneFactorGaussianCopula>(q,mx,st)},{"tt",ext::make_shared<OneFactorStudentCopula>(q,5,4,mx,st)},{"gt",ext::make_shared<OneFactorGaussianStudentCopula>(q,5,mx,st)},{"tg",ext::make_shared<OneFactorStudentGaussianCopula>(q,4,mx,st)}}; };
 for(auto q:{c,c6}) for(auto&x:cops(q,10.,200)){ cout<<x.first<<" "<<q->value(); for(Real y:{-4.,-1.5,-0.2,1.}) cout<<" F("<<y<<") "<<x.second->cumulativeY(y); for(Real p:{0.01,0.2}) cout<<" inv "<<x.second->inverseCumulativeY(p)<<" cond "<<x.second->conditionalProbability(p,-1.)<<" int "<<x.second->integral(p); cout<<" moments "<<safe([&]{return x.second->checkMoments(0.1);})<<"\n"; }
 for(auto&x:cops(c,5.,50)) cout<<"default range "<<x.first<<" integral "<<x.second->integral(0.2)<<"\n";
 for(Real r:{-0.1}) cout<<"negative correlation "<<safe([&]{return OneFactorGaussianCopula(Handle<Quote>(ext::make_shared<SimpleQuote>(r))).conditionalProbability(0.2,0.5);})<<"\n";
 Handle<YieldTermStructure> y(ext::make_shared<FlatForward>(s.today,0.04,Actual365Fixed()));
 Schedule sch(s.today,s.today+Period(5,Years),Period(Quarterly),TARGET(),Following,Following,DateGeneration::Forward,false);
 for(auto&x:cops(c,10.,400)) for(auto t:vector<pair<Real,Real>>{{0,0.1},{0.1,0.25}}){ if(x.first!="gg"&&x.first!="tt") continue;
  CDO cdo(t.first,t.second,n,s.ts,Handle<OneFactorCopula>(x.second),true,sch,0.05,Actual360(),0.4,0.,y,200,Period(3,Months));
  cout<<"CDO "<<x.first<<" "<<t.first<<" npv "<<cdo.NPV()<<" premium "<<cdo.premiumValue()<<" protection "<<cdo.protectionValue()<<" fair "<<cdo.fairPremium()<<"\n"; }
 { auto key=NorthAmericaCorpDefaultKey(EURCurrency(),SeniorSec,Period(),1.);
   GaussianRandomDefaultModel m(s.pool,vector<DefaultProbKey>(10,key),Handle<OneFactorCopula>(ext::make_shared<OneFactorGaussianCopula>(c)),1e-10,42);
   for(int k=0;k<4;k++){ m.nextSequence(20.); cout<<"times"; for(auto&nm:s.pool->names()) cout<<" "<<s.pool->getTime(nm); cout<<"\n"; } }
 { vector<Real> v{60,30,120,48,72}, p{0.1,0.2,0.05,0.3,0.15};
   LossDistBucketing b(33,330.); auto d=b(v,p); cout<<"bucketing"; for(Size i=0;i<12;i++) cout<<" "<<d.average(i)<<":"<<d.density(i)*d.dx(i); cout<<" ev "<<d.expectedValue()<<" conf .9 "<<d.confidenceLevel(0.9)<<"\n";
   LossDistHomogeneous hh(33,330.); auto e=hh(30.,p); cout<<"homog"; for(Size i=0;i<16;i++) cout<<" "<<e.density(i)*e.dx(i); cout<<"\n";
   LossDistBinomial bi(33,330.); cout<<"binomial "<<safe([&]{auto q=bi(5,30.,0.1); ostringstream o; for(Size i=0;i<16;i++) o<<" "<<q.density(i)*q.dx(i); return o.str();})<<"\n";
   LossDistMonteCarlo mc(33,330.,100000,42); auto f=mc(v,p); cout<<"mc"; for(Size i=0;i<12;i++) cout<<" "<<f.density(i)*f.dx(i); cout<<"\n";
   cout<<"n events"; for(int i=0;i<6;i++) cout<<" "<<LossDist::probabilityOfNEvents(i,p)<<" "<<LossDist::probabilityOfAtLeastNEvents(i,p); cout<<"\n";
   Distribution c1=hh(30.,p), c2=hh(30.,vector<Real>{0.5,0.5}); auto cv=ManipulateDistribution::convolve(c1,c2); Real tot=0; for(Size i=0;i<cv.size();i++) tot+=cv.density(i)*cv.dx(i); cout<<"convolve total "<<tot; for(Size i=0;i<10;i++) cout<<" "<<cv.density(i)*cv.dx(i); cout<<"\n";
   auto g=hh(30.,p); cout<<"ES "; for(Real q:{0.,0.3,0.5,0.9}) cout<<" "<<q<<":"<<safe([&]{auto z=hh(30.,p);return z.expectedShortfall(q);}); cout<<"\n"; cout<<"cumdens(5) "<<safe([&]{auto z=hh(30.,p);return z.cumulativeDensity(5.);})<<"\n"; }
}
