#include "credit.hpp"
#include <ql/experimental/credit/basecorrelationstructure.hpp>
#include <ql/math/interpolations/bilinearinterpolation.hpp>
int main(){ cout<<setprecision(12); Date t0(19,March,2013), t1(19,March,2014), d(19,March,2019);
 vector<Real> h{0.001,0.01,0.02,0.03,0.04,0.05,0.06,0.07,0.08,0.09}, n(10,100.), rec(10,0.4); n[1]=50;
 cout<<"-- basket after the default of the first name, recovery 0.4\n";
 { Settings::instance().evaluationDate()=t1; auto key=NorthAmericaCorpDefaultKey(EURCurrency(),SeniorSec,Period(),1.);
   for(Seniority ev:{SeniorSec,NoSeniority}){ auto pool=ext::make_shared<Pool>(); vector<string> nm; vector<Handle<DefaultProbabilityTermStructure>> ts;
    for(int i=0;i<10;i++){ ts.emplace_back(ext::make_shared<FlatHazardRate>(t1,h[i],Actual365Fixed())); nm.push_back("Acme"+to_string(i)); DefaultEventSet evs; if(i==0) evs.insert(ext::make_shared<BankruptcyEvent>(Date(19,September,2013),EURCurrency(),ev,Date(19,October,2013),0.4)); pool->add(nm[i],Issuer(vector<Issuer::key_curve_pair>(1,make_pair(key,ts[i])),evs),key);} 
    cout<<"event seniority "<<(ev==NoSeniority?"none":"same")<<"\n";
    for(auto tr:vector<pair<Real,Real>>{{0.,0.1},{0.1,0.4},{0.03,0.06}}){ Basket b(t0,nm,n,pool,tr.first,tr.second);
      b.setLossModel(ext::make_shared<GaussianLHPLossModel>(0.05,vector<Real>(b.remainingSize(t1),0.4)));
      cout<<tr.first<<"-"<<tr.second<<" settled "<<b.settledLoss(t1)<<" remaining notional "<<b.remainingNotional(t1)<<" attach "<<b.remainingAttachmentAmount(t1)<<" detach "<<b.remainingDetachmentAmount(t1)<<" etl "<<safe([&]{return b.expectedTrancheLoss(d);})<<"\n"; if(tr.first==0.){ cout<<" notionals"; for(Real x:b.remainingNotionals(t1)) cout<<" "<<x; cout<<"\n probabilities"; for(Real x:b.remainingProbabilities(d)) cout<<" "<<x; cout<<"\n"; } } } }
 cout<<"-- random default model\n";
 { Setup s(h,vector<Real>(10,100.)); W w(10,vector<Real>(1,sqrt(0.05))); auto lm=ext::make_shared<GaussianConstantLossLM>(w,rec,LatentModelIntegrationType::GaussianQuadrature,GaussianCopulaPolicy::initTraits());
   auto b=s.basket(0.,1.); auto m=ext::make_shared<GaussianRandomDefaultLM>(lm,20000); b->setLossModel(m); Real tot=0; for(Size k=1;k<=10;k++){ Real a=0; for(Real x:b->probsBeingNthEvent(k,d)) a+=x; cout<<"nth "<<k<<" sum over names "<<a<<" at least "<<b->probAtLeastNEvents(k,d)<<"\n"; }
   cout<<"own correlation "<<b->defaultCorrelation(d,9,9)<<"\n";
   for(Real p:{0.,0.5,0.99,1.}) cout<<"percentile "<<p<<" "<<safe([&]{return b->percentile(d,p);})<<" shortfall "<<safe([&]{return b->expectedShortfall(d,p);})<<"\n"; 
   auto before=b->expectedTrancheLoss(d); Settings::instance().evaluationDate()=Date(19,March,2016); cout<<"before "<<before<<" two years later "<<safe([&]{return b->expectedTrancheLoss(d);}); 
   auto b2=s.basket(0.,1.); auto m2=ext::make_shared<GaussianRandomDefaultLM>(lm,20000); b2->setLossModel(m2); cout<<" new model then "<<safe([&]{return b2->expectedTrancheLoss(d);})<<"\n"; }
 cout<<"-- spot recovery, expected loss p(1-R)\n";
 { Setup s(vector<Real>(2,0.05),vector<Real>(2,100.)); for(int k=0;k<2;k++){ W w; for(int i=0;i<2;i++) w.push_back(k?vector<Real>{0.3,0.4}:vector<Real>{0.5}); for(int i=0;i<2;i++) w.push_back(k?vector<Real>{0.5,-0.2}:vector<Real>{0.3});
   auto sp=ext::make_shared<GaussianSpotLossLM>(w,vector<Real>(2,0.4),2.2,LatentModelIntegrationType::GaussianQuadrature); auto b=s.basket(0.,1.); sp->resetBasket(b); Real p=b->probabilities(d)[0]; Real el=0,H=0.1; auto g=[](Real x){return exp(-x*x/2)/sqrt(2*M_PI);}; // expectedLoss() does not compile
   if(!k) for(Real x=-8;x<=8;x+=H) el+=H*g(x)*sp->conditionalDefaultProbability(d,0,{x})*(1-sp->expCondRecovery(d,0,{x}));
   else for(Real x=-8;x<=8;x+=H) for(Real y=-8;y<=8;y+=H) el+=H*H*g(x)*g(y)*sp->conditionalDefaultProbability(d,0,{x,y})*(1-sp->expCondRecovery(d,0,{x,y}));
   cout<<k+1<<" factors: "<<el<<" instead of "<<p*0.6<<"\n"; } }
 cout<<"-- base correlation\n";
 { Settings::instance().evaluationDate()=t1; auto q=[](Real x){return Handle<Quote>(ext::make_shared<SimpleQuote>(x));};
   vector<Period> tn{1*Years,5*Years}; vector<Real> lv{0.03,0.06}; vector<vector<Handle<Quote>>> c{{q(0.1),q(0.2)},{q(0.3),q(0.4)}};
   BaseCorrelationTermStructure<BilinearInterpolation> ts(0,TARGET(),Unadjusted,tn,lv,c,Actual365Fixed()); cout<<"rows: (0.1,0.2),(0.3,0.4); 1y 6% "<<ts.correlation(t1+1*Years,0.06)<<" 5y 3% "<<ts.correlation(t1+5*Years,0.03)<<"\n";
   cout<<"outside, 20y 50%, no extrapolation: "<<safe([&]{return ts.correlation(t1+20*Years,0.5);})<<"\n";
   cout<<"correlations above one accepted: "<<safe([&]{vector<vector<Handle<Quote>>> c2{{q(1.1),q(1.2)},{q(1.3),q(1.4)}}; BaseCorrelationTermStructure<BilinearInterpolation> t2(0,TARGET(),Unadjusted,tn,lv,c2,Actual365Fixed()); return t2.correlation(t1+1*Years,0.03);})<<"\n";
   cout<<"decreasing loss levels: "<<safe([&]{ vector<Real> l2{0.06,0.03}; BaseCorrelationTermStructure<BilinearInterpolation> t2(0,TARGET(),Unadjusted,tn,l2,c,Actual365Fixed()); return t2.correlation(t1+1*Years,0.03);})<<"\n"; }
 cout<<"-- conventional recoveries\n"; for(int i=0;i<=5;i++) cout<<i<<" "<<safe([&]{return RecoveryRateQuote::conventionalRecovery(Seniority(i));})<<"\n";
 cout<<"-- recursive, all recoveries 1\n"; { Setup s(h,vector<Real>(10,100.)); W w(10,vector<Real>(1,sqrt(0.05))); auto lm=ext::make_shared<GaussianConstantLossLM>(w,vector<Real>(10,1.),LatentModelIntegrationType::GaussianQuadrature,GaussianCopulaPolicy::initTraits()); auto b=s.basket(0.,1.); b->setLossModel(ext::make_shared<RecursiveGaussLossModel>(lm)); cout<<safe([&]{return b->expectedTrancheLoss(d);})<<"\n"; }
}
