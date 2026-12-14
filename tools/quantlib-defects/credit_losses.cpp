#include "credit.hpp"
vector<ext::shared_ptr<Basket>> keep; // with any argument, the baskets are freed
int main(int argc, char**){ cout<<setprecision(12);
 vector<Real> h{0.001,0.01,0.02,0.03,0.04,0.05,0.06,0.07,0.08,0.09};
 for(int cs=0;cs<2;cs++){
 vector<Real> n= cs? vector<Real>{100,50,200,80,120,150,60,90,110,40}:vector<Real>(10,100.);
 Setup s(h,n); Date d=TARGET().advance(s.today,Period(60,Months)); vector<Real> rec=cs?vector<Real>{0.4,0.3,0.5,0.4,0.2,0.6,0.4,0.35,0.45,0.1}:vector<Real>(10,0.4);
 W w(10,vector<Real>(1,sqrt(0.05)));
 auto lm=ext::make_shared<GaussianConstantLossLM>(w,rec,LatentModelIntegrationType::GaussianQuadrature,GaussianCopulaPolicy::initTraits());
 vector<pair<string,ext::shared_ptr<DefaultLossModel>>> ms;
 ms.push_back({"lhp",ext::make_shared<GaussianLHPLossModel>(0.05,rec)});
 ms.push_back({"binomial",ext::make_shared<GaussianBinomialLossModel>(lm)});
 ms.push_back({"recursive",ext::make_shared<RecursiveGaussLossModel>(lm,cs?100:1)});
 ms.push_back({"pool",ext::make_shared<IHGaussPoolLossModel>(lm,100)});
 ms.push_back({"saddle",ext::make_shared<SaddlePointLossModel<GaussianCopulaPolicy>>(lm)});
 ms.push_back({"random",ext::make_shared<RandomDefaultLM<GaussianCopulaPolicy>>(lm,rec,100000,1.e-6,2863311530UL)});
 for(auto&m:ms) for(auto t:vector<pair<Real,Real>>{{0.03,0.06},{0.,0.1},{0.1,0.4},{0.,1.}}){ auto b=s.basket(t.first,t.second); if(argc==1) keep.push_back(b); b->setLossModel(m.second);
  cout<<cs<<" "<<m.first<<" "<<t.first<<"-"<<t.second<<" etl "<<safe([&]{return b->expectedTrancheLoss(d);});
  for(Real f:{0.,0.5}) cout<<" over "<<f<<" "<<safe([&]{return b->probOverLoss(d,f);});
  for(Real p:{0.5,0.9,0.99}) cout<<" | "<<p<<" pct "<<safe([&]{return b->percentile(d,p);})<<" es "<<safe([&]{return b->expectedShortfall(d,p);});
  cout<<endl; }
 }
}
