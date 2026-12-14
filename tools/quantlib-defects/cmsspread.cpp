#include <ql/quantlib.hpp>
#include <ql/experimental/coupons/lognormalcmsspreadpricer.hpp>
#include <ql/experimental/coupons/cmsspreadcoupon.hpp>
#include <iostream>
#include <iomanip>
using namespace QuantLib;
int main(){
  std::cout<<std::setprecision(16);
  Date ref(23,February,2018); Settings::instance().evaluationDate()=ref;
  Handle<YieldTermStructure> y(ext::make_shared<FlatForward>(ref,0.02,Actual365Fixed()));
  Handle<Quote> rev(ext::make_shared<SimpleQuote>(0.01)), cor(ext::make_shared<SimpleQuote>(0.6));
  auto i10=ext::make_shared<EuriborSwapIsdaFixA>(10*Years,y,y), i2=ext::make_shared<EuriborSwapIsdaFixA>(2*Years,y,y);
  auto run=[&](const char*n,Handle<SwaptionVolatilityStructure> v,Real g1,Real g2,Real g,Real s,std::vector<std::pair<Real,Real>> ks){
    auto p=ext::make_shared<LognormalCmsSpreadPricer>(ext::make_shared<LinearTsrPricer>(v,rev,y),cor);
    auto ix=ext::make_shared<SwapSpreadIndex>("x",i10,i2,g1,g2);
    std::cout<<n<<" "<<ix->name()<<"\n";
    for(auto k:ks){ CappedFlooredCmsSpreadCoupon c(Date(23,February,2029),10000.,Date(23,February,2028),Date(23,February,2029),2,ix,g,s,k.first,k.second,Date(),Date(),Actual360());
      c.setPricer(p); std::cout<<k.first<<" "<<k.second<<" "<<c.rate()<<"\n"; }
    CmsSpreadCoupon c(Date(23,February,2029),10000.,Date(23,February,2028),Date(23,February,2029),2,ix,g,s,Date(),Date(),Actual360()); c.setPricer(p);c.rate();
    std::cout<<"prices "<<p->swapletPrice()<<" "<<p->capletPrice(0.005)<<" "<<p->floorletPrice(0.005)<<"\n";
  };
  auto flat=[&](Real v,VolatilityType t,Real s){return Handle<SwaptionVolatilityStructure>(ext::make_shared<ConstantSwaptionVolatility>(ref,TARGET(),Following,v,Actual365Fixed(),t,s));};
  Real N=Null<Real>();
  std::vector<std::pair<Real,Real>> ks={{0.01,N},{N,0.005},{N,0.0},{0.002,-0.004},{-0.002,N}};
  run("ln",flat(0.2,ShiftedLognormal,0.0),1,-1,1,0,ks);
  run("sln",flat(0.1,ShiftedLognormal,0.01),1,-1,1,0,ks);
  run("n",flat(0.0075,Normal,0.0),1,-1,1,0,ks);
  run("geared",flat(0.1,ShiftedLognormal,0.01),1.5,-0.5,2,0.001,ks);
  run("neg gearing",flat(0.1,ShiftedLognormal,0.01),1,-1,-1,0.02,ks);
  std::vector<Period> ot={1*Years,20*Years}, st={2*Years,10*Years};
  Matrix vols(2,2,0.1), sh(2,2); sh[0][0]=sh[1][0]=0.03; sh[0][1]=sh[1][1]=0.01;
  Handle<SwaptionVolatilityStructure> m(ext::make_shared<SwaptionVolatilityMatrix>(ref,TARGET(),Following,ot,st,vols,Actual365Fixed(),true,ShiftedLognormal,sh));
  run("matrix",m,1,-1,1,0,{{0.03,N},{N,0.025},{0.01,N},{N,0.005},{N,-0.004},{N,-0.03}});
}
