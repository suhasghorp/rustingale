#include <ql/quantlib.hpp>
#include <ql/experimental/coupons/swapspreadindex.hpp>
#include <iostream>
#include <iomanip>
using namespace QuantLib; using std::vector; using std::cout; using std::endl; using std::setprecision;
using boost::shared_ptr;
#define P(x) cout<<#x<<" = "<<(x)<<endl
typedef Gaussian1dNonstandardSwaptionEngine NE; typedef Gaussian1dFloatFloatSwaptionEngine FE;
void probs(const Instrument&i){ cout<<"   probabilities"; for(auto p:i.result<vector<Real>>("probabilities")) cout<<" "<<p; cout<<endl; }
void basket(const vector<shared_ptr<BlackCalibrationHelper>>&b){ for(auto&j:b){ auto h=ext::dynamic_pointer_cast<SwaptionHelper>(j);
  cout<<"   "<<h->swaption()->exercise()->date(0)<<" | "<<h->underlying()->fixedSchedule().dates().back()<<" | "<<h->underlying()->nominal()<<" "<<h->underlying()->fixedRate()<<" "<<(h->swaption()->type()==Swap::Payer?"P":"R")<<" "<<h->volatility()->value()<<" "<<h->marketValue()<<endl; } }
int main(){ cout<<setprecision(12);
 Date today(30,April,2014); Settings::instance().evaluationDate()=today;
 Handle<YieldTermStructure> y6(ext::make_shared<FlatForward>(today,0.025,Actual365Fixed())), ois(ext::make_shared<FlatForward>(today,0.02,Actual365Fixed()));
 shared_ptr<IborIndex> e6=ext::make_shared<Euribor6M>(y6);
 Handle<SwaptionVolatilityStructure> vol(ext::make_shared<ConstantSwaptionVolatility>(today,TARGET(),ModifiedFollowing,0.2,Actual365Fixed()));
 Date eff=TARGET().advance(today,2*Days), mat=TARGET().advance(eff,5*Years);
 Schedule fs(eff,mat,1*Years,TARGET(),ModifiedFollowing,ModifiedFollowing,DateGeneration::Forward,false), ls(eff,mat,6*Months,TARGET(),ModifiedFollowing,ModifiedFollowing,DateGeneration::Forward,false);
 vector<Date> ex; for(int i=1;i<5;i++) ex.push_back(TARGET().advance(fs[i],-2*Days));
 auto berm=ext::make_shared<BermudanExercise>(ex,false);
 auto gsr=ext::make_shared<Gsr>(y6,vector<Date>(ex.begin(),ex.end()-1),vector<Real>{0.008,0.009,0.010,0.011},0.02,60.0);
 Handle<Quote> oas(ext::make_shared<SimpleQuote>(0.01)), no;
 DayCounter t360=Thirty360(Thirty360::BondBasis);
 auto base=ext::make_shared<EuriborSwapIsdaFixA>(10*Years,y6,ois);
 vector<Real> nf,nl,rates; for(int i=0;i<5;i++){ nf.push_back(1-0.15*i); nl.push_back(1-0.15*i); nl.push_back(1-0.15*i-0.05); rates.push_back(0.025+0.002*i);} 
 for(int t:{1,-1}){ auto sw=ext::make_shared<NonstandardSwap>(Swap::Type(t),nf,nl,fs,rates,t360,ls,e6,vector<Real>(10,1.1),vector<Real>(10,0.001),Actual360(),true,true);
  cout<<"nonstandard "<<t<<endl;
  NonstandardSwaption s(sw,berm);
  s.setPricingEngine(ext::make_shared<NE>(gsr,32,7.0,true,false,no,Handle<YieldTermStructure>(),NE::Digital)); P(s.NPV()); probs(s);
  s.setPricingEngine(ext::make_shared<NE>(gsr,32,7.0,true,false,oas,ois,NE::Naive)); P(s.NPV()); probs(s);
  s.setPricingEngine(ext::make_shared<NE>(gsr,32,7.0,true,false,oas,ois,NE::Digital)); P(s.NPV()); probs(s);
  for(auto bt:{BasketGeneratingEngine::Naive,BasketGeneratingEngine::MaturityStrikeByDeltaGamma}) basket(s.calibrationBasket(base,*vol,bt));
  NonstandardSwaption r(sw,ext::make_shared<RebatedExercise>(*berm,vector<Real>{-0.01,0.008,0.002,0.003},5,TARGET()));
  r.setPricingEngine(ext::make_shared<NE>(gsr,32,7.0,true,false,oas,ois)); P(r.NPV());
  basket(r.calibrationBasket(base,*vol,BasketGeneratingEngine::MaturityStrikeByDeltaGamma));
 }
 { auto v=ext::make_shared<VanillaSwap>(Swap::Payer,100.0,fs,0.025,t360,ls,e6,0.0,Actual360());
   Swaption s(v,ext::make_shared<EuropeanExercise>(ex[1])); NonstandardSwaption n(s); n.setPricingEngine(ext::make_shared<NE>(gsr)); P(n.NPV()); s.setPricingEngine(ext::make_shared<Gaussian1dSwaptionEngine>(gsr)); P(s.NPV()); }
 // float-float
 auto c10=ext::make_shared<EuriborSwapIsdaFixA>(10*Years,y6,ois), c2=ext::make_shared<EuriborSwapIsdaFixA>(2*Years,y6,ois);
 auto spr=ext::make_shared<SwapSpreadIndex>("10-2",c10,c2);
 for(int t:{1,-1}) for(int k=0;k<2;k++){
  cout<<"floatfloat "<<t<<(k?" cms spread":" cms")<<endl;
  vector<Real> n1(5),n2(10); for(int i=0;i<5;i++){n1[i]=1-0.1*i;n2[2*i]=n2[2*i+1]=n1[i];}
  auto sw = k? ext::make_shared<FloatFloatSwap>(Swap::Type(t),n1,n2,fs,spr,t360,ls,e6,Actual360(),true,true,vector<Real>(5,4.0),vector<Real>(5,0.02),vector<Real>(5,0.03),vector<Real>(5,0.0195),vector<Real>(10,1.0),vector<Real>(10,0.001),vector<Real>(10,0.04),vector<Real>())
            : ext::make_shared<FloatFloatSwap>(Swap::Type(t),1.0,1.0,fs,c10,t360,ls,e6,Actual360(),false,false,1.0,0.0,Null<Real>(),Null<Real>(),1.0,0.001);
  FloatFloatSwaption s(sw,berm);
  s.setPricingEngine(ext::make_shared<FE>(gsr,16,7.0,true,false,no,Handle<YieldTermStructure>(),false,FE::Digital)); P(s.NPV()); P(s.result<Real>("underlyingValue")); probs(s);
  s.setPricingEngine(ext::make_shared<FE>(gsr,16,7.0,true,false,oas,ois,true,FE::Naive)); P(s.NPV()); P(s.result<Real>("underlyingValue")); probs(s);
  s.setPricingEngine(ext::make_shared<FE>(gsr,16,7.0,true,true,oas,ois,true,FE::Digital)); P(s.NPV()); P(s.result<Real>("underlyingValue")); probs(s);
  for(auto bt:{BasketGeneratingEngine::Naive,BasketGeneratingEngine::MaturityStrikeByDeltaGamma}) try{ basket(s.calibrationBasket(base,*vol,bt)); }catch(std::exception&e){cout<<"   fails: "<<e.what()<<endl;}
  for(int lag:{0,5,250}){ FloatFloatSwaption r(sw,ext::make_shared<RebatedExercise>(*berm,0.01,lag,TARGET()));
   r.setPricingEngine(ext::make_shared<FE>(gsr,16,7.0,true,false,no,ois,true)); cout<<lag<<" "; P(r.NPV()); }
  // exercise today included
  vector<Date> ex2=ex; ex2.insert(ex2.begin(),today); FloatFloatSwaption q(sw,ext::make_shared<BermudanExercise>(ex2,false));
  for(bool in:{false,true}){ q.setPricingEngine(ext::make_shared<FE>(gsr,16,7.0,true,false,no,ois,in,FE::Naive)); P(q.NPV()); probs(q);} 
 }
}
