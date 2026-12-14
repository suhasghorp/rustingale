#include <ql/quantlib.hpp>
#include <ql/experimental/credit/all.hpp>
#include <iostream>
#include <iomanip>
using namespace QuantLib; using namespace std;
int main(){ cout<<setprecision(12);
 Date today(15,May,2007); Settings::instance().evaluationDate()=today; DayCounter dc=Actual365Fixed();
 auto flat=[&](Real h){return Handle<DefaultProbabilityTermStructure>(ext::make_shared<FlatHazardRate>(today,h,dc));};
 {
  Handle<DefaultProbabilityTermStructure> h=flat(0.02);
  SpreadedHazardRateCurve a(h,Handle<Quote>(ext::make_shared<SimpleQuote>(0.005)));
  FactorSpreadedHazardRateCurve b(h,Handle<Quote>(ext::make_shared<SimpleQuote>(0.5)));
  for(Time t:{0.5,3.,10.}) cout<<"spreaded "<<t<<" "<<a.survivalProbability(t,true)<<" "<<b.survivalProbability(t,true)<<" "<<a.hazardRate(t,true)<<" "<<b.hazardRate(t,true)<<"\n";
 }
 {
  vector<Handle<Quote>> j{Handle<Quote>(ext::make_shared<SimpleQuote>(0.9))}; vector<Date> jd{today+Period(1,Years)};
  Handle<DefaultProbabilityTermStructure> h(ext::make_shared<FlatHazardRate>(today,0.02,dc));
  Handle<DefaultProbabilityTermStructure> k(ext::make_shared<InterpolatedHazardRateCurve<BackwardFlat>>(vector<Date>{today,today+Period(10,Years)},vector<Rate>{0.02,0.02},dc,TARGET(),j,jd));
  SpreadedHazardRateCurve a(k,Handle<Quote>(ext::make_shared<SimpleQuote>(0.0)));
  cout<<"jump original "<<k->survivalProbability(2.,true)<<" zero spread "<<a.survivalProbability(2.,true)<<"\n";
 }
 vector<Date> ds{today,today+Period(2,Years),today+Period(5,Years)}; vector<Rate> hs{0.01,0.01,0.015};
 {
  auto cir=ext::make_shared<CoxIngersollRoss>(0.02,0.1,0.1,0.02); auto vas=ext::make_shared<Vasicek>(0.02,0.1,0.03,0.01,0.0);
  InterpolatedAffineHazardRateCurve<BackwardFlat> c(ds,hs,dc,cir), v(ds,hs,dc,vas);
  for(Time t:{1.,3.,7.}) cout<<"affine "<<t<<" cir "<<c.survivalProbability(t,true)<<" cond "<<c.conditionalSurvivalProbability(1.,t,0.025,true)<<" model "<<cir->discountBond(0.,t,0.02)<<" vas "<<v.survivalProbability(t,true)<<" model "<<vas->discountBond(0.,t,0.02)<<"\n";
  OneFactorAffineSurvivalStructure s(cir,today,TARGET(),dc);
  cout<<"structure "<<s.survivalProbability(3.,true)<<" density "<<s.defaultDensity(3.,true)<<" hazard "<<s.hazardRate(3.,true)<<"\n";
 }
 Handle<YieldTermStructure> y(ext::make_shared<FlatForward>(today,0.04,dc));
 auto sch=[&](Date from,Frequency f){return Schedule(from,from+Period(5,Years),Period(f),TARGET(),ModifiedFollowing,ModifiedFollowing,DateGeneration::Forward,false);};
 auto show=[&](string n,RiskyAssetSwap&s){cout<<n<<" npv "<<s.NPV()<<" fair "<<s.fairSpread()<<" annuity "<<s.floatAnnuity()<<"\n";};
 { Schedule a=sch(today,Annual); 
  RiskyAssetSwap s(true,100.,a,a,Actual360(),Actual360(),0.01,0.4,y,flat(0.02)); show("same",s);
  RiskyAssetSwap s0(true,100.,a,a,Actual360(),Actual360(),0.01,0.,y,flat(0.02)); show("norecovery",s0);
  RiskyAssetSwap s1(false,100.,a,a,Actual360(),Actual360(),0.01,0.,y,flat(0.02),0.06); show("coupon",s1);
  Schedule f=sch(today+30,Semiannual), b=sch(today+30,Annual);
  RiskyAssetSwap t(true,100.,b,f,Thirty360(Thirty360::BondBasis),Actual360(),0.01,0.4,y,flat(0.02),0.05); show("different",t);
  RiskyAssetSwap t0(true,100.,b,f,Thirty360(Thirty360::BondBasis),Actual360(),0.01,0.,y,flat(0.02),0.05); show("different0",t0);
  auto p=ext::make_shared<RiskyAssetSwap>(s);
  for(Real m:{0.005,0.01,0.02}) for(bool fp:{true,false}){ auto q=ext::make_shared<RiskyAssetSwap>(fp,100.,a,a,Actual360(),Actual360(),0.01,0.4,y,flat(0.02));
   RiskyAssetSwapOption o(q,today+Period(1,Years),m,0.004); cout<<"option market "<<m<<" fixedPayer "<<fp<<" "<<o.NPV()<<"\n";}
  auto q=ext::make_shared<RiskyAssetSwap>(true,100.,a,a,Actual360(),Actual360(),0.01,0.4,y,flat(0.02));
  RiskyAssetSwapOption o(q,today+Period(1,Years),0.01,0.); cout<<"option zero vol "<<o.NPV()<<"\n";
 }
 { vector<ext::shared_ptr<DefaultProbabilityHelper>> hh; RelinkableHandle<YieldTermStructure> yy; yy.linkTo(*y);
  int n=0; for(int t:{3,5,10}) hh.push_back(ext::make_shared<AssetSwapHelper>(Handle<Quote>(ext::make_shared<SimpleQuote>(0.01+0.002*n++)),t*Years,2,TARGET(),1*Years,ModifiedFollowing,Actual360(),1*Years,ModifiedFollowing,Actual360(),0.0,yy));
  PiecewiseDefaultCurve<HazardRate,BackwardFlat> c(today,hh,dc); for(Time t:{1.,4.,8.}) cout<<"bootstrapped "<<t<<" "<<c.survivalProbability(t,true)<<"\n";
  auto cir=ext::make_shared<CoxIngersollRoss>(0.002,0.1,0.02,0.002);
  auto cds=[&](Real s,int t){return ext::make_shared<SpreadCdsHelper>(s,t*Years,0,TARGET(),Quarterly,Following,DateGeneration::TwentiethIMM,Actual360(),0.4,y);};
  vector<ext::shared_ptr<DefaultProbabilityHelper>> ch{cds(0.01,3),cds(0.013,5),cds(0.015,10)};
  PiecewiseDefaultCurve<AffineHazardRate,BackwardFlat> d(today,ch,dc,cir); for(Time t:{1.,4.,8.}) cout<<"affine bootstrapped "<<t<<" "<<d.survivalProbability(t,true)<<"\n";
 }
}
