#include <ql/quantlib.hpp>
#include <ql/experimental/volatility/all.hpp>
#include <iostream>
#include <iomanip>
using namespace QuantLib;
#define TRY(x) try { std::cout<<" "<<(x); } catch(std::exception&e){std::cout<<" ERR("<<e.what()<<")";}
int main() {
  std::cout<<std::setprecision(15);
  Date today(15,May,2023); Settings::instance().evaluationDate()=today;
  DayCounter dc=Actual365Fixed(); Calendar cal=TARGET();
  std::vector<Period> ten{6*Months,1*Years,2*Years,3*Years,5*Years,7*Years,10*Years};
  std::vector<Real> v{0.20,0.225,0.23,0.22,0.2,0.18,0.165};
  std::vector<Handle<Quote>> q; for(Real x:v) q.push_back(Handle<Quote>(ext::make_shared<SimpleQuote>(x)));
  auto c=ext::make_shared<AbcdAtmVolCurve>(0,cal,ten,q);
  std::cout<<"abcd "; TRY(c->a()) TRY(c->b()) TRY(c->c()) TRY(c->d()) TRY(c->rmsError()) TRY(c->maxError()) std::cout<<"\nk"; for(Real x:c->k()) std::cout<<" "<<x;
  std::cout<<"\n";
  for (Time t:{0.25,0.5041095890410959,0.75,1.5,4.0,9.0,9.99,11.0}) {std::cout<<"t "<<t; TRY(c->atmVol(t,true)) TRY(c->atmVariance(t,true)) std::cout<<"\n";}
  for (auto p:{3*Months,18*Months}) {std::cout<<p; TRY(c->atmVol(p,true)) TRY(c->atmVol(cal.advance(today,p)))std::cout<<"\n";}
  std::vector<bool> inc{true,true,false,true,true,true,false};
  auto c2=ext::make_shared<AbcdAtmVolCurve>(0,cal,ten,q,inc);
  std::cout<<"partial "; TRY(c2->a()) TRY(c2->b()) TRY(c2->c()) TRY(c2->d()) TRY(c2->rmsError()) TRY(c2->maxError()) TRY(c2->atmVol(2*Years)) TRY(c2->atmVol(8*Years)) TRY(c2->atmVol(10*Years)) TRY(c2->maxDate()) std::cout<<" n="<<c2->optionTenorsInInterpolation().size();
  Settings::instance().evaluationDate()=today+1; std::cout<<" n="<<c2->optionTenorsInInterpolation().size(); Settings::instance().evaluationDate()=today; std::cout<<" n="<<c2->optionTenorsInInterpolation().size()<<"\n";
  // Sabr surface
  Handle<YieldTermStructure> fwd(ext::make_shared<FlatForward>(today,0.03,dc));
  auto idx=ext::make_shared<Euribor6M>(fwd);
  std::vector<Period> ot{1*Years,3*Years,7*Years};
  std::vector<Spread> sp{-0.015,-0.01,-0.005,0.0,0.005,0.01,0.02};
  std::vector<std::vector<Real>> vs{{0.09,0.05,0.02,0.0,-0.005,-0.004,0.003},{0.07,0.04,0.015,0.0,-0.008,-0.01,-0.006},{0.05,0.03,0.012,0.0,-0.007,-0.011,-0.012}};
  std::vector<std::vector<Handle<Quote>>> vq; for(auto&r:vs){vq.emplace_back(); for(Real x:r) vq.back().push_back(Handle<Quote>(ext::make_shared<SimpleQuote>(x)));}
  auto s=ext::make_shared<SabrVolSurface>(idx,Handle<BlackAtmVolCurve>(c),ot,sp,vq);
  for (Period p:{1*Years,2*Years,30*Months,5*Years}) {
    Date d=s->optionDateFromTenor(p); std::cout<<"sabr "<<p<<" idx "<<io::iso_date(d)<<" cal "<<io::iso_date(s->VolatilityTermStructure::optionDateFromTenor(p));
    try { auto sec=s->smileSection(d,false); auto x=ext::dynamic_pointer_cast<SabrInterpolatedSmileSection>(sec);
      std::cout<<" sec "<<io::iso_date(sec->exerciseDate())<<" atm "<<sec->atmLevel(); for(Real k:{0.01,0.02,0.03,0.04,0.06}) std::cout<<" "<<sec->volatility(k); std::cout<<" p "<<x->alpha()<<" "<<x->beta()<<" "<<x->nu()<<" "<<x->rho()<<" rms "<<x->rmsError();
      std::cout<<" atmVol"; TRY(s->atmVol(d)) TRY(c->atmVol(d)); } catch(std::exception&e){std::cout<<" ERR "<<e.what();}
    try { std::cout<<" byperiod "<<io::iso_date(s->smileSection(p,false)->exerciseDate()); } catch(std::exception&e){std::cout<<" ERR "<<e.what();}
    std::cout<<" spreads"; for(Real x:s->volatilitySpreads(d)) std::cout<<" "<<x; std::cout<<"\n";
  }
  int bad=0,all=0; std::string first; for(Date d=today+1; d<today+3000; ++d) if(cal.isBusinessDay(d)){++all; Time t=s->timeFromReference(d); if (Date(today+BigInteger(t*365.0)*Days)!=d){ if(!bad) { std::ostringstream o; o<<io::iso_date(d); first=o.str();} ++bad;}}
  std::cout<<"truncated "<<bad<<" of "<<all<<" first "<<first<<"\n";
  // noarb
  std::vector<Rate> K{0.015,0.02,0.025,0.03,0.035,0.04,0.05}; std::vector<Real> V{0.42,0.36,0.32,0.30,0.29,0.288,0.295};
  NoArbSabrInterpolatedSmileSection n(today+5*Years,0.03,K,false,0.30,V,0.05,0.5,0.4,0.0,false,true,false,false);
  std::cout<<"noarb "; TRY(n.alpha()) TRY(n.beta()) TRY(n.nu()) TRY(n.rho()) TRY(n.rmsError()) TRY(n.maxError()) TRY(n.minStrike()) TRY(n.maxStrike()) TRY(n.atmLevel())
  for(Real k:{0.01,0.0275,0.03,0.06}) {TRY(n.volatility(k)) TRY(n.variance(k))} TRY(n.optionPrice(0.035)) std::cout<<"\n";
  std::vector<Rate> dK; std::vector<Real> dV; for(Size i=0;i<K.size();++i){dK.push_back(K[i]-0.03);dV.push_back(V[i]-0.30);}
  NoArbSabrInterpolatedSmileSection n2(today+5*Years,0.03,dK,true,0.30,dV,0.05,0.5,0.4,0.0,false,true,false,false);
  std::cout<<"noarb float "; TRY(n2.alpha()) TRY(n2.nu()) TRY(n2.rho()) TRY(n2.maxStrike()) std::cout<<"\n";
  std::cout.flush();
  // cube
  auto cidx=ext::make_shared<EuriborSwapIsdaFixA>(5*Years,fwd); auto csh=ext::make_shared<EuriborSwapIsdaFixA>(1*Years,fwd);
  std::vector<Period> co{1*Years,5*Years}, cs{2*Years,10*Years};
  Handle<SwaptionVolatilityStructure> atm(ext::make_shared<ConstantSwaptionVolatility>(today,cal,Following,0.3,dc));
  std::vector<Spread> csp{-0.015,-0.01,-0.005,0.0,0.005,0.01,0.02};
  std::vector<std::vector<Handle<Quote>>> cv, cg; for(int i=0;i<4;++i){cv.emplace_back(); for(Size j=0;j<7;++j) cv.back().push_back(Handle<Quote>(ext::make_shared<SimpleQuote>(dV[j]*(1-0.1*i)))); cg.emplace_back(); for(Real g:{0.05,0.5,0.4,0.0}) cg.back().push_back(Handle<Quote>(ext::make_shared<SimpleQuote>(g)));}
  try {
  NoArbSabrSwaptionVolatilityCube cube(atm,co,cs,csp,cv,cidx,csh,true,cg,{false,true,false,false},false,ext::shared_ptr<EndCriteria>(),0.01);
  cube.enableExtrapolation();
  for (Real k:{0.02,0.03,0.045}) {std::cout<<"cube "<<k; TRY(cube.volatility(1*Years,2*Years,k)) TRY(cube.volatility(3*Years,5*Years,k)) TRY(cube.volatility(5*Years,10*Years,k)) std::cout<<"\n";}
  Matrix m=cube.sparseSabrParameters(); for(Size i=0;i<m.rows();++i){std::cout<<"par";for(Size j=0;j<m.columns();++j)std::cout<<" "<<m[i][j];std::cout<<"\n";}
  } catch(std::exception&e){std::cout<<"cube ERR "<<e.what()<<"\n";}
}
