#include <ql/quantlib.hpp>
#include <ql/experimental/processes/all.hpp>
#include <ql/experimental/shortrate/all.hpp>
#include <iostream>
#include <iomanip>
using namespace QuantLib;
#define P(x) try { std::cout<<" "<<(x); } catch(std::exception&e){std::cout<<" ERR("<<e.what()<<")";}
int main(){ std::cout<<std::setprecision(15);
 Date today(15,May,2023); Settings::instance().evaluationDate()=today; DayCounter dc=Actual365Fixed();
 Handle<Quote> s0(ext::make_shared<SimpleQuote>(100.0)); Handle<YieldTermStructure> r(ext::make_shared<FlatForward>(today,0.05,dc)), q(ext::make_shared<FlatForward>(today,0.02,dc));
 Handle<BlackVolTermStructure> cv(ext::make_shared<BlackConstantVol>(today,TARGET(),0.3,dc));
 std::vector<Date> ds{today+365,today+730}; std::vector<Real> ks{50,100,200}; Matrix m(3,2); Real vv[3][2]={{0.4,0.38},{0.3,0.3},{0.25,0.26}}; for(int i=0;i<3;++i)for(int j=0;j<2;++j)m[i][j]=vv[i][j];
 Handle<BlackVolTermStructure> sv(ext::make_shared<BlackVarianceSurface>(today,TARGET(),ds,ks,m,dc));
 typedef ExtendedBlackScholesMertonProcess X;
 struct N{const char*n;X::Discretization d;}; GaussHermiteIntegration gh(32);
 for(auto&h:{cv,sv}) { for(N n:{N{"milstein",X::Milstein},N{"euler",X::Euler},N{"pc",X::PredictorCorrector}}) { X p(s0,q,r,h,ext::make_shared<EulerDiscretization>(),n.d);
   std::cout<<n.n<<" drift "; P(p.drift(0.5,90.0)) P(p.diffusion(0.5,90.0)) P(p.evolve(0.5,90.0,0.25,0.0)) P(p.evolve(0.5,90.0,0.25,0.7)) P(p.evolve(0.5,90.0,0.25,-1.2))
   try { Real mean=gh([&](Real z){return std::exp(-z*z)*p.evolve(0.5,90.0,0.25,std::sqrt(2.0)*z)/std::sqrt(M_PI);}); std::cout<<" mean "<<mean<<" want "<<90*std::exp(0.03*0.25); } catch(std::exception&e){std::cout<<" mean ERR";} std::cout<<"\n"; }
  GeneralizedBlackScholesProcess b(s0,q,r,h); VegaStressedBlackScholesProcess w(s0,q,r,h,0.4,0.8,80.0,110.0,0.05);
  std::cout<<"base "; P(b.diffusion(0.5,90.0)) P(b.evolve(0.5,90.0,0.25,0.7)) P(b.stdDeviation(0.5,90.0,0.25)) P(b.drift(0.5,90.0)) std::cout<<"\nstressed "; P(w.diffusion(0.5,90.0)) P(w.diffusion(0.3,90.0)) P(w.diffusion(0.5,79.0)) P(w.diffusion(0.8,110.0)) P(w.evolve(0.5,90.0,0.25,0.7)) P(w.stdDeviation(0.5,90.0,0.25)) P(w.drift(0.5,90.0)) std::cout<<"\n"; }
 GeneralizedOrnsteinUhlenbeckProcess g([](Time t){return 0.1+0.02*t;},[](Time t){return 0.01+0.001*t;},0.03,0.05);
 std::cout<<"gou "; P(g.drift(2.0,0.04)) P(g.diffusion(2.0,0.04)) P(g.expectation(2.0,0.04,0.5)) P(g.variance(2.0,0.04,0.5)) P(g.stdDeviation(2.0,0.04,0.5)) 
 GeneralizedOrnsteinUhlenbeckProcess g2([](Time){return -0.1;},[](Time){return 0.01;},0.03,0.05); std::cout<<" neg "; P(g2.variance(0.0,0.0,5.0)) P(0.5*1e-4/-0.1*(1-std::exp(1.0))) P(GeneralizedOrnsteinUhlenbeckProcess([](Time){return 0.1;},[](Time){return 0.01;},-0.01,0.0).x0()) std::cout<<"\n";
 // LinearFlat
 std::vector<Real> x{1.0,2.0,4.0}, y{1.0,3.0,2.0}; Interpolation lf=LinearFlat().interpolate(x.begin(),x.end(),y.begin()); lf.enableExtrapolation();
 for(Real u:{0.0,1.0,1.5,3.0,4.0,6.0}) std::cout<<"lf "<<u<<" "<<lf(u)<<" "<<lf.primitive(u)<<" "<<lf.derivative(u)<<"\n";
 // GHW
 std::vector<Date> nodes{today,today+365,today+3*365,today+10*365}; std::vector<Real> sp{0.03,0.05,0.08,0.10}, vo{0.006,0.009,0.011,0.008};
 Handle<YieldTermStructure> y2(ext::make_shared<InterpolatedZeroCurve<Linear>>(std::vector<Date>{today,today+5*365,today+40*365},std::vector<Rate>{0.02,0.03,0.04},dc));
 auto show=[&](const char*n,const ext::shared_ptr<GeneralizedHullWhite>&h){ std::cout<<n<<" a/s"; P(h->a()) P(h->sigma()) std::cout<<" params "<<h->params()<<" fixed"; for(bool b:h->fixedReversion())std::cout<<b; std::cout<<"\n  bond"; 
   P(h->discountBond(0.0,5.0,0.02)) P(h->discountBond(2.0,7.0,0.03)) P(h->discountBond(1.0,29.0,0.03)) P(h->discountBondOption(Option::Call,0.85,2.0,7.0)) P(h->discountBondOption(Option::Put,0.9,5.0,10.0)) P(h->discountBondOption(Option::Put,0.9,1.0,25.0))
   TimeGrid grid(5.0,60); auto tr=h->tree(grid); DiscretizedDiscountBond b; b.initialize(tr,5.0); b.rollback(0.0); std::cout<<"\n  tree "<<b.presentValue()<<" want "<<y2->discount(5.0);
   auto idx=ext::make_shared<Euribor6M>(y2); ext::shared_ptr<VanillaSwap> sw=MakeVanillaSwap(5*Years,idx,0.03).withEffectiveDate(Date(17,May,2024)); sw->setPricingEngine(ext::make_shared<DiscountingSwapEngine>(y2));
   for(int k=0;k<2;++k) { std::vector<Date> ex; if(k==0) ex={Date(15,May,2024)}; else for(int i=0;i<4;++i) ex.push_back(Date(15,May,2024+i)); ext::shared_ptr<Exercise> e; if(k) e=ext::make_shared<BermudanExercise>(ex); else e=ext::make_shared<EuropeanExercise>(ex[0]); Swaption so(sw,e); so.setPricingEngine(ext::make_shared<TreeSwaptionEngine>(h,100)); std::cout<<" swpt"; P(so.NPV()) if(!k){ so.setPricingEngine(ext::make_shared<JamshidianSwaptionEngine>(h)); P(so.NPV()) } } std::cout<<"\n"; };
 auto gh1=ext::make_shared<GeneralizedHullWhite>(y2,nodes,nodes,sp,vo); show("linear",gh1);
 auto gh2=ext::make_shared<GeneralizedHullWhite>(y2,0.05,0.01); show("constant",gh2); auto dy=gh2->HWdynamics(); std::cout<<"  hwdyn"; P(dy->shortRate(2.0,0.01)) P(dy->variable(2.0,0.03)) std::cout<<"\n";
 auto hw=ext::make_shared<HullWhite>(y2,0.05,0.01); std::cout<<"hw"; P(hw->discountBond(2.0,7.0,0.03)) P(hw->discountBond(1.0,29.0,0.03)) P(hw->discountBondOption(Option::Call,0.85,2.0,7.0)) P(hw->discountBondOption(Option::Put,0.9,5.0,10.0)) P(hw->discountBondOption(Option::Put,0.9,1.0,25.0)) std::cout<<"\n";
 auto gbk=ext::make_shared<GeneralizedHullWhite>(y2,nodes,nodes,std::vector<Real>(4,0.1),std::vector<Real>(4,0.2),std::function<Real(Real)>([](Real r){return std::log(r);}),std::function<Real(Real)>([](Real x){return std::exp(x);})); show("logn",gbk);
 auto bk=ext::make_shared<BlackKarasinski>(y2,0.1,0.2); {auto idx=ext::make_shared<Euribor6M>(y2); ext::shared_ptr<VanillaSwap> sw=MakeVanillaSwap(5*Years,idx,0.03).withEffectiveDate(Date(17,May,2024)); sw->setPricingEngine(ext::make_shared<DiscountingSwapEngine>(y2)); Swaption so(sw,ext::make_shared<EuropeanExercise>(Date(15,May,2024))); so.setPricingEngine(ext::make_shared<TreeSwaptionEngine>(bk,100)); std::cout<<"bk "; P(so.NPV()) std::cout<<"\n";}
 // Jamshidian: a swap starting two days after the exercise, then on it
 for(Date start:{Date(17,May,2024),Date(15,May,2024)}) { auto idx=ext::make_shared<Euribor6M>(y2); ext::shared_ptr<VanillaSwap> sw=MakeVanillaSwap(5*Years,idx,0.03).withEffectiveDate(start); sw->setPricingEngine(ext::make_shared<DiscountingSwapEngine>(y2)); Swaption so(sw,ext::make_shared<EuropeanExercise>(Date(15,May,2024)));
  std::cout<<"jamshidian from "<<start; so.setPricingEngine(ext::make_shared<JamshidianSwaptionEngine>(gh1)); std::cout<<" varying"; P(so.NPV()) so.setPricingEngine(ext::make_shared<JamshidianSwaptionEngine>(gh2)); std::cout<<" constant"; P(so.NPV()) so.setPricingEngine(ext::make_shared<JamshidianSwaptionEngine>(hw)); std::cout<<" HullWhite"; P(so.NPV()) std::cout<<"\n"; }
}
