#include <ql/quantlib.hpp>
#include <ql/experimental/finitedifferences/fdextoujumpvanillaengine.hpp>
#include <ql/experimental/finitedifferences/fdsimpleextoujumpswingengine.hpp>
#include <ql/experimental/finitedifferences/fdsimpleextoustorageengine.hpp>
#include <ql/experimental/finitedifferences/fdklugeextouspreadengine.hpp>
#include <ql/experimental/finitedifferences/fdsimpleklugeextouvppengine.hpp>
#include <ql/experimental/finitedifferences/dynprogvppintrinsicvalueengine.hpp>
#include <ql/experimental/finitedifferences/vanillavppoption.hpp>
#include <ql/experimental/processes/gemanroncoroniprocess.hpp>
#include <ql/experimental/processes/klugeextouprocess.hpp>
#include <ql/experimental/processes/extouwithjumpsprocess.hpp>
#include <ql/experimental/processes/extendedornsteinuhlenbeckprocess.hpp>
#include <ql/instruments/vanillaswingoption.hpp>
#include <ql/instruments/vanillastorageoption.hpp>
#include <ql/pricingengines/vanilla/fdsimplebsswingengine.hpp>
#include <iostream>
using namespace QuantLib; using namespace std;
typedef ExtendedOrnsteinUhlenbeckProcess EOU;
typedef vector<pair<Time,Real>> Shape;
#define MS ext::make_shared
int main(){ cout.precision(15);
 Date today(18,December,2011); Settings::instance().evaluationDate()=today;
 DayCounter dc=ActualActual(ActualActual::ISDA);
 auto flat=[&](Rate r){return ext::shared_ptr<YieldTermStructure>(new FlatForward(today,r,dc));};
 auto season=[](Real t){return 3.0+0.3*std::sin(6.0*t);};
 { EOU::Discretization d[]={EOU::MidPoint,EOU::Trapezodial,EOU::GaussLobatto};
   for(auto x:d){EOU p(2.5,0.7,0.4,season,x,1e-10);
     cout<<"eou "<<p.drift(0.3,1.1)<<" "<<p.expectation(0.3,1.1,0.2)<<" "<<p.stdDeviation(0.3,1.1,0.2)<<" "<<p.evolve(0.3,1.1,0.2,0.7)<<endl;} }
 { for(Real dw:{0.3,-1.2,2.0}) for(Real x0:{3.3,5.9}){ GemanRoncoroniProcess g(3.3,3.1,0.05,-0.09,0.07,-0.40,-0.40,1.6,1.0,0.5,10.0,-7.0,-0.3,35.0,9.0,0.10,1.9);
   cout<<"gr "<<dw<<" "<<x0<<" "<<g.drift(0.7,x0)<<" "<<g.diffusion(0.7,x0)<<" "<<g.stdDeviation(0.7,x0,0.1)<<" "<<g.evolve(0.7,x0,0.1,dw)<<endl;}
 }
 auto ou=MS<EOU>(1.0,2.0,3.0,[](Real){return 3.0;});
 auto kluge=MS<ExtOUWithJumpsProcess>(ou,0.0,5.0,1.0,2.0);
 { Array x(2); x[0]=3.1;x[1]=0.2; for(Real u:{-1.0,2.5}){Array w(3);w[0]=0.4;w[1]=u;w[2]=-0.3; Array e=kluge->evolve(0.1,x,0.1,w); cout<<"kl "<<e[0]<<" "<<e[1]<<endl;} }
 vector<Date> dates(1,today+Period(1,Months)); while(dates.back()<today+Period(12,Months)) dates.push_back(dates.back()+Period(1,Months));
 auto shape=MS<Shape>(); for(int i=1;i<=13;i++) shape->emplace_back(i/12.0,0.1*std::sin(i*1.0));
 { auto pay=MS<PlainVanillaPayoff>(Option::Call,30.0);
   vector<ext::shared_ptr<Exercise>> ex={MS<EuropeanExercise>(dates.back()),MS<AmericanExercise>(today,dates.back()),MS<BermudanExercise>(dates)};
   for(auto&e:ex) for(int s=0;s<2;s++){ VanillaOption o(pay,e); o.setPricingEngine(MS<FdExtOUJumpVanillaEngine>(kluge,flat(0.1),25,50,25,s?shape:ext::shared_ptr<Shape>())); cout<<"van "<<s<<" "<<o.NPV()<<endl; } }
 auto fwd=MS<VanillaForwardPayoff>(Option::Put,30.0);
 auto sx=MS<SwingExercise>(dates);
 { auto p=MS<BlackScholesMertonProcess>(Handle<Quote>(MS<SimpleQuote>(30.0)),Handle<YieldTermStructure>(flat(0.02)),Handle<YieldTermStructure>(flat(0.14)),Handle<BlackVolTermStructure>(MS<BlackConstantVol>(today,NullCalendar(),0.4,dc)));
   int mm[][2]={{0,1},{0,4},{3,4},{12,12}};
   for(auto&m:mm){ VanillaSwingOption o(fwd,sx,m[0],m[1]); o.setPricingEngine(MS<FdSimpleBSSwingEngine>(p,50,100)); cout<<"bs "<<m[0]<<" "<<m[1]<<" "<<o.NPV()<<" "<<o.delta()<<" "<<o.gamma()<<" "<<o.theta()<<endl; } 
   for(auto&m:mm) for(int s=0;s<2;s++){ VanillaSwingOption o(fwd,sx,m[0],m[1]); o.setPricingEngine(MS<FdSimpleExtOUJumpSwingEngine>(kluge,flat(0.1),25,50,25,s?shape:ext::shared_ptr<Shape>())); cout<<"sw "<<s<<" "<<m[0]<<" "<<m[1]<<" "<<o.NPV()<<endl; } }
 { auto shape2=MS<Shape>(*shape); shape2->back().second=0.0; auto p=MS<EOU>(1.0,0.5,3.0,[](Real){return 3.0;}); auto be=MS<BermudanExercise>(dates);
   Real t[][3]={{50,0,1},{10,4,2.5},{10,3.3,4}};
   for(auto&a:t) for(int g=0;g<2;g++) for(int s=0;s<2;s++){ VanillaStorageOption o(be,a[0],a[1],a[2]); 
     o.setPricingEngine(MS<FdSimpleExtOUStorageEngine>(p,flat(0.1),50,50,g?Size(21):Null<Size>(),s?shape2:ext::shared_ptr<Shape>())); cout<<"st "<<a[0]<<" g"<<g<<" s"<<s<<" "<<o.NPV()<<endl; } }
 { auto gas=MS<EOU>(1.0,std::sqrt(1.4),3.0,[](Real){return 3.0;},EOU::Trapezodial); auto k=MS<KlugeExtOUProcess>(0.5,kluge,gas);
   Array w(2); w[0]=1;w[1]=-2; auto bp=MS<AverageBasketPayoff>(MS<PlainVanillaPayoff>(Option::Call,0.0),w);
   for(int b=0;b<2;b++) for(int s=0;s<2;s++){ ext::shared_ptr<Exercise> e; if(b) e=MS<BermudanExercise>(dates); else e=MS<EuropeanExercise>(dates.back());
     BasketOption o(bp,e); auto fs=s?shape:ext::shared_ptr<Shape>(); o.setPricingEngine(MS<FdKlugeExtOUSpreadEngine>(k,flat(0.1),10,40,15,15,fs,ext::shared_ptr<Shape>())); cout<<"sp "<<b<<s<<" "<<o.NPV()<<endl; }
   Array x(3);x[0]=3.1;x[1]=0.2;x[2]=2.9; Array z(4);z[0]=.4;z[1]=2.5;z[2]=-.3;z[3]=-.8; cout<<"kx "<<k->evolve(0.1,x,0.1,z)<<endl; }
 { auto u=MS<EOU>(7.0,1.4,0.0,[](Real){return 0.0;}); auto p=MS<ExtOUWithJumpsProcess>(u,0.0,200.0,4.0,5.0); auto g=MS<EOU>(4.45,std::sqrt(1.3),0.0,[](Real){return 0.0;});
   auto k=MS<KlugeExtOUProcess>(0.7,p,g); auto e=MS<SwingExercise>(today,today+1,3600U); Size n=e->dates().size();
   auto fs=MS<Shape>(),ps=MS<Shape>(); vector<Real> fp,pp; for(Size i=0;i<n;i++){ fp.push_back(21+std::sin(i*1.0)); pp.push_back(66+25*std::sin(i*0.5)); fs->emplace_back((i+1)/8760.,std::log(fp[i])); ps->emplace_back((i+1)/8760.,std::log(pp[i])); }
   for(Size ns:{Size(Null<Size>()),Size(0),Size(1),Size(2)}){ VanillaVPPOption o(2.5,8,40,3,2,2,10,e,ns,Null<Size>());
     o.setPricingEngine(MS<DynProgVPPIntrinsicValueEngine>(fp,pp,3.0,flat(0.0))); Real a=o.NPV();
     o.setPricingEngine(MS<FdSimpleKlugeExtOUVPPEngine>(k,flat(0.1),fs,ps,3.0,1,15,6,7)); cout<<"vpp "<<ns<<" "<<a<<" "<<o.NPV()<<endl; } 
   VanillaVPPOption o(2.5,8,40,3,2,2,10,e); o.setPricingEngine(MS<FdSimpleKlugeExtOUVPPEngine>(k,flat(0.1),fs,ps,3.0,30,15,6,7)); cout<<"vpp t30 "<<o.NPV()<<endl; }
}
