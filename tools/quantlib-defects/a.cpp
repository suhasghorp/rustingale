#include <ql/quantlib.hpp>
#include <iostream>
#include <iomanip>
using namespace QuantLib;
using P=ext::shared_ptr<GeneralizedBlackScholesProcess>;
Date today(8,December,2026); DayCounter dc=Actual360();
P mk(Real s,Real q,Real r,Real v){auto f=[&](Real x){return Handle<YieldTermStructure>(ext::make_shared<FlatForward>(today,x,dc));};
 return ext::make_shared<GeneralizedBlackScholesProcess>(Handle<Quote>(ext::make_shared<SimpleQuote>(s)),f(q),f(r),Handle<BlackVolTermStructure>(ext::make_shared<BlackConstantVol>(today,NullCalendar(),v,dc)));}
template<class F> void run(const char*n,F f){std::cout<<n<<" ";try{std::cout<<std::setprecision(16)<<f()<<std::endl;}catch(std::exception&e){std::cout<<"EXC "<<e.what()<<std::endl;}}
ext::shared_ptr<PlainVanillaPayoff> pv(Option::Type t,Real k){return ext::make_shared<PlainVanillaPayoff>(t,k);}
ext::shared_ptr<Exercise> ex(int d){return ext::make_shared<EuropeanExercise>(today+d);}
int main(){Settings::instance().evaluationDate()=today;
 auto vanilla=[&](Option::Type t,Real k,int d,P p){VanillaOption o(pv(t,k),ex(d));o.setPricingEngine(ext::make_shared<AnalyticEuropeanEngine>(p));return o.NPV();};
 auto holder=[&](Option::Type t,Real k1,Real k2,Real A,int d1,int d2,P p){HolderExtensibleOption o(t,A,today+d2,k2,pv(t,k1),ex(d1));o.setPricingEngine(ext::make_shared<AnalyticHolderExtensibleOptionEngine>(p));return o.NPV();};
 run("holder_call",[&]{return holder(Option::Call,100,105,1,180,270,mk(100,0,.08,.25));});
 run("holder_call_q",[&]{return holder(Option::Call,100,105,1,180,270,mk(100,.03,.08,.25));});
 run("holder_call_lowK2_q",[&]{return holder(Option::Call,100,90,1,180,270,mk(100,.10,.08,.25));});
 auto writer=[&](Option::Type t,Real k1,Real k2,int d1,int d2,P p){WriterExtensibleOption o(pv(t,k1),ex(d1),pv(t,k2),ex(d2));o.setPricingEngine(ext::make_shared<AnalyticWriterExtensibleOptionEngine>(p));return o.NPV();};
 run("writer_call",[&]{return writer(Option::Call,90,82,180,270,mk(80,0,.10,.30));});
 run("writer_call_q",[&]{return writer(Option::Call,90,82,180,500,mk(80,.04,.10,.30));});
 run("writer_put_q",[&]{return writer(Option::Put,90,82,180,500,mk(80,.04,.10,.30));});
 auto corr=[&](Option::Type t){TwoAssetCorrelationOption o(t,50,70,ex(200));o.setPricingEngine(ext::make_shared<AnalyticTwoAssetCorrelationEngine>(mk(52,.02,.1,.2),mk(65,.03,.1,.3),Handle<Quote>(ext::make_shared<SimpleQuote>(.75))));return o.NPV();};
 run("corr_call",[&]{return corr(Option::Call);});run("corr_put",[&]{return corr(Option::Put);});
 const char*bn[]={"DownIn","UpIn","DownOut","UpOut"};
 for(auto t:{Option::Call,Option::Put})for(int b=0;b<4;b++)for(Real q:{0.,.03}){std::string n=std::string("tab_")+(t==Option::Call?"call_":"put_")+bn[b]+(q>0?"_q":"");
  run(n.c_str(),[&]{TwoAssetBarrierOption o(Barrier::Type(b),(b==0||b==2)?95:105,pv(t,98),ex(200));o.setPricingEngine(ext::make_shared<AnalyticTwoAssetBarrierEngine>(mk(100,q,.08,.2),mk(100,q/2,.08,.25),Handle<Quote>(ext::make_shared<SimpleQuote>(.4))));return o.NPV();});}
 run("tab_van_call_q",[&]{return vanilla(Option::Call,98,200,mk(100,.03,.08,.2));});
 for(auto t:{Option::Call,Option::Put})for(int b=0;b<4;b++)for(auto rg:{PartialBarrier::Start,PartialBarrier::EndB1,PartialBarrier::EndB2})for(Real k:{90.,97.,110.}){
  std::string n=std::string("pt_")+(t==Option::Call?"call_":"put_")+bn[b]+"_r"+std::to_string(rg)+"_k"+std::to_string(int(k));Real H=(b==0||b==2)?95:105;
  run(n.c_str(),[&]{PartialTimeBarrierOption o(Barrier::Type(b),rg,H,0,today+120,pv(t,k),ex(300));o.setPricingEngine(ext::make_shared<AnalyticPartialTimeBarrierOptionEngine>(mk(100,.02,.07,.25)));return o.NPV();});}
 for(Real k:{90.,97.,110.}){run("pt_vcall",[&]{return vanilla(Option::Call,k,300,mk(100,.02,.07,.25));});run("pt_vput",[&]{return vanilla(Option::Put,k,300,mk(100,.02,.07,.25));});}
 auto soft=[&](Barrier::Type b,Option::Type t,Real k,Real lo,Real hi,P p){SoftBarrierOption o(b,lo,hi,pv(t,k),ex(200));o.setPricingEngine(ext::make_shared<AnalyticSoftBarrierEngine>(p));return o.NPV();};
 auto hard=[&](Barrier::Type b,Option::Type t,Real k,Real lo,Real hi,P p){Real s=0;int n=4000;for(int i=0;i<n;i++){BarrierOption o(b,lo+(hi-lo)*(i+.5)/n,0,pv(t,k),ex(200));o.setPricingEngine(ext::make_shared<AnalyticBarrierEngine>(p));s+=o.NPV();}return s/n;};
 struct C{const char*n;Barrier::Type b;Option::Type t;Real k,lo,hi;};
 for(C c:{C{"dic",Barrier::DownIn,Option::Call,100,85,95},C{"doc",Barrier::DownOut,Option::Call,100,85,95},C{"uip",Barrier::UpIn,Option::Put,100,105,115},C{"uop",Barrier::UpOut,Option::Put,100,105,115},C{"uic",Barrier::UpIn,Option::Call,100,105,115},C{"dip",Barrier::DownIn,Option::Put,100,85,95},C{"dic_lowk",Barrier::DownIn,Option::Call,88,85,95},C{"uip_highk",Barrier::UpIn,Option::Put,112,105,115}})
  for(Real q:{.03,.08}){run((std::string("soft_")+c.n+(q>.05?"_b0":"")).c_str(),[&]{return soft(c.b,c.t,c.k,c.lo,c.hi,mk(100,q,.08,.25));});run((std::string("  hardavg_")+c.n).c_str(),[&]{return hard(c.b,c.t,c.k,c.lo,c.hi,mk(100,q,.08,.25));});}
 run("soft_lowvol",[&]{return soft(Barrier::DownIn,Option::Call,100,85,95,mk(100,.03,.08,.01));});
 run("holder_put (hang?)",[&]{return holder(Option::Put,100,105,1,180,270,mk(100,0,.08,.25));});
}
