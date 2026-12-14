#include <ql/quantlib.hpp>
#include <ql/experimental/mcbasket/all.hpp>
#include <iostream>
#include <iomanip>
using namespace QuantLib;
// average of the assets at each fixing: pays a coupon each fixing, can be cancelled
struct Note : AdaptedPathPayoff {
  Real coupon, strike; int kind;
  Note(Real c, Real k, int kind):coupon(c),strike(k),kind(kind){}
  std::string name() const override {return "n";}
  std::string description() const override {return "n";}
  Size basisSystemDimension() const override {return kind==3?2:1;}
  void operator()(ValuationData& d) const override {
    Real sum=0;
    for (Size t=0;t<d.numberOfTimes();++t) {
      Real a=0; for (Size j=0;j<d.numberOfAssets();++j) a+=d.getAssetValue(t,j);
      a/=d.numberOfAssets(); sum+=a;
      Real avg=sum/(t+1);
      bool last=t+1==d.numberOfTimes();
      if (kind==0) { // put on the average, American
        d.setPayoffValue(t,0.0);
        Array s(1,a/strike); d.setExerciseData(t,std::max(strike-a,0.0),s);
      } else if (kind==4) { // put with one large payment on the way
        d.setPayoffValue(t,t==2?coupon:0.0);
        Array s(1,a/strike); d.setExerciseData(t,std::max(strike-a,0.0),s);
      } else if (kind==1) { // coupons + discount of the next year, always paid; exercise: receive the asset average
        d.setPayoffValue(t, coupon*d.getYieldTermStructure(t)->discount(1.0)*(a>strike?1.0:0.5));
        Array s(1,a/strike); d.setExerciseData(t,a,s);
      } else if (kind==2) { // asian call at the end
        d.setPayoffValue(t, last?std::max(avg-strike,0.0):0.0);
        Array s; d.setExerciseData(t,0.0,s);
      } else { // american asian, exercisable only if first asset above second
        d.setPayoffValue(t, coupon);
        Array s; if (d.getAssetValue(t,0)>d.getAssetValue(t,1)) { s=Array(2); s[0]=a/strike; s[1]=avg/strike; }
        d.setExerciseData(t,std::max(avg-strike,0.0),s);
      }
    }
  }
};
struct Opt : PathMultiAssetOption {
  ext::shared_ptr<PathPayoff> p; std::vector<Date> f;
  Opt(ext::shared_ptr<PathPayoff> p,std::vector<Date> f):p(p),f(f){}
  ext::shared_ptr<PathPayoff> pathPayoff() const override {return p;}
  std::vector<Date> fixingDates() const override {return f;}
};
int main() {
  std::cout<<std::setprecision(15);
  Date today(15,May,2023); Settings::instance().evaluationDate()=today;
  DayCounter dc=Actual365Fixed();
  auto flat=[&](Rate r){return Handle<YieldTermStructure>(ext::make_shared<FlatForward>(today,r,dc));};
  auto vol=[&](Real v){return Handle<BlackVolTermStructure>(ext::make_shared<BlackConstantVol>(today,NullCalendar(),v,dc));};
  auto q=[&](Real v){return Handle<Quote>(ext::make_shared<SimpleQuote>(v));};
  std::vector<ext::shared_ptr<StochasticProcess1D>> ps{
    ext::make_shared<BlackScholesMertonProcess>(q(100),flat(0.02),flat(0.05),vol(0.25)),
    ext::make_shared<BlackScholesMertonProcess>(q(95),flat(0.0),flat(0.05),vol(0.35))};
  Matrix c(2,2,1.0); c[0][1]=c[1][0]=0.4;
  auto arr=ext::make_shared<StochasticProcessArray>(ps,c);
  std::vector<Date> f; for (int i=1;i<=6;++i) f.push_back(today+Period(3*i,Months));
  std::vector<Date> f0=f; f0.insert(f0.begin(),today);
  struct C{const char*n; Real cp,k;int kind; std::vector<Date> f;} cs[]={
    {"put",0,100,0,f},{"note",6,100,1,f},{"note90",6,90,1,f},{"asian",0,95,2,f},{"cond",2,95,3,f},{"cond0",2,95,3,f0},{"put0",0,100,0,f0},{"big",40,130,4,f}};
  for (auto&x:cs) for (int anti=0;anti<2;++anti) {
    Opt o(ext::make_shared<Note>(x.cp,x.k,x.kind),x.f);
    std::cout<<x.n<<" "<<anti;
    try {
    o.setPricingEngine(MakeMCPathBasketEngine<PseudoRandom>(arr).withStepsPerYear(4).withSamples(5000).withSeed(42).withAntitheticVariate(anti));
    std::cout<<" eu "<<o.NPV()<<" "<<o.errorEstimate();
    } catch(std::exception&e){std::cout<<" eu ERR "<<e.what();}
    try {
    o.setPricingEngine(MakeMCAmericanPathEngine<PseudoRandom>(arr).withSteps(12).withSamples(5000).withSeed(42).withCalibrationSamples(2048).withAntitheticVariate(anti));
    std::cout<<" am "<<o.NPV()<<" "<<o.errorEstimate();
    } catch(std::exception&e){std::cout<<" am ERR "<<e.what();}
    std::cout<<"\n";
  }
  Opt e(ext::make_shared<Note>(0,100,0),{today});
  std::cout<<"expired "<<e.isExpired()<<"\n";
}
