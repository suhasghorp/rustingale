#include <ql/quantlib.hpp>
#include <cstdio>
#include <boost/math/distributions/non_central_chi_squared.hpp>
using namespace QuantLib; using namespace std; using C=std::complex<Real>; using E=AnalyticRoughHestonEngine;
int main(){
 { Date d(2,July,2026); Settings::instance().evaluationDate()=d; DayCounter dc=Actual365Fixed();
 Handle<YieldTermStructure> r(ext::make_shared<FlatForward>(d,0.03,dc)),q(ext::make_shared<FlatForward>(d,0.01,dc)); Handle<Quote> s(ext::make_shared<SimpleQuote>(100.));
 for(Real H:{0.1,0.3,0.5}){ auto m=ext::make_shared<RoughHestonModel>(ext::make_shared<HestonProcess>(r,q,s,0.04,0.3,0.05,0.4,-0.7),H);
  int k=0; for(auto a:{E::AdamsPredictorCorrector,E::Pade,E::Lifted}){ E e(m,64,100,a,15);
   printf("(%g,%d,[",H,k++); for(Real t:{0.1,1.5}) for(Real K:{80.,105.}) printf("%.17g,",e.priceVanillaPayoff(ext::make_shared<PlainVanillaPayoff>(Option::Put,K),t));
   C c=e.chF(C(3,-0.5),1.5),h=e.riccatiSolution(C(3,-0.3),0.7); printf("],[%.17g,%.17g],[%.17g,%.17g]),\n",c.real(),c.imag(),h.real(),h.imag());}}
 auto m=ext::make_shared<RoughHestonModel>(ext::make_shared<HestonProcess>(r,q,s,0.04,0.3,0.05,0.4,-0.7),0.1);
 E e(m,FourierIntegration::gaussLobatto(1e-9,1e-9,100000),100,1e-20,-0.4,E::Pade); printf("lob %.17g\n",e.priceVanillaPayoff(ext::make_shared<PlainVanillaPayoff>(Option::Call,105.),1.5));
 }
 { Date d(22,June,2016); Settings::instance().evaluationDate()=d; DayCounter dc=Actual360();
 Handle<YieldTermStructure> r(ext::make_shared<FlatForward>(d,0.03,dc)),q(ext::make_shared<FlatForward>(d,0.0,dc)); Handle<Quote> s(ext::make_shared<SimpleQuote>(1.));
 Handle<BlackVolTermStructure> v(ext::make_shared<SABRVolTermStructure>(0.2,0.5,0.2,-0.9,1.,0.03,d,dc));
 auto bs=ext::make_shared<GeneralizedBlackScholesProcess>(s,q,r,v); auto ou=ext::make_shared<OrnsteinUhlenbeckProcess>(1.3,0.25,1.0,0.1);
 vector<Date> ds={d+18,d+90,d+180,d+360,d+720};
 for(int w=0;w<2;w++){ NormalCLVModel m=w? NormalCLVModel(bs,ou,ds,6,0.999):NormalCLVModel(bs,ou,ds,6);
  Array x=m.collocationPointsX(ds[2]),y=m.collocationPointsY(ds[2]); printf("N%d x",w); for(Real z:x)printf(" %.17g,",z); printf("\n y"); for(Real z:y)printf(" %.17g,",z);
  auto g=m.g(); printf("\n g"); for(Real t:{0.02,0.1,0.8,2.5}) for(Real X:{0.3,0.9}) printf(" %.17g,",g(t,X)); printf("\n"); }
 auto rt=r.currentLink();
 for(int am=0;am<2;am++) for(Real K:{0.5,0.7}){ VanillaOption o(ext::make_shared<PlainVanillaPayoff>(Option::Put,K), am? ext::shared_ptr<Exercise>(ext::make_shared<AmericanExercise>(d,d+360)):ext::shared_ptr<Exercise>(ext::make_shared<EuropeanExercise>(d+360)));
  o.setPricingEngine(ext::make_shared<FdOrnsteinUhlenbeckVanillaEngine>(ou,rt,60,120,2)); printf("(%d,%g,[%.17g,%.17g,%.17g,%.17g]),\n",am,K,o.NPV(),o.delta(),o.gamma(),o.theta()); }
 auto sq=ext::make_shared<SquareRootProcess>(0.09,1.0,0.2,0.09);
 for(int w=0;w<2;w++){ SquareRootCLVModel m=w? SquareRootCLVModel(bs,sq,ds,8,0.999,0.001):SquareRootCLVModel(bs,sq,ds,8);
  Array x=m.collocationPointsX(ds[2]); printf("S%d x",w); for(Real z:x)printf(" %.17g,",z); printf("\n y"); if(!w){ for(Real z:m.collocationPointsY(ds[2]))printf(" %.17g,",z);
  auto g=m.g(); printf("\n g"); for(Real t:{0.05,0.1,0.8,2.0}) for(Real X:{10.,30.}) printf(" %.17g,",g(t,X));} printf("\n"); }
 Real t=0.5; Real n=4*exp(-t)/(0.04*(1-exp(-t)))*0.09; boost::math::non_central_chi_squared_distribution<Real> c(9,n); printf("q %.17g %.17g\n",quantile(c,0.001),quantile(c,0.999));
 }}
