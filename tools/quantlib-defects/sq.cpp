#include <ql/quantlib.hpp>
#include <cstdio>
#include <boost/math/distributions/non_central_chi_squared.hpp>
using namespace QuantLib; using namespace std;
int main(){ Date d(22,June,2016); Settings::instance().evaluationDate()=d; DayCounter dc=Actual360();
 Handle<YieldTermStructure> r(ext::make_shared<FlatForward>(d,0.03,dc)),q(ext::make_shared<FlatForward>(d,0.0,dc)); Handle<Quote> s(ext::make_shared<SimpleQuote>(1.));
 Handle<BlackVolTermStructure> v(ext::make_shared<SABRVolTermStructure>(0.2,0.5,0.2,-0.9,1.,0.03,d,dc));
 auto bs=ext::make_shared<GeneralizedBlackScholesProcess>(s,q,r,v); auto sq=ext::make_shared<SquareRootProcess>(0.09,1.0,0.2,0.09);
 vector<Date> ds={d+18,d+90,d+180,d+360,d+720}; SquareRootCLVModel m(bs,sq,ds,8);
 for(Date e:{d+18,d+720}){ Array x=m.collocationPointsX(e),y=m.collocationPointsY(e); Real t=(e-d)/360.; Real n=4*exp(-t)/(0.04*(1-exp(-t)))*0.09;
  NonCentralCumulativeChiSquareDistribution c(9,n); boost::math::non_central_chi_squared_distribution<Real> b(9,n);
  for(Size i=0;i<8;i++) printf("%.15g cdf ql %.15g boost %.15g y %.15g exact-y %.15g back %.15g\n",x[i],c(x[i]),cdf(b,x[i]),y[i],m.invCDF(e,cdf(b,x[i])),m.cdf(e,y[i])); puts("");}
}
