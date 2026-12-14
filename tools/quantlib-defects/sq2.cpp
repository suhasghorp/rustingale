#include <ql/quantlib.hpp>
#include <cstdio>
#include <map>
#include <boost/math/distributions/non_central_chi_squared.hpp>
using namespace QuantLib; using namespace std;
int main(){ Date d(22,June,2016); Settings::instance().evaluationDate()=d; DayCounter dc=Actual360();
 Handle<YieldTermStructure> r(ext::make_shared<FlatForward>(d,0.03,dc)),q(ext::make_shared<FlatForward>(d,0.0,dc)); Handle<Quote> s(ext::make_shared<SimpleQuote>(1.));
 Handle<BlackVolTermStructure> v(ext::make_shared<SABRVolTermStructure>(0.2,0.5,0.2,-0.9,1.,0.03,d,dc));
 auto bs=ext::make_shared<GeneralizedBlackScholesProcess>(s,q,r,v); auto sq=ext::make_shared<SquareRootProcess>(0.09,1.0,0.2,0.09);
 SquareRootCLVModel m(bs,sq,{d+18},8);
 map<int,vector<Real>> nodes={
#include "nodes.inc"
 };
 auto g=[&](int days,Real X){ Real t=days/360.,n=4*exp(-t)/(0.04*(1-exp(-t)))*0.09; boost::math::non_central_chi_squared_distribution<Real> b(9,n);
  auto&x=nodes[days]; vector<Real> y; for(Real z:x) y.push_back(m.invCDF(d+days,cdf(b,z))); LagrangeInterpolation l(x.begin(),x.end(),y.begin()); return l(X,true); };
 auto at=[&](Real t,int a,int b,Real X){ Real ya=g(a,X),yb=g(b,X); return ya+(yb-ya)*(t-a/360.)/((b-a)/360.); };
 for(Real X:{10.,30.}) printf("%.17g %.17g %.17g %.17g\n",g(18,X),at(0.1,18,90,X),at(0.8,180+180,720,X),g(720,X));
 // 0.8 lies between 180 and 360 days? 0.8*360=288
}
