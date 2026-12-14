#include <ql/quantlib.hpp>
#include <cstdio>
using namespace QuantLib;
int main(){ Array x={3,1,-1,-3},y={1,2,4,8}; LagrangeInterpolation l(x.begin(),x.end(),y.begin()); for(Real v:{3.,1.,-1.,-3.,0.5}) printf("%g %g\n",v,l.value(y,v)); }
