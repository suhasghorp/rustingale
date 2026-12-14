#include <ql/quantlib.hpp>
#include <ql/experimental/inflation/cpicapfloortermpricesurface.hpp>
#include <ql/experimental/inflation/cpicapfloorengines.hpp>
#include <iostream>
#include <iomanip>
using namespace QuantLib;
int main(){
 std::cout<<std::setprecision(16);
 Date ev=UnitedKingdom().adjust(Date(1,June,2010)); Settings::instance().evaluationDate()=ev; DayCounter dc=ActualActual(ActualActual::ISDA);
 auto ii=ext::make_shared<UKRPI>();
 Schedule rs=MakeSchedule().from(Date(1,July,2007)).to(Date(1,April,2010)).withFrequency(Monthly);
 Real fd[]={206.1,207.3,208.0,208.9,209.7,210.9,209.8,211.4,212.1,214.0,215.1,216.8,216.5,217.2,218.4,217.7,216.0,212.9,210.1,211.4,211.3,211.5,212.8,213.4,213.4,214.4,215.3,216.0,216.6,218.0,217.9,219.2,220.7,222.8};
 for(Size i=0;i<rs.size();i++) ii->addFixing(rs[i],fd[i],true);
 Handle<YieldTermStructure> nom(ext::make_shared<FlatForward>(ev,0.035,dc));
 std::vector<ext::shared_ptr<BootstrapHelper<ZeroInflationTermStructure>>> h;
 std::pair<Integer,Real> z[]={{2011,3.087},{2012,3.12},{2013,3.059},{2014,3.11},{2015,3.15},{2016,3.207},{2017,3.253},{2018,3.288},{2019,3.314},{2020,3.401},{2022,3.458},{2025,3.52},{2030,3.655},{2035,3.668},{2040,3.695},{2050,3.634},{2060,3.629}};
 for(auto&q:z) h.push_back(ext::make_shared<ZeroCouponInflationSwapHelper>(Handle<Quote>(ext::make_shared<SimpleQuote>(q.second/100)),2*Months,Date(1,June,q.first),UnitedKingdom(),ModifiedFollowing,dc,ii,CPI::Flat));
 Handle<ZeroInflationTermStructure> c(ext::make_shared<PiecewiseZeroInflationCurve<Linear>>(ev,ii->lastFixingDate(),ii->frequency(),dc,h));
 ii=ext::make_shared<UKRPI>(c);
 std::vector<Period> m={3*Years,5*Years,7*Years,10*Years,15*Years,20*Years,30*Years}; std::vector<Rate> ck={.03,.04,.05,.06},fk={-.01,0,.01,.02};
 Real cP[7][4]={{227.6,100.27,38.8,14.94},{345.32,127.9,40.59,14.11},{477.95,170.19,50.62,16.88},{757.81,303.95,107.62,43.61},{1140.73,481.89,168.4,63.65},{1537.6,607.72,172.27,54.87},{2211.67,839.24,184.75,45.03}};
 Real fP[7][4]={{15.62,28.38,53.61,104.6},{21.45,36.73,66.66,129.6},{24.45,42.08,77.04,152.24},{39.25,63.52,109.2,203.44},{36.82,63.62,116.97,232.73},{39.7,67.47,121.79,238.56},{41.48,73.9,139.75,286.75}};
 Matrix C(4,7),F(4,7); for(int i=0;i<4;i++)for(int j=0;j<7;j++){C[i][j]=cP[j][i]/10000;F[i][j]=fP[j][i]/10000;}
 auto go=[&](const char*n,ext::shared_ptr<CPICapFloorTermPriceSurface> s){
  std::cout<<n<<"\n"; 
  for(auto q:std::vector<std::pair<Date,Rate>>{{Date(1,June,2014),.015},{Date(1,June,2014),.045},{Date(1,June,2019),.025},{Date(1,June,2045),.07},{Date(1,June,2011),-.02}})
   std::cout<<s->atmRate(q.first)<<" "<<s->capPrice(q.first,q.second)<<" "<<s->floorPrice(q.first,q.second)<<" "<<s->price(q.first,q.second)<<"\n";
  auto e=ext::make_shared<InterpolatingCPICapFloorEngine>(Handle<CPICapFloorTermPriceSurface>(s));
  for(auto t:{Option::Call,Option::Put})for(auto ip:{CPI::Flat,CPI::Linear})for(auto lag:{2*Months,3*Months}){
   CPICapFloor o(t,1.0,ev,220.,Date(17,September,2018),UnitedKingdom(),Unadjusted,UnitedKingdom(),ModifiedFollowing,0.027,ii,lag,ip); o.setPricingEngine(e); std::cout<<o.NPV()<<" "; }
  std::cout<<"\n";
 };
 go("bilinear",ext::make_shared<InterpolatedCPICapFloorTermPriceSurface<Bilinear>>(1.0,0.03087,2*Months,UnitedKingdom(),ModifiedFollowing,dc,ii,CPI::Flat,nom,ck,fk,m,C,F));
 go("poly",ext::make_shared<InterpolatedCPICapFloorTermPriceSurface<Polynomial>>(1.0,0.03087,2*Months,UnitedKingdom(),ModifiedFollowing,dc,ii,CPI::Linear,nom,ck,fk,m,C,F));
 std::vector<Period> mm; for(auto p:m) mm.push_back(p.length()*12*Months);
 InterpolatedCPICapFloorTermPriceSurface<Bilinear> b(1.0,0.03087,2*Months,UnitedKingdom(),ModifiedFollowing,dc,ii,CPI::Flat,nom,ck,fk,mm,C,F);
 std::cout<<"months "<<b.capPrice(3*Years,0.01)<<" years ";
 InterpolatedCPICapFloorTermPriceSurface<Bilinear> b2(1.0,0.03087,2*Months,UnitedKingdom(),ModifiedFollowing,dc,ii,CPI::Flat,nom,ck,fk,m,C,F); std::cout<<b2.capPrice(3*Years,0.01)<<" ";
 InterpolatedCPICapFloorTermPriceSurface<Bilinear> b3(1e4,0.03087,2*Months,UnitedKingdom(),ModifiedFollowing,dc,ii,CPI::Flat,nom,ck,fk,m,C*1e4,F*1e4); std::cout<<"nominal 1e4 "<<b3.capPrice(3*Years,0.01)<<"\n";
 // raw polynomial
 std::vector<Real> x={0,1,3,4},y={0,1,2,4}; Matrix Z(4,4); for(int i=0;i<4;i++)for(int j=0;j<4;j++)Z[i][j]=std::exp(0.3*y[i])*(1+x[j]*x[j])+x[j]*y[i];
 Polynomial2DSpline p(x.begin(),x.end(),y.begin(),y.end(),Z); std::cout<<p(0.5,0.5)<<" "<<p(2.2,3.1)<<" "<<p(3.5,1.7)<<" "<<p(4.5,4.5,true)<<"\n";
}
