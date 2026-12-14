#include <ql/quantlib.hpp>
#include <iostream>
#include <iomanip>
using namespace QuantLib;
int main(){ std::cout<<std::setprecision(15); Date today(22,November,2004); Settings::instance().evaluationDate()=today;
 typedef std::vector<std::pair<Date,Real>> Ev;
 Handle<YieldTermStructure> rf(ext::make_shared<FlatForward>(today,0.025,Actual360())), dc(ext::make_shared<FlatForward>(today,0.03,Actual360()));
 auto ix=ext::make_shared<USDLibor>(6*Months,rf);
 Schedule sch(Date(30,November,2004),Date(30,November,2008),Period(Semiannual),UnitedStates(UnitedStates::GovernmentBond),ModifiedFollowing,ModifiedFollowing,DateGeneration::Backward,false);
 auto ev=ext::make_shared<Ev>(Ev{{Date(1,March,2006),700},{Date(1,June,2007),400},{Date(15,July,2011),2000}});
 auto risk=ext::make_shared<EventSet>(ev,Date(1,January,2000),Date(31,December,2020));
 auto nr=ext::make_shared<ProportionalNotionalRisk>(ext::make_shared<NoOffset>(),500,1500);
 FloatingCatBond b(1,1e6,sch,ix,ActualActual(ActualActual::ISMA),nr,ModifiedFollowing,1,{}, {},{}, {},false,100.0,Date(30,November,2004));
 setCouponPricer(b.cashflows(),ext::make_shared<BlackIborCouponPricer>());
 b.setPricingEngine(ext::make_shared<MonteCarloCatBondEngine>(risk,dc));
 std::cout<<b.NPV()<<" "<<b.settlementValue()<<" "<<b.cleanPrice()<<" "<<b.lossProbability()<<" "<<b.exhaustionProbability()<<" "<<b.expectedLoss()<<"\n";
 auto &m=UnitOfMeasureConversionManager::instance(); 
 for(auto p: {std::make_pair(UnitOfMeasure(KilolitreUnitOfMeasure()),UnitOfMeasure(MBUnitOfMeasure())),{LitreUnitOfMeasure(),KilolitreUnitOfMeasure()},{GallonUnitOfMeasure(),LitreUnitOfMeasure()}}){
  auto c=m.lookup(NullCommodityType(),p.first,p.second); std::cout<<c.source().code()<<" "<<c.target().code()<<" "<<c.conversionFactor()<<" "<<c.convert(Quantity(NullCommodityType(),p.first,1000)).amount()<<" "<<c.convert(Quantity(NullCommodityType(),p.second,1000)).amount()<<"\n"; }
}
