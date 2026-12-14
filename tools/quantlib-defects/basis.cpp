#include <ql/cashflows/iborcoupon.hpp>
#include <ql/compounding.hpp>
#include <ql/experimental/basismodels/swaptioncfs.hpp>
#include <ql/experimental/basismodels/tenoroptionletvts.hpp>
#include <ql/experimental/basismodels/tenorswaptionvts.hpp>
#include <ql/indexes/ibor/euribor.hpp>
#include <ql/instruments/vanillaswap.hpp>
#include <ql/instruments/swaption.hpp>
#include <ql/pricingengines/swap/discountingswapengine.hpp>
#include <ql/termstructures/volatility/optionlet/strippedoptionlet.hpp>
#include <ql/termstructures/volatility/optionlet/strippedoptionletadapter.hpp>
#include <ql/termstructures/volatility/swaption/swaptionvolmatrix.hpp>
#include <ql/termstructures/yield/zerocurve.hpp>
#include <ql/math/interpolations/cubicinterpolation.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/time/calendars/target.hpp>
#include <ql/time/daycounters/thirty360.hpp>
using namespace QuantLib;
// auxiliary data
Period termsData[] = {
    Period(0, Days),   Period(1, Years), Period(2, Years),  Period(3, Years),
    Period(5, Years),  Period(7, Years), Period(10, Years), Period(15, Years),
    Period(20, Years), Period(61, Years) // avoid extrapolation issues with 30y caplets
};
std::vector<Period> terms(termsData, termsData + 10);

Real discRatesData[] = {-0.00147407, -0.001761684, -0.001736745, -0.00119244, 0.000896055,
                        0.003537077, 0.007213824,  0.011391278,  0.013334611, 0.013982809};
std::vector<Real> discRates(discRatesData, discRatesData + 10);

Real proj3mRatesData[] = {-0.000483439, -0.000578569, -0.000383832, 0.000272656, 0.002478699,
                          0.005100113,  0.008750643,  0.012788095,  0.014534052, 0.014942896};
std::vector<Real> proj3mRates(proj3mRatesData, proj3mRatesData + 10);

Real proj6mRatesData[] = {0.000233608, 0.000218862, 0.000504018, 0.001240556, 0.003554415,
                          0.006153921, 0.009688264, 0.013521628, 0.015136391, 0.015377704};
std::vector<Real> proj6mRates(proj6mRatesData, proj6mRatesData + 10);

Handle<YieldTermStructure> getYTS(const std::vector<Period>& terms,
                                  const std::vector<Real>& rates,
                                  const Real spread = 0.0) {
    Date today = Settings::instance().evaluationDate();
    std::vector<Date> dates;
    dates.reserve(terms.size());
    for (auto term : terms)
        dates.push_back(NullCalendar().advance(today, term, Unadjusted));
    std::vector<Real> ratesPlusSpread(rates);
    for (Real& k : ratesPlusSpread)
        k += spread;
    ext::shared_ptr<YieldTermStructure> ts =
        ext::shared_ptr<YieldTermStructure>(new InterpolatedZeroCurve<Cubic>(
                dates, ratesPlusSpread, Actual365Fixed(), NullCalendar()));
    return RelinkableHandle<YieldTermStructure>(ts);
}

Period capletTermsData[] = {Period(1, Years),  Period(2, Years),  Period(3, Years),
                            Period(5, Years),  Period(7, Years),  Period(10, Years),
                            Period(15, Years), Period(20, Years), Period(25, Years),
                            Period(30, Years)};
std::vector<Period> capletTerms(capletTermsData, capletTermsData + 10);

Real capletStrikesData[] = {-0.0050, 0.0000, 0.0050, 0.0100, 0.0150, 0.0200, 0.0300, 0.0500};
std::vector<Real> capletStrikes(capletStrikesData, capletStrikesData + 8);


Handle<OptionletVolatilityStructure> getOptionletTS() {
    Date today = Settings::instance().evaluationDate();
    std::vector<Date> dates;
    dates.reserve(capletTerms.size());
    for (auto& capletTerm : capletTerms)
        dates.push_back(TARGET().advance(today, capletTerm, Following));
    // set up vol data manually
    std::vector<std::vector<Real> > capletVols =
        {
            {0.003010094, 0.002628065, 0.00456118,  0.006731268, 0.008678572, 0.010570881, 0.014149552, 0.021000638},
            {0.004173715, 0.003727039, 0.004180263, 0.005726083, 0.006905876, 0.008263514, 0.010555395, 0.014976523},
            {0.005870143, 0.005334526, 0.005599775, 0.006633987, 0.007773317, 0.009036581, 0.011474391, 0.016277549},
            {0.007458597, 0.007207522, 0.007263995, 0.007308727, 0.007813586, 0.008274858, 0.009743988, 0.012555171},
            {0.007711531, 0.007608826, 0.007572816, 0.007684107, 0.007971932, 0.008283118, 0.009268828, 0.011574083},
            {0.007619605, 0.007639059, 0.007719825, 0.007823373, 0.00800813,  0.008113384, 0.008616374, 0.009785436},
            {0.007312199, 0.007352993, 0.007369116, 0.007468333, 0.007515657, 0.00767695,  0.008020447, 0.009072769},
            {0.006905851, 0.006966315, 0.007056413, 0.007116494, 0.007259661, 0.00733308,  0.007667563, 0.008419696},
            {0.006529553, 0.006630731, 0.006749022, 0.006858027, 0.007001959, 0.007139097, 0.007390404, 0.008036255},
            {0.006225482, 0.006404012, 0.00651594,  0.006642273, 0.006640887, 0.006885713, 0.007093024, 0.00767373}
        };
    // create quotes
    std::vector<std::vector<Handle<Quote> > > capletVolQuotes;
    for (auto& capletVol : capletVols) {
        std::vector<Handle<Quote> > row;
        row.reserve(capletVol.size());
        for (Real j : capletVol)
            row.push_back(RelinkableHandle<Quote>(ext::shared_ptr<Quote>(new SimpleQuote(j))));
        capletVolQuotes.push_back(row);
    }
    Handle<YieldTermStructure> curve3m = getYTS(terms, proj3mRates);
    ext::shared_ptr<IborIndex> index(new Euribor3M(curve3m));
    ext::shared_ptr<StrippedOptionletBase> tmp1(
            new StrippedOptionlet(2, TARGET(), Following, index, dates, capletStrikes,
                                  capletVolQuotes, Actual365Fixed(), Normal, 0.0));
    ext::shared_ptr<StrippedOptionletAdapter> tmp2(new StrippedOptionletAdapter(tmp1));
    return RelinkableHandle<OptionletVolatilityStructure>(tmp2);
}

Period swaptionVTSTermsData[] = {
    Period(1, Years), Period(5, Years), Period(10, Years), Period(20, Years), Period(30, Years),
};
std::vector<Period> swaptionVTSTerms(swaptionVTSTermsData, swaptionVTSTermsData + 5);

Handle<SwaptionVolatilityStructure> getSwaptionVTS() {
    std::vector<std::vector<Real> > swaptionVols =
        {
            {0.002616, 0.00468, 0.0056, 0.005852, 0.005823},
            {0.006213, 0.00643, 0.006622, 0.006124, 0.005958},
            {0.006658, 0.006723, 0.006602, 0.005802, 0.005464},
            {0.005728, 0.005814, 0.005663, 0.004689, 0.004276},
            {0.005041, 0.005059, 0.004746, 0.003927, 0.003608}
        };
    std::vector<std::vector<Handle<Quote> > > swaptionVolQuotes;
    for (auto& swaptionVol : swaptionVols) {
        std::vector<Handle<Quote> > row;
        row.reserve(swaptionVol.size());
        for (Real j : swaptionVol)
            row.push_back(RelinkableHandle<Quote>(ext::shared_ptr<Quote>(new SimpleQuote(j))));
        swaptionVolQuotes.push_back(row);
    }
    ext::shared_ptr<SwaptionVolatilityStructure> tmp(
            new SwaptionVolatilityMatrix(TARGET(), Following, swaptionVTSTerms, swaptionVTSTerms,
                                         swaptionVolQuotes, Actual365Fixed(), true, Normal));
    return RelinkableHandle<SwaptionVolatilityStructure>(tmp);
}

#include <ql/quantlib.hpp>
#include <iostream>
#include <iomanip>
int main(){
 Date today(8,February,2018); Settings::instance().evaluationDate()=today; std::cout<<std::setprecision(15);
 auto disc=getYTS(terms,discRates), p3=getYTS(terms,proj3mRates), p6=getYTS(terms,proj6mRates);
 auto e3=ext::make_shared<Euribor3M>(p3); auto e6=ext::make_shared<Euribor6M>(p6);
 { // cash flows
  TARGET cal; Date s=cal.advance(today,5*Years,Following), e=cal.advance(s,10*Years,Following), x=cal.advance(s,-2*Days,Preceding);
  Schedule fs(s,e,1*Years,cal,ModifiedFollowing,ModifiedFollowing,DateGeneration::Backward,false), fl(s,e,6*Months,cal,ModifiedFollowing,ModifiedFollowing,DateGeneration::Backward,false);
  auto sw=ext::make_shared<VanillaSwap>(Swap::Payer,10000.0,fs,0.03,Thirty360(Thirty360::BondBasis),fl,e6,0.0,e6->dayCounter());
  auto swn=ext::make_shared<Swaption>(sw,ext::make_shared<EuropeanExercise>(x));
  for(bool c:{true,false}){ SwaptionCashFlows cf(swn,disc,c);
   std::cout<<"cfs "<<c<<" n="<<cf.floatTimes().size()<<" ex="<<cf.exerciseTimes()[0];
   for(Size k:{Size(0),Size(1),Size(2),Size(20),Size(21)}) std::cout<<" ("<<cf.floatTimes()[k]<<", "<<cf.floatWeights()[k]<<")";
   std::cout<<" fixed "<<cf.fixedTimes()[3]<<" "<<cf.fixedWeights()[3]<<" "<<cf.annuityWeights()[3]<<"\n"; } }
 { std::vector<Real> t{0.0,50.0}, r{0.3,0.5}, b{0.9,0.2};
  auto rho=ext::make_shared<LinearInterpolation>(t.begin(),t.end(),r.begin()), be=ext::make_shared<LinearInterpolation>(t.begin(),t.end(),b.begin());
  auto corr=ext::make_shared<TenorOptionletVTS::TwoParameterCorrelation>(rho,be);
  auto base=getOptionletTS(); std::cout<<"ref "<<base->referenceDate()<<"\n";
  std::cout<<"basevol "<<base->volatility(5*Years,0.012,true)<<"\n";
  TenorOptionletVTS v(base,e3,e6,corr);
  for(Integer y:{1,5,10,25}) for(Real k:{0.0,0.012,0.03}){ Date d=v.optionDateFromTenor(y*Years); auto sm=v.smileSection(d,true);
    std::cout<<"opt "<<y<<" "<<k<<" "<<v.volatility(d,k,true)<<" atm "<<sm->atmLevel()<<" min "<<sm->minStrike()<<"\n"; } 
  auto e12=ext::make_shared<Euribor1Y>(p6); TenorOptionletVTS w(base,e3,e12,corr); std::cout<<"opt12 "<<w.volatility(w.optionDateFromTenor(5*Years),0.012,true)<<"\n"; }
 { auto base=getSwaptionVTS();
  TenorSwaptionVTS v(base,disc,e6,e3,1*Years,1*Years,Thirty360(Thirty360::BondBasis),Thirty360(Thirty360::BondBasis));
  TenorSwaptionVTS w(base,disc,e6,e3,1*Years,6*Months,Thirty360(Thirty360::BondBasis),Actual360());
  for(auto o:{1,5,10}) for(auto l:{1,5,20}){ Date d=base->optionDateFromTenor(o*Years);
    std::cout<<"swn "<<o<<" "<<l<<" base "<<base->volatility(d,l*Years,0.01,true)<<" "<<v.volatility(d,l*Years,0.01,true)<<" "<<w.volatility(d,l*Years,0.01,true)<<" atm "<<w.smileSection(d,l*Years,true)->atmLevel()<<"\n"; } }
}
