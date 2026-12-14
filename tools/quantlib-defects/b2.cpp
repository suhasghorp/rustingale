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
struct Sec: SmileSection{ Sec(Time t):SmileSection(t,Actual365Fixed(),Normal,0.0){} Real minStrike()const override{return 0;} Real maxStrike()const override{return 0.1;} Real atmLevel()const override{return Null<Real>();} Volatility volatilityImpl(Rate k)const override{return 0.005+0.1*k;}};
struct Vts: SwaptionVolatilityStructure{ Period p{30,Years}; Vts(Date d):SwaptionVolatilityStructure(d,TARGET(),Following,Actual365Fixed()){} Date maxDate()const override{return Date::maxDate();} Rate minStrike()const override{return 0;} Rate maxStrike()const override{return .1;} const Period& maxSwapTenor()const override{return p;} ext::shared_ptr<SmileSection> smileSectionImpl(Time t,Time)const override{return ext::make_shared<Sec>(t);} Volatility volatilityImpl(Time,Time,Rate k)const override{return .005+.1*k;} VolatilityType volatilityType()const override{return Normal;} };
int main(){ Date today(8,February,2018); Settings::instance().evaluationDate()=today; std::cout<<std::setprecision(12);
 auto disc=getYTS(terms,discRates); auto e3=ext::make_shared<Euribor3M>(getYTS(terms,proj3mRates)); auto e6=ext::make_shared<Euribor6M>(getYTS(terms,proj6mRates));
 Handle<SwaptionVolatilityStructure> base(ext::make_shared<Vts>(today));
 for(int same:{1,0}) for(int m:{84,90}){ TenorSwaptionVTS v(base,disc,e6,e3,1*Years,same?1*Years:3*Months,Thirty360(Thirty360::BondBasis),same?DayCounter(Thirty360(Thirty360::BondBasis)):DayCounter(Actual360()));
  auto se=v.smileSection(v.optionDateFromTenor(5*Years),m*Months,true); Real atm=se->atmLevel(), v0=se->volatility(atm), slope=(se->volatility(atm+.01)-v0)/.01;
  std::cout<<same<<" "<<m<<" atm "<<atm<<" vol "<<v0<<" slope "<<slope<<"\n"; }
 BetaRisk r(100,1,10,15); auto sim=r.newSimulation(Date(2,January,2015),Date(2,January,2018)); std::vector<std::pair<Date,Real>> p; Real c=0; for(int i=0;i<100000;++i){sim->nextPath(p); c+=p.size();} std::cout<<"mean events "<<c/100000<<"\n"; }
