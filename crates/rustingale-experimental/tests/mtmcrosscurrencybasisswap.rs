//! Port of QuantLib `test-suite/mtmcrosscurrencybasisswap.cpp`.
//!
//! C++ attaches FX-reset pricers to the swap's cash flows; here the flows
//! are converted at a pricer's rates. The historical FX rates, global in
//! C++, are given to the pricers and engines.

use std::sync::Arc;

use rustingale_cashflows::{CashFlow, Coupon, Leg, SimpleCashFlow, downcast_cashflow};
use rustingale_core::{Integer, Natural, Quote, Rate, Real, Result, SimpleQuote, Spread};
use rustingale_currencies::{
    Currency, EURCurrency, ExchangeRate, ExchangeRateManager, GBPCurrency, JPYCurrency, USDCurrency,
};
use rustingale_engines::DiscountingConstNotionalCrossCurrencySwapEngine;
use rustingale_experimental::{
    CrossCurrencyBasisSwapHelperTerms, CrossCurrencyHelperLeg, CrossCurrencyHelperTerms,
    DiscountingFxResetPricer, DiscountingMtmCrossCurrencyBasisSwapEngine, FxConvertedCoupon, FxLeg,
    FxReset, FxResetConvention, FxResetCoupon, FxResetFlow, FxResetNotionalExchange, FxResetPricer,
    FxResetTerms, MtmCrossCurrencyBasisSwap, MtmCrossCurrencyBasisSwapRateHelper,
    MtmCrossCurrencyBasisSwapResults, MtmCrossCurrencyBasisSwapTerms, convert_fx_reset_leg,
};
use rustingale_indexes::ibor::{Estr, Euribor, JPYLibor, Sofr, USDLibor};
use rustingale_indexes::{IborIndex, Index, InterestRateIndex, OvernightIndex};
use rustingale_instruments::{
    ConstNotionalCrossCurrencyBasisSwap, CrossCurrencyFloatingLegTerms, FloatingLegIndex,
    OvernightConventions, PricingEngine,
};
use rustingale_math::Extrapolator;
use rustingale_math::interpolations::LogLinear;
use rustingale_termstructures::YieldTermStructure;
use rustingale_termstructures::bootstrap::BootstrapHelper;
use rustingale_termstructures::yields::{FlatForward, PiecewiseYieldCurve, YieldBootstrapTrait};
use rustingale_time::calendars::{
    JointCalendar, JointCalendarRule, Target, UnitedStates, UnitedStatesMarket,
};
use rustingale_time::daycounters::{Actual360, Actual365Fixed};
use rustingale_time::{
    BusinessDayConvention, Calendar, Date, DateGenerationRule, Month, Period, Schedule, TimeUnit,
};

type Curve = Arc<dyn YieldTermStructure>;

const FOLLOWING: BusinessDayConvention = BusinessDayConvention::Following;
const MODIFIED: BusinessDayConvention = BusinessDayConvention::ModifiedFollowing;
const NOTIONAL: Real = 10_000_000.0;

fn date(day: Integer, month: Month, year: Integer) -> Date {
    Date::new(day, month, year).unwrap()
}

fn september_2018() -> Date {
    date(11, Month::September, 2018)
}

fn july_2024() -> Date {
    date(1, Month::July, 2024)
}

fn months(n: Integer) -> Period {
    Period::new(n, TimeUnit::Months)
}

fn target() -> Calendar {
    Target::new().into()
}

fn fx_calendar() -> Calendar {
    JointCalendar::new(
        vec![
            target(),
            UnitedStates::new(UnitedStatesMarket::Settlement).into(),
        ],
        JointCalendarRule::JoinHolidays,
    )
    .into()
}

fn advance(d: Date, n: Integer, units: TimeUnit) -> Date {
    target().advance(d, n, units, FOLLOWING, false).unwrap()
}

fn flat_curve(reference: Date, rate: Rate) -> Curve {
    Arc::new(FlatForward::continuous(reference, rate, Actual360::new().into()).unwrap())
}

fn quote(value: Real) -> Arc<dyn Quote> {
    Arc::new(SimpleQuote::new(value))
}

fn discount(curve: &Curve, d: Date) -> Real {
    curve.discount(d, false).unwrap()
}

fn assert_close(calculated: Real, expected: Real, relative: Real) {
    assert!(
        (calculated - expected).abs() <= relative * expected.abs(),
        "{calculated} instead of {expected}"
    );
}

fn assert_small(value: Real, tolerance: Real) {
    assert!(value.abs() < tolerance, "{value} is not small");
}

/// Two currencies with their discount curves and three-month indices, which
/// forecast on them. The spot rate is in units of the domestic currency per
/// unit of the foreign one.
#[derive(Clone)]
struct Market {
    today: Date,
    domestic: (Currency, Curve, Arc<IborIndex>),
    foreign: (Currency, Curve, Arc<IborIndex>),
}

fn euribor(curve: &Curve) -> Arc<IborIndex> {
    let index = Euribor::with_forwarding(months(3), Some(Arc::clone(curve)));
    Arc::new(index.unwrap().into_ibor())
}

fn usd_libor(curve: &Curve) -> Arc<IborIndex> {
    let index = USDLibor::with_forwarding(months(3), Some(Arc::clone(curve)));
    Arc::new(index.unwrap().into_ibor())
}

impl Market {
    /// Dollars domestic, euros foreign.
    fn usd_eur(today: Date, usd_rate: Rate, eur_rate: Rate) -> Self {
        let usd = flat_curve(today, usd_rate);
        let eur = flat_curve(today, eur_rate);
        Self {
            today,
            domestic: (USDCurrency::new(), Arc::clone(&usd), usd_libor(&usd)),
            foreign: (EURCurrency::new(), Arc::clone(&eur), euribor(&eur)),
        }
    }

    fn engine(&self, spot_fx: Real) -> DiscountingMtmCrossCurrencyBasisSwapEngine {
        self.engine_on(quote(spot_fx))
    }

    fn engine_on(&self, spot_fx: Arc<dyn Quote>) -> DiscountingMtmCrossCurrencyBasisSwapEngine {
        DiscountingMtmCrossCurrencyBasisSwapEngine::new(
            self.domestic.0.clone(),
            Arc::clone(&self.domestic.1),
            self.foreign.0.clone(),
            Arc::clone(&self.foreign.1),
            spot_fx,
            self.today,
        )
    }

    fn constant_notional_value(
        &self,
        swap: &ConstNotionalCrossCurrencyBasisSwap,
        spot_fx: Real,
    ) -> Real {
        DiscountingConstNotionalCrossCurrencySwapEngine::new(
            self.domestic.0.clone(),
            Arc::clone(&self.domestic.1),
            self.foreign.0.clone(),
            Arc::clone(&self.foreign.1),
            quote(spot_fx),
            self.today,
        )
        .calculate(swap)
        .unwrap()
        .value()
    }

    /// A leg in the domestic currency.
    fn domestic_leg(&self, nominal: Real, schedule: &Schedule, spread: Spread) -> LegTerms {
        leg_terms(&self.domestic, nominal, schedule, spread)
    }

    /// A leg in the foreign currency.
    fn foreign_leg(&self, nominal: Real, schedule: &Schedule, spread: Spread) -> LegTerms {
        leg_terms(&self.foreign, nominal, schedule, spread)
    }
}

type LegTerms = CrossCurrencyFloatingLegTerms;

fn leg_terms(
    (currency, _, index): &(Currency, Curve, Arc<IborIndex>),
    nominal: Real,
    schedule: &Schedule,
    spread: Spread,
) -> LegTerms {
    LegTerms::new(
        nominal,
        currency.clone(),
        schedule.clone(),
        FloatingLegIndex::Ibor(Arc::clone(index)),
        spread,
    )
}

fn quarterly(
    start: Date,
    tenor: Period,
    convention: BusinessDayConvention,
    rule: DateGenerationRule,
) -> Schedule {
    Schedule::new(
        start,
        start + tenor,
        months(3),
        target(),
        convention,
        convention,
        rule,
        false,
        None,
        None,
    )
    .unwrap()
}

/// Pays `fx_base` and receives `fx_quote`.
fn mtm_terms(
    fx_base: LegTerms,
    fx_quote: LegTerms,
    resettable: FxLeg,
) -> MtmCrossCurrencyBasisSwapTerms {
    MtmCrossCurrencyBasisSwapTerms::new(FxLeg::Base, fx_base, fx_quote, resettable)
}

fn mtm_swap(fx_base: LegTerms, fx_quote: LegTerms, resettable: FxLeg) -> MtmCrossCurrencyBasisSwap {
    MtmCrossCurrencyBasisSwap::new(mtm_terms(fx_base, fx_quote, resettable)).unwrap()
}

fn fixings(rates: &[(ExchangeRate, Date)]) -> Arc<ExchangeRateManager> {
    let mut manager = ExchangeRateManager::new();
    for (rate, d) in rates {
        manager.add_for_range(rate.clone(), *d, *d).unwrap();
    }
    Arc::new(manager)
}

fn coupons(swap: &MtmCrossCurrencyBasisSwap) -> Vec<&FxResetCoupon> {
    swap.resetting_leg()
        .iter()
        .filter_map(FxResetFlow::as_coupon)
        .collect()
}

fn exchanges(swap: &MtmCrossCurrencyBasisSwap) -> Vec<&FxResetNotionalExchange> {
    swap.resetting_leg()
        .iter()
        .filter_map(FxResetFlow::as_notional_exchange)
        .collect()
}

/// `testFairFxQuoteSpreadRepricesToZero`. The C++ swap is already at par, as
/// the indices forecast on the discount curves; a spread on the other leg
/// (not in QuantLib's suite) makes the fair one matter.
#[test]
fn fair_fx_quote_spread_reprices_to_zero() {
    let market = Market::usd_eur(september_2018(), 0.02, 0.01);
    let start = advance(market.today, 2, TimeUnit::Days);
    let schedule = quarterly(start, months(60), MODIFIED, DateGenerationRule::Backward);
    let spot_fx = 1.10;
    let engine = market.engine(spot_fx);
    for usd_spread in [0.0, 25.0e-4] {
        let swap = |eur_spread| {
            mtm_swap(
                market.domestic_leg(NOTIONAL, &schedule, usd_spread),
                market.foreign_leg(NOTIONAL / spot_fx, &schedule, eur_spread),
                FxLeg::Quote,
            )
        };
        let flat = swap(0.0);
        let fair = flat
            .fair_spread(FxLeg::Quote, &engine.calculate(&flat).unwrap())
            .unwrap();
        assert_small(fair - usd_spread, 1.0e-4);
        assert_small(engine.calculate(&swap(fair)).unwrap().value(), 1.0e-2);
    }
}

/// The swaps of `testRepricesToParOffHelperBootstrappedCurve`: the leg in the
/// collateral currency, the one with the basis and the one that is reset.
#[derive(Clone, Copy)]
struct ParSwaps {
    collateral: FxLeg,
    basis: FxLeg,
    resettable: FxLeg,
}

const PAR_FIXING_DAYS: Natural = 2;

/// Tenors in years and bases in basis points.
const PAR_QUOTES: [(Integer, Real); 5] = [
    (1, -14.5),
    (2, -20.5),
    (5, -26.5),
    (10, -26.25),
    (30, -20.50),
];

impl ParSwaps {
    /// A helper on the forecast market, which also gives the collateral
    /// curve.
    fn helper(
        self,
        forecast: &Market,
        (tenor, bp): (Integer, Real),
    ) -> Arc<MtmCrossCurrencyBasisSwapRateHelper> {
        let leg = |index| CrossCurrencyHelperLeg::new(FloatingLegIndex::Ibor(index));
        let collateral_curve = match self.collateral {
            FxLeg::Base => &forecast.foreign.1,
            FxLeg::Quote => &forecast.domestic.1,
        };
        let tenor = Period::new(tenor, TimeUnit::Years);
        let terms = CrossCurrencyBasisSwapHelperTerms {
            common: CrossCurrencyHelperTerms::new(tenor, 2, target(), FOLLOWING, false),
            fx_base: leg(Arc::clone(&forecast.foreign.2)),
            fx_quote: leg(Arc::clone(&forecast.domestic.2)),
            collateral_curve: Arc::clone(collateral_curve),
            collateral_leg: self.collateral,
            basis_leg: self.basis,
            use_indexed_coupons: None,
        };
        let resets = FxResetTerms {
            fixing_days: PAR_FIXING_DAYS,
            fixing_calendar: Some(target()),
            ..FxResetTerms::new(self.resettable)
        };
        let basis = quote(bp * 1.0e-4);
        Arc::new(
            MtmCrossCurrencyBasisSwapRateHelper::new(basis, terms, resets, forecast.today).unwrap(),
        )
    }

    /// The forecast market with the bootstrapped curve discounting the leg
    /// that is not in the collateral currency.
    fn discount_market(
        self,
        forecast: &Market,
        helpers: &[Arc<MtmCrossCurrencyBasisSwapRateHelper>],
    ) -> Market {
        let mut curve = PiecewiseYieldCurve::new(
            forecast.today,
            helpers
                .iter()
                .map(|h| Arc::clone(h) as Arc<dyn BootstrapHelper<dyn YieldTermStructure>>)
                .collect(),
            Actual365Fixed::new().into(),
            LogLinear,
            YieldBootstrapTrait::Discount,
        )
        .unwrap();
        curve.enable_extrapolation();
        let mut market = forecast.clone();
        match self.collateral {
            FxLeg::Base => market.domestic.1 = Arc::new(curve),
            FxLeg::Quote => market.foreign.1 = Arc::new(curve),
        }
        market
    }

    fn check(self, forecast: &Market) {
        let tolerance = 1.0e-8;
        let settlement = advance(forecast.today, 2, TimeUnit::Days);
        let helpers = PAR_QUOTES.map(|quote| self.helper(forecast, quote));
        let market = self.discount_market(forecast, &helpers);
        // unit notionals and spot, matching the helper's convention
        let engine = market.engine(1.0);
        for ((tenor, bp), helper) in PAR_QUOTES.into_iter().zip(&helpers) {
            let basis = bp * 1.0e-4;
            let schedule = quarterly(
                settlement,
                Period::new(tenor, TimeUnit::Years),
                FOLLOWING,
                DateGenerationRule::Backward,
            );
            let spread = |leg| if leg == self.basis { basis } else { 0.0 };
            let swap = MtmCrossCurrencyBasisSwap::new(MtmCrossCurrencyBasisSwapTerms {
                fx_reset_fixing_days: PAR_FIXING_DAYS,
                fx_reset_fixing_calendar: Some(target()),
                ..mtm_terms(
                    market.foreign_leg(1.0, &schedule, spread(FxLeg::Base)),
                    market.domestic_leg(1.0, &schedule, spread(FxLeg::Quote)),
                    self.resettable,
                )
            })
            .unwrap();
            assert_small(engine.calculate(&swap).unwrap().value(), tolerance);

            // the helper's own par swap has the quoted fair spread
            let underlying = helper.swap();
            let convention = underlying.fx_reset_convention();
            assert_eq!(convention.fixing_days(), PAR_FIXING_DAYS);
            assert_eq!(convention.fixing_calendar(), Some(&target()));
            let reset = coupons(underlying)[0].fx_reset();
            assert_eq!(
                reset.fixing_date(),
                advance(reset.value_date(), -2, TimeUnit::Days)
            );
            let results = engine.calculate(underlying).unwrap();
            let fair = underlying.fair_spread(self.basis, &results).unwrap();
            assert_small(fair - basis, tolerance);
        }
    }
}

/// `testRepricesToParOffHelperBootstrappedCurve`.
#[test]
fn reprices_to_par_off_helper_bootstrapped_curve() {
    let today = target().adjust(date(6, Month::September, 2013), FOLLOWING);
    let flat = |rate| -> Curve {
        Arc::new(FlatForward::continuous(today, rate, Actual365Fixed::new().into()).unwrap())
    };
    let (eur, usd) = (flat(0.007), flat(0.015));
    let forecast = Market {
        today,
        domestic: (USDCurrency::new(), Arc::clone(&usd), usd_libor(&usd)),
        foreign: (EURCurrency::new(), Arc::clone(&eur), euribor(&eur)),
    };
    let legs = [FxLeg::Quote, FxLeg::Base];
    for collateral in legs {
        for basis in legs {
            for resettable in legs {
                ParSwaps {
                    collateral,
                    basis,
                    resettable,
                }
                .check(&forecast);
            }
        }
    }
}

/// `testFxResetObservationDatesAndProjection`.
#[test]
fn fx_reset_observation_dates_and_projection() {
    let market = Market::usd_eur(july_2024(), 0.05, 0.01);
    let start = date(8, Month::July, 2024);
    let schedule = quarterly(start, months(6), FOLLOWING, DateGenerationRule::Forward);
    let convention = FxResetConvention::new(2, Some(fx_calendar())).unwrap();
    let spot_fx = 1.10;
    let swap = MtmCrossCurrencyBasisSwap::new(MtmCrossCurrencyBasisSwapTerms {
        fx_reset_fixing_days: 2,
        fx_reset_fixing_calendar: Some(fx_calendar()),
        ..mtm_terms(
            market.foreign_leg(NOTIONAL, &schedule, 0.0),
            market.domestic_leg(NOTIONAL * spot_fx, &schedule, 0.0),
            FxLeg::Quote,
        )
    })
    .unwrap();
    assert_eq!(swap.fx_reset_convention(), &convention);
    let results = market.engine(spot_fx).calculate(&swap).unwrap();
    let automatic_npv = results.value();

    // 4 July is a US holiday
    let first_coupon = coupons(&swap)[0];
    let first_reset = first_coupon.fx_reset();
    assert_eq!(first_reset.fixing_date(), date(3, Month::July, 2024));
    assert_eq!(first_reset.value_date(), start);
    let spot_settle = convention.value_date(market.today).unwrap();
    assert_eq!(spot_settle, date(3, Month::July, 2024));
    assert_eq!(
        convention.value_date(first_reset.fixing_date()).unwrap(),
        start
    );
    let first_exchange = exchanges(&swap)[0];
    assert!(first_exchange.previous_reset().is_none());
    assert_eq!(first_exchange.current_reset(), Some(first_reset));

    let (usd, eur) = (&market.domestic, &market.foreign);
    let pricer = DiscountingFxResetPricer::new(
        (eur.0.clone(), Arc::clone(&eur.1)),
        (usd.0.clone(), Arc::clone(&usd.1)),
        quote(spot_fx),
        true,
        market.today,
    )
    .with_spot_fx_settle_date(spot_settle);
    let reference_fx = spot_fx * discount(&usd.1, spot_settle) / discount(&eur.1, spot_settle);
    let expected_forward = reference_fx * discount(&eur.1, start) / discount(&usd.1, start);
    assert_eq!(results.fx_reset_rates.len(), coupons(&swap).len());
    assert_eq!(results.fx_reset_notionals.len(), coupons(&swap).len());
    for ((coupon, &rate), &notional) in coupons(&swap)
        .into_iter()
        .zip(&results.fx_reset_rates)
        .zip(&results.fx_reset_notionals)
    {
        let expected = pricer.fx_rate(coupon.fx_reset()).unwrap();
        assert_close(rate, expected, 1.0e-12);
        assert_close(notional, NOTIONAL * expected, 1.0e-12);
    }
    assert_close(results.fx_reset_rates[0], expected_forward, 1.0e-12);

    // the rates and notionals follow the spot
    let bumped = market.engine(1.20).calculate(&swap).unwrap();
    let ratio = 1.20 / spot_fx;
    assert_close(
        bumped.fx_reset_rates[0],
        results.fx_reset_rates[0] * ratio,
        1.0e-12,
    );
    assert_close(
        bumped.fx_reset_notionals[0],
        results.fx_reset_notionals[0] * ratio,
        1.0e-12,
    );

    let converted = first_coupon.at_rate(pricer.fx_rate(first_reset).unwrap());
    assert_close(converted.nominal(), NOTIONAL * expected_forward, 1.0e-12);

    // the settlement date derived from the reset convention
    let npv = |fx, settle| {
        market
            .engine(fx)
            .with_spot_fx_settle_date(settle)
            .calculate(&swap)
            .unwrap()
            .value()
    };
    assert_small(
        npv(spot_fx, spot_settle) - automatic_npv,
        1.0e-10 * NOTIONAL,
    );
    // the equivalent quote for settlement on the reference date
    assert_small(
        npv(reference_fx, market.today) - automatic_npv,
        1.0e-10 * NOTIONAL,
    );
}

/// `testResetFixingStateUsesEvaluationDate`.
#[test]
fn reset_fixing_state_uses_evaluation_date() {
    let today = july_2024();
    let spot_date = advance(today, 2, TimeUnit::Days);
    let spot_fx = 1.10;
    let pricer = DiscountingFxResetPricer::new(
        (EURCurrency::new(), flat_curve(spot_date, 0.01)),
        (USDCurrency::new(), flat_curve(spot_date, 0.05)),
        quote(spot_fx),
        true,
        today,
    )
    .with_spot_fx_settle_date(spot_date);
    let reset = FxReset::new(today, spot_date).unwrap();
    // forecast as long as today's fixing is not published, although it
    // precedes the curves' reference date
    assert_close(pricer.fx_rate(&reset).unwrap(), spot_fx, 1.0e-14);

    let published = 1.25;
    let rate = ExchangeRate::new(EURCurrency::new(), USDCurrency::new(), published).unwrap();
    let with_fixing = pricer.clone().with_fx_fixings(fixings(&[(rate, today)]));
    assert_close(with_fixing.fx_rate(&reset).unwrap(), published, 1.0e-14);

    let enforced = |pricer: &DiscountingFxResetPricer| {
        pricer
            .clone()
            .with_enforced_todays_fixing(true)
            .fx_rate(&reset)
    };
    assert!(enforced(&pricer).is_err());
    assert!(enforced(&pricer.clone().with_fx_fixings(fixings(&[]))).is_err());
    assert_close(enforced(&with_fixing).unwrap(), published, 1.0e-14);
}

/// `testKnownFxResetBeforeAccrualStart`.
#[test]
fn known_fx_reset_before_accrual_start() {
    let market = Market::usd_eur(date(5, Month::July, 2024), 0.05, 0.01);
    let start = date(8, Month::July, 2024);
    let schedule = quarterly(start, months(6), FOLLOWING, DateGenerationRule::Forward);
    let fx_fixing_date = date(3, Month::July, 2024);
    let fixed_fx = 1.25;
    for ((_, _, index), fixing) in [(&market.foreign, 0.01), (&market.domestic, 0.05)] {
        let d = index.fixing_date(start).unwrap();
        if d < market.today {
            index.add_fixing(d, fixing, false).unwrap();
        }
    }
    let swap = MtmCrossCurrencyBasisSwap::new(MtmCrossCurrencyBasisSwapTerms {
        fx_reset_fixing_days: 2,
        fx_reset_fixing_calendar: Some(fx_calendar()),
        ..mtm_terms(
            market.foreign_leg(NOTIONAL, &schedule, 0.0),
            market.domestic_leg(NOTIONAL * 1.10, &schedule, 0.0),
            FxLeg::Quote,
        )
    })
    .unwrap();
    let rate = ExchangeRate::new(EURCurrency::new(), USDCurrency::new(), fixed_fx).unwrap();
    let results = market
        .engine(1.10)
        .with_fx_fixings(fixings(&[(rate, fx_fixing_date)]))
        .calculate(&swap)
        .unwrap();
    let reset = coupons(&swap)[0].fx_reset();
    assert_eq!(reset.fixing_date(), fx_fixing_date);
    assert_eq!(reset.value_date(), start);
    assert_close(results.fx_reset_rates[0], fixed_fx, 1.0e-14);
    assert_close(results.fx_reset_notionals[0], NOTIONAL * fixed_fx, 1.0e-14);
    // without the fixing the swap cannot be priced
    assert!(market.engine(1.10).calculate(&swap).is_err());
}

/// `testResettableLegCashFlowsMatchLegResults`.
#[test]
fn resettable_leg_cash_flows_match_leg_results() {
    let market = Market::usd_eur(september_2018(), 0.02, 0.01);
    let start = advance(market.today, 2, TimeUnit::Days);
    let schedule = quarterly(start, months(60), MODIFIED, DateGenerationRule::Backward);
    let spot_fx = 1.10;
    let swap = mtm_swap(
        market.domestic_leg(NOTIONAL, &schedule, 0.0),
        market.foreign_leg(NOTIONAL / spot_fx, &schedule, 10.0e-4),
        FxLeg::Quote,
    );
    assert!(swap.fx_reset_convention().fixing_calendar().is_none());
    let results = market.engine(spot_fx).calculate(&swap).unwrap();
    let leg_npv = results
        .cross_currency
        .in_ccy_leg_npv(FxLeg::Quote.index())
        .unwrap();

    let (usd, eur) = (&market.domestic, &market.foreign);
    let pricer = DiscountingFxResetPricer::new(
        (usd.0.clone(), Arc::clone(&usd.1)),
        (eur.0.clone(), Arc::clone(&eur.1)),
        quote(spot_fx),
        false,
        market.today,
    );
    let leg = convert_fx_reset_leg(swap.resetting_leg(), &pricer).unwrap();
    let npv: Real = leg
        .iter()
        .map(|cf| cf.amount(market.today).unwrap() * discount(&eur.1, cf.date()))
        .sum();
    assert_small(npv - leg_npv, 1.0e-8 * NOTIONAL);

    // the notional is the constant leg's at the forward rate, in euros per
    // dollar, of the period's start
    let converted: Vec<_> = leg
        .iter()
        .filter_map(|cf| downcast_cashflow::<FxConvertedCoupon>(cf.as_ref()))
        .collect();
    for coupon in &converted {
        let reset = coupon.accrual_start_date();
        let expected = NOTIONAL / spot_fx * discount(&usd.1, reset) / discount(&eur.1, reset);
        assert_close(coupon.nominal(), expected, 1.0e-10);
    }
    assert_eq!(converted.len(), 20);
    assert_eq!(coupons(&swap).len(), converted.len());
    assert_eq!(exchanges(&swap).len(), converted.len() + 1);
}

/// `testSameDayResetUsesSpot`.
#[test]
fn same_day_reset_uses_spot() {
    let market = Market::usd_eur(september_2018(), 0.02, 0.01);
    let schedule = quarterly(
        market.today,
        months(3),
        MODIFIED,
        DateGenerationRule::Forward,
    );
    let spot_fx = 1.10;
    let swap = mtm_swap(
        market.domestic_leg(NOTIONAL, &schedule, 0.0),
        market.foreign_leg(NOTIONAL / spot_fx, &schedule, 0.0),
        FxLeg::Quote,
    );
    add_past_fixings(&swap, market.today, [0.02, 0.01]);
    let results = market.engine(spot_fx).calculate(&swap).unwrap();
    assert_close(results.fx_reset_rates[0], 1.0 / spot_fx, 1.0e-14);
}

/// Gives the indices of both legs their fixings up to `today`, the first
/// rate being for the base-currency leg, which must be the constant one.
fn add_past_fixings(swap: &MtmCrossCurrencyBasisSwap, today: Date, rates: [Rate; 2]) {
    let resetting: Leg = coupons(swap)
        .into_iter()
        .map(|c| Arc::clone(c.underlying()))
        .collect();
    let (base, quote) = match swap.terms().resettable_leg {
        FxLeg::Quote => (swap.constant_leg(), &resetting),
        FxLeg::Base => (&resetting, swap.constant_leg()),
    };
    for (leg, rate) in [base, quote].into_iter().zip(rates) {
        for coupon in leg.iter().filter_map(|cf| cf.as_floating_coupon()) {
            let d = coupon.fixing_date().unwrap();
            if d <= today {
                coupon.index().add_fixing(d, rate, true).unwrap();
            }
        }
    }
}

/// `testFxSettlementAndNpvDateConsistency`.
#[test]
fn fx_settlement_and_npv_date_consistency() {
    let market = Market::usd_eur(september_2018(), 0.03, 0.01);
    let today = market.today;
    let start = advance(today, 2, TimeUnit::Days);
    let schedule = quarterly(start, months(24), MODIFIED, DateGenerationRule::Forward);
    let reference_spot = 1.10;
    let swap = mtm_swap(
        market.domestic_leg(NOTIONAL, &schedule, 0.0),
        market.foreign_leg(NOTIONAL / reference_spot, &schedule, 15.0e-4),
        FxLeg::Quote,
    );
    let (usd, eur) = (&market.domestic.1, &market.foreign.1);
    let reference_npv = market
        .engine(reference_spot)
        .calculate(&swap)
        .unwrap()
        .value();
    let tolerance = 1.0e-10 * NOTIONAL;

    let fx_settle = advance(today, 6, TimeUnit::Months);
    let settlement_fx = reference_spot * discount(eur, fx_settle) / discount(usd, fx_settle);
    let npv = market
        .engine(settlement_fx)
        .with_spot_fx_settle_date(fx_settle)
        .calculate(&swap)
        .unwrap()
        .value();
    assert_small(npv - reference_npv, tolerance);

    let npv_date = advance(today, 9, TimeUnit::Months);
    let forward = market
        .engine(reference_spot)
        .with_npv_date(npv_date)
        .calculate(&swap)
        .unwrap();
    let npv_date_discount = discount(usd, npv_date);
    assert_small(
        forward.value() * npv_date_discount - reference_npv,
        tolerance,
    );
    assert_close(forward.npv_date_discount, npv_date_discount, 1.0e-12);
}

/// `testSeasonedResetPeriodNeedsExchangeRate`.
#[test]
fn seasoned_reset_period_needs_exchange_rate() {
    let market = Market::usd_eur(september_2018(), 0.02, 0.01);
    let schedule = quarterly(
        date(11, Month::August, 2018),
        months(6),
        MODIFIED,
        DateGenerationRule::Forward,
    );
    let swap = mtm_swap(
        market.domestic_leg(NOTIONAL, &schedule, 0.0),
        market.foreign_leg(NOTIONAL / 1.10, &schedule, 0.0),
        FxLeg::Base,
    );
    add_past_fixings(&swap, market.today, [0.02, 0.01]);
    let error = market.engine(1.10).calculate(&swap).unwrap_err();
    assert!(error.to_string().contains("FX fixing"), "{error}");
}

/// A three-month period that started a month ago. Its notional is known, so
/// the swap is worth the same as a constant-notional one.
fn seasoned_schedule(today: Date) -> Schedule {
    let start = advance(today, -1, TimeUnit::Months);
    quarterly(start, months(3), MODIFIED, DateGenerationRule::Forward)
}

/// Checks `swap` against the constant-notional swap with `realized` as the
/// notional of the resettable leg.
fn check_against_constant_notional(
    market: &Market,
    swap: &MtmCrossCurrencyBasisSwap,
    realized: Real,
    spot_fx: Real,
    fx_fixings: Arc<ExchangeRateManager>,
) -> (
    MtmCrossCurrencyBasisSwapResults,
    ConstNotionalCrossCurrencyBasisSwap,
) {
    let terms = swap.terms();
    let mut legs = [terms.fx_base.clone(), terms.fx_quote.clone()];
    legs[terms.resettable_leg.index()].nominal = realized;
    let tolerance = 1.0e-6 * legs[terms.resettable_leg.other().index()].nominal;
    let [base, quote] = legs;
    let reference = ConstNotionalCrossCurrencyBasisSwap::new(base, quote, None, false).unwrap();
    let results = market
        .engine(spot_fx)
        .with_fx_fixings(fx_fixings)
        .calculate(swap)
        .unwrap();
    let expected = market.constant_notional_value(&reference, spot_fx);
    assert_small(results.value() - expected, tolerance);
    (results, reference)
}

/// `testSeasonedTriangulatedResetMatchesConstantNotional`.
#[test]
fn seasoned_triangulated_reset_matches_constant_notional() {
    let market = Market::usd_eur(september_2018(), 0.02, 0.01);
    let schedule = seasoned_schedule(market.today);
    let spot_fx = 1.10;
    let realized_fx = 0.92; // euros per dollar, deliberately not 1 / spot_fx
    let swap = mtm_swap(
        market.domestic_leg(NOTIONAL, &schedule, 0.0),
        market.foreign_leg(NOTIONAL / spot_fx, &schedule, 25.0e-4),
        FxLeg::Quote,
    );
    add_past_fixings(&swap, market.today, [0.021, 0.012]);
    let reset = coupons(&swap)[0].accrual_start_date();
    let usd_gbp = 0.80;
    let fx_fixings = fixings(&[
        (
            ExchangeRate::new(USDCurrency::new(), GBPCurrency::new(), usd_gbp).unwrap(),
            reset,
        ),
        (
            ExchangeRate::new(
                GBPCurrency::new(),
                EURCurrency::new(),
                realized_fx / usd_gbp,
            )
            .unwrap(),
            reset,
        ),
    ]);
    let realized = NOTIONAL * realized_fx;
    check_against_constant_notional(&market, &swap, realized, spot_fx, fx_fixings);
}

/// `testSeasonedEurUsdMarketExchangeRate`.
#[test]
fn seasoned_eur_usd_market_exchange_rate() {
    let market = Market::usd_eur(september_2018(), 0.02, 0.01);
    let schedule = seasoned_schedule(market.today);
    let market_fx = 1.10;
    let realized = NOTIONAL * market_fx;
    let swap = mtm_swap(
        market.foreign_leg(NOTIONAL, &schedule, 20.0e-4),
        market.domestic_leg(realized, &schedule, 0.0),
        FxLeg::Quote,
    );
    add_past_fixings(&swap, market.today, [0.011, 0.021]);
    let reset = coupons(&swap)[0].accrual_start_date();
    let rate = ExchangeRate::new(EURCurrency::new(), USDCurrency::new(), market_fx).unwrap();
    check_against_constant_notional(
        &market,
        &swap,
        realized,
        market_fx,
        fixings(&[(rate, reset)]),
    );
}

/// `testSeasonedUsdJpyMarketExchangeRate`.
#[test]
fn seasoned_usd_jpy_market_exchange_rate() {
    let today = september_2018();
    let usd = flat_curve(today, 0.02);
    let jpy = flat_curve(today, 0.001);
    let jpy_index = JPYLibor::with_forwarding(months(3), Some(Arc::clone(&jpy))).unwrap();
    let market = Market {
        today,
        domestic: (JPYCurrency::new(), jpy, Arc::new(jpy_index.into_ibor())),
        foreign: (USDCurrency::new(), Arc::clone(&usd), usd_libor(&usd)),
    };
    let schedule = seasoned_schedule(today);
    let jpy_notional = 1_500_000_000.0;
    let market_fx = 150.0;
    let realized = jpy_notional / market_fx;
    // the rate is stored as yen per dollar, the inverse of the reset's
    let swap = mtm_swap(
        market.foreign_leg(realized, &schedule, 0.0),
        market.domestic_leg(jpy_notional, &schedule, 15.0e-4),
        FxLeg::Base,
    );
    add_past_fixings(&swap, today, [0.021, 0.0005]);
    let reset = coupons(&swap)[0].accrual_start_date();
    let rate = ExchangeRate::new(USDCurrency::new(), JPYCurrency::new(), market_fx).unwrap();
    check_against_constant_notional(
        &market,
        &swap,
        realized,
        market_fx,
        fixings(&[(rate, reset)]),
    );
}

/// `testSeasonedOvernightLegsMatchConstantNotional`.
#[test]
fn seasoned_overnight_legs_match_constant_notional() {
    let market = Market::usd_eur(september_2018(), 0.02, 0.01);
    let today = market.today;
    let schedule = seasoned_schedule(today);
    let start = schedule.start_date().unwrap();
    let overnight = |index: OvernightIndex, rate| {
        let mut d = start;
        while d < today {
            if index.fixing_calendar().is_business_day(d) {
                index.add_fixing(d, rate, true).unwrap();
            }
            d += 1;
        }
        FloatingLegIndex::Overnight(Arc::new(index), OvernightConventions::default())
    };
    let sofr = Sofr::with_forwarding(Some(Arc::clone(&market.domestic.1))).into_overnight();
    let estr = Estr::with_forwarding(Some(Arc::clone(&market.foreign.1))).into_overnight();
    let spot_fx = 1.10;
    let realized_fx = 0.92;
    let realized = NOTIONAL * realized_fx;
    let swap = mtm_swap(
        LegTerms {
            index: overnight(sofr, 0.021),
            ..market.domestic_leg(NOTIONAL, &schedule, 0.0)
        },
        LegTerms {
            index: overnight(estr, 0.012),
            ..market.foreign_leg(NOTIONAL / spot_fx, &schedule, 25.0e-4)
        },
        FxLeg::Quote,
    );
    let rate = ExchangeRate::new(USDCurrency::new(), EURCurrency::new(), realized_fx).unwrap();
    let (results, reference) = check_against_constant_notional(
        &market,
        &swap,
        realized,
        spot_fx,
        fixings(&[(rate, start)]),
    );

    // the converted coupon accrues like the one on the realized notional
    let coupon = coupons(&swap)[0].at_rate(results.fx_reset_rates[0]);
    let reference_leg = reference.cross_currency_swap().swap().leg(1).unwrap();
    let expected = reference_leg.iter().find_map(|cf| cf.as_coupon()).unwrap();
    assert_close(coupon.nominal(), expected.nominal(), 1.0e-10);
    let accrued = |c: &dyn Coupon| c.accrued_amount(today, today).unwrap();
    assert!(accrued(expected) > 0.0);
    assert_close(accrued(&coupon), accrued(expected), 1.0e-10);
    assert_close(
        coupon.amount(today).unwrap(),
        expected.amount(today).unwrap(),
        1.0e-10,
    );
}

/// `testResetExchangePaymentDates`.
#[test]
fn reset_exchange_payment_dates() {
    let market = Market::usd_eur(september_2018(), 0.02, 0.01);
    let calendar = target();
    let preceding = BusinessDayConvention::Preceding;
    let start = date(15, Month::September, 2018); // a Saturday
    let schedule = quarterly(
        start,
        months(12),
        BusinessDayConvention::Unadjusted,
        DateGenerationRule::Forward,
    );
    let spot_fx = 1.10;
    let lagged = |leg| LegTerms {
        payment_lag: 2,
        ..leg
    };
    let swap = MtmCrossCurrencyBasisSwap::new(MtmCrossCurrencyBasisSwapTerms {
        fx_base_payment_convention: preceding,
        fx_quote_payment_convention: preceding,
        ..mtm_terms(
            lagged(market.domestic_leg(NOTIONAL, &schedule, 0.0)),
            lagged(market.foreign_leg(NOTIONAL / spot_fx, &schedule, 0.0)),
            FxLeg::Quote,
        )
    })
    .unwrap();
    assert!(market.engine(spot_fx).calculate(&swap).is_ok());

    let (exchanges, coupons) = (exchanges(&swap), coupons(&swap));
    assert_eq!(exchanges.len(), coupons.len() + 1);
    let (first, last) = (exchanges[0], exchanges[coupons.len()]);
    assert_eq!(first.date(), calendar.adjust(start, preceding));
    assert_eq!(last.date(), calendar.adjust(start + months(12), preceding));
    for exchange in &exchanges[1..coupons.len()] {
        assert_eq!(
            exchange.date(),
            exchange.current_reset().unwrap().value_date()
        );
    }
    // both legs exchange notionals on the same business days
    let constant: Vec<_> = swap
        .constant_leg()
        .iter()
        .filter(|cf| downcast_cashflow::<SimpleCashFlow>(cf.as_ref()).is_some())
        .map(|cf| cf.date())
        .collect();
    assert_eq!(constant, [first.date(), last.date()]);
    assert_ne!(coupons[coupons.len() - 1].date(), last.date());
}

/// Not in QuantLib's suite: rejected arguments.
#[test]
fn bad_arguments_are_rejected() {
    let market = Market::usd_eur(september_2018(), 0.02, 0.01);
    let (today, tomorrow) = (market.today, market.today + 1);
    assert!(FxReset::new(tomorrow, today).is_err());
    assert!(FxResetConvention::new(2, None).is_err());
    assert!(FxResetNotionalExchange::new(today, 1.0, None, None).is_err());
    let reset = FxReset::new(today, today).unwrap();
    let not_a_coupon = Arc::new(SimpleCashFlow::new(1.0, today).unwrap());
    assert!(FxResetCoupon::new(not_a_coupon, 1.0, reset).is_err());

    let schedule = quarterly(today, months(12), MODIFIED, DateGenerationRule::Forward);
    let build = |base: LegTerms, quote: LegTerms| -> Result<_> {
        MtmCrossCurrencyBasisSwap::new(mtm_terms(base, quote, FxLeg::Quote))
    };
    let usd = |nominal| market.domestic_leg(nominal, &schedule, 0.0);
    let eur = |nominal| market.foreign_leg(nominal, &schedule, 0.0);
    assert!(build(usd(1.0), eur(1.0)).is_ok());
    assert!(build(usd(0.0), eur(1.0)).is_err());
    // C++ would discount both legs on one curve
    assert!(build(usd(1.0), usd(1.0)).is_err());

    let swap = build(usd(1.0), eur(1.0)).unwrap();
    let engine = || market.engine(1.10);
    let yesterday = today - 1;
    assert!(
        engine()
            .with_settlement_date(yesterday)
            .calculate(&swap)
            .is_err()
    );
    assert!(engine().with_npv_date(yesterday).calculate(&swap).is_err());
    assert!(
        engine()
            .with_spot_fx_settle_date(yesterday)
            .calculate(&swap)
            .is_err()
    );
    let wrong_currency = Market {
        foreign: (
            JPYCurrency::new(),
            market.foreign.1.clone(),
            market.foreign.2.clone(),
        ),
        ..market.clone()
    };
    assert!(wrong_currency.engine(1.10).calculate(&swap).is_err());
}

/// Not in QuantLib's suite: receiving the base-currency leg changes the
/// sign of the value, and an expired swap is worth nothing.
#[test]
fn paid_leg_and_expiry() {
    let market = Market::usd_eur(september_2018(), 0.02, 0.01);
    let start = advance(market.today, 2, TimeUnit::Days);
    let schedule = quarterly(start, months(12), MODIFIED, DateGenerationRule::Forward);
    let swap = |paid_leg| {
        MtmCrossCurrencyBasisSwap::new(MtmCrossCurrencyBasisSwapTerms {
            paid_leg,
            ..mtm_terms(
                market.domestic_leg(NOTIONAL, &schedule, 30.0e-4),
                market.foreign_leg(NOTIONAL / 1.10, &schedule, 0.0),
                FxLeg::Quote,
            )
        })
        .unwrap()
    };
    let engine = market.engine(1.10);
    let paying = engine.calculate(&swap(FxLeg::Base)).unwrap();
    let receiving = engine.calculate(&swap(FxLeg::Quote)).unwrap();
    assert!(paying.value() < -1_000.0);
    assert_close(receiving.value(), -paying.value(), 1.0e-12);
    assert_eq!(receiving.fx_reset_rates, paying.fx_reset_rates);

    let later = Market::usd_eur(date(1, Month::October, 2020), 0.02, 0.01);
    let expired = later.engine(1.10).calculate(&swap(FxLeg::Base)).unwrap();
    assert_eq!(expired.value(), 0.0);
    assert_eq!(expired.fx_reset_rates, [] as [Real; 0]);
    assert!(
        swap(FxLeg::Base)
            .fair_spread(FxLeg::Base, &expired)
            .is_err()
    );
}

/// Not in QuantLib's suite: values from the C++ library for a seasoned swap
/// with spreads, a gearing, payment lags, FX fixing days, a later NPV date
/// and forecast curves other than the discount curves.
#[test]
fn seasoned_swap_matches_cpp() {
    let today = september_2018();
    let start = date(10, Month::August, 2018);
    let fixing_date = date(8, Month::August, 2018);
    let eur_index = euribor(&flat_curve(today, 0.007));
    let usd_index = usd_libor(&flat_curve(today, 0.024));
    eur_index.add_fixing(fixing_date, -0.0032, false).unwrap();
    usd_index.add_fixing(fixing_date, 0.0233, false).unwrap();
    let market = Market {
        today,
        domestic: (USDCurrency::new(), flat_curve(today, 0.02), usd_index),
        foreign: (EURCurrency::new(), flat_curve(today, 0.01), eur_index),
    };
    let rate = ExchangeRate::new(EURCurrency::new(), USDCurrency::new(), 1.16).unwrap();
    let engine = market
        .engine(1.17)
        .with_npv_date(date(20, Month::September, 2018))
        .with_fx_fixings(fixings(&[(rate, fixing_date)]));
    let schedule = quarterly(start, months(24), MODIFIED, DateGenerationRule::Forward);
    // value, fair spreads, BPS and in-currency values, base leg first
    let cases = [
        (
            FxLeg::Quote,
            -200_713.703_728_688_9,
            [0.007_334_490_756_945_033, -0.008_064_701_889_304_339],
            [2_351.794_728_529_713, -2_343.499_007_003_87],
            [9_900_236.225_658_804, -11_786_242.610_478_99],
        ),
        (
            FxLeg::Base,
            -195_004.585_500_313,
            [0.007_294_219_660_460_123, -0.008_024_420_934_190_177],
            [2_295.732_784_119_569, -2_287.599_204_752_768],
            [9_816_175.966_258_91, -11_682_163.863_184_35],
        ),
    ];
    for (resettable, npv, fair_spreads, bps, in_ccy_npv) in cases {
        let swap = MtmCrossCurrencyBasisSwap::new(MtmCrossCurrencyBasisSwapTerms {
            paid_leg: FxLeg::Quote,
            fx_reset_fixing_days: 2,
            fx_reset_fixing_calendar: Some(target()),
            fx_quote_payment_convention: MODIFIED,
            ..mtm_terms(
                LegTerms {
                    payment_lag: 2,
                    ..market.foreign_leg(10.0e6, &schedule, -12.0e-4)
                },
                LegTerms {
                    payment_lag: 1,
                    gearing: 1.1,
                    ..market.domestic_leg(11.5e6, &schedule, 5.0e-4)
                },
                resettable,
            )
        })
        .unwrap();
        let results = engine.calculate(&swap).unwrap();
        assert_small(results.value() - npv, 1.0e-6);
        for leg in [FxLeg::Base, FxLeg::Quote] {
            let i = leg.index();
            let legs = &results.cross_currency;
            assert_close(legs.leg_bps(i).unwrap(), bps[i], 1.0e-12);
            assert_close(legs.in_ccy_leg_npv(i).unwrap(), in_ccy_npv[i], 1.0e-12);
            let fair = swap.fair_spread(leg, &results).unwrap();
            assert_close(fair, fair_spreads[i], 1.0e-9);
        }
    }
}
