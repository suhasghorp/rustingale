//! Port of QuantLib `test-suite/crosscurrencyratehelpers.cpp`.

use std::sync::Arc;

use rustingale_cashflows::{
    BlackIborCouponPricer, CashFlow, CashFlows, Coupon, FixedRateLeg, FloatingRateCoupon, IborLeg,
    Leg, SimpleCashFlow, StubIborCoupon, StubIndexConvention, StubIndexSelection,
    downcast_cashflow,
};
use rustingale_core::{
    Compounding, Integer, Natural, Quote, Rate, Real, Result, SimpleQuote, Size, Spread,
};
use rustingale_currencies::{
    Currency, EURCurrency, ExchangeRate, ExchangeRateManager, USDCurrency,
};
use rustingale_engines::{DiscountingConstNotionalCrossCurrencySwapEngine, DiscountingSwapEngine};
use rustingale_experimental::{
    ConstNotionalCrossCurrencyBasisSwapRateHelper, ConstNotionalCrossCurrencySwapRateHelper,
    CrossCurrencyBasisSwapHelperTerms, CrossCurrencyHelperFixedLeg, CrossCurrencyHelperLeg,
    CrossCurrencyHelperTerms, DiscountingMtmCrossCurrencyBasisSwapEngine, FxLeg, FxResetCoupon,
    FxResetFlow, FxResetTerms, MtmCrossCurrencyBasisSwap, MtmCrossCurrencyBasisSwapRateHelper,
    MtmCrossCurrencyBasisSwapTerms,
};
use rustingale_indexes::ibor::{Bkbm2M, Bkbm3M, Eonia, Euribor3M, Sofr, USDLibor};
use rustingale_indexes::{IborIndex, Index, InterestRateIndex, OvernightIndex};
use rustingale_instruments::{FloatingLegIndex, OvernightConventions, PricingEngine, Swap};
use rustingale_math::Extrapolator;
use rustingale_math::interpolations::LogLinear;
use rustingale_termstructures::YieldTermStructure;
use rustingale_termstructures::bootstrap::BootstrapHelper;
use rustingale_termstructures::yields::{FlatForward, PiecewiseYieldCurve, YieldBootstrapTrait};
use rustingale_time::calendars::{
    JointCalendar, JointCalendarRule, NewZealand, Target, UnitedStates, UnitedStatesMarket,
    WeekendsOnly,
};
use rustingale_time::daycounters::{Actual360, Actual365Fixed, Thirty360, Thirty360Convention};
use rustingale_time::{
    BusinessDayConvention, Calendar, Date, DateGenerationRule, DayCounter, Frequency, MakeSchedule,
    Month, Period, Schedule, TimeUnit,
};

type Curve = Arc<dyn YieldTermStructure>;
type Helper = Arc<dyn BootstrapHelper<dyn YieldTermStructure>>;

const FOLLOWING: BusinessDayConvention = BusinessDayConvention::Following;
const MODIFIED: BusinessDayConvention = BusinessDayConvention::ModifiedFollowing;

/// N. Moreni, A. Pallavicini (2015), FX Modelling in Collateralized Markets:
/// foreign measures, basis curves and pricing formulae; section 4.2.1,
/// table 2. Tenors in months and bases in basis points.
const BASIS_DATA: [(Integer, Real); 11] = [
    (12, -14.5),
    (18, -18.5),
    (24, -20.5),
    (36, -23.75),
    (48, -25.5),
    (60, -26.5),
    (84, -26.75),
    (120, -26.25),
    (180, -24.75),
    (240, -23.25),
    (360, -20.50),
];

fn date(day: Integer, month: Month, year: Integer) -> Date {
    Date::new(day, month, year).unwrap()
}

/// The evaluation date of the basis-swap market.
fn september_2013() -> Date {
    date(6, Month::September, 2013)
}

fn months(n: Integer) -> Period {
    Period::new(n, TimeUnit::Months)
}

fn years(n: Integer) -> Period {
    Period::new(n, TimeUnit::Years)
}

fn target() -> Calendar {
    Target::new().into()
}

fn a365() -> DayCounter {
    Actual365Fixed::new().into()
}

fn bond_basis() -> DayCounter {
    Thirty360::new(Thirty360Convention::BondBasis).into()
}

fn quote(value: Real) -> Arc<dyn Quote> {
    Arc::new(SimpleQuote::new(value))
}

fn flat_rate(reference: Date, rate: Rate, day_counter: DayCounter) -> Curve {
    Arc::new(FlatForward::continuous(reference, rate, day_counter).unwrap())
}

fn advance(calendar: &Calendar, d: Date, days: Integer) -> Date {
    calendar
        .advance(d, days, TimeUnit::Days, FOLLOWING, false)
        .unwrap()
}

fn assert_small(value: Real, tolerance: Real) {
    assert!(value.abs() < tolerance, "{value} is not small");
}

fn bootstrap(reference: Date, helpers: Vec<Helper>) -> Curve {
    let mut curve = PiecewiseYieldCurve::new(
        reference,
        helpers,
        a365(),
        LogLinear,
        YieldBootstrapTrait::Discount,
    )
    .unwrap();
    curve.enable_extrapolation();
    Arc::new(curve)
}

fn assert_quotes_reproduced(helpers: &[Helper], curve: &Curve) {
    for helper in helpers {
        let implied = helper.implied_quote(curve.as_ref()).unwrap();
        assert_small(implied - helper.quote().unwrap(), 1.0e-10);
    }
}

fn ibor_leg(index: &Arc<IborIndex>) -> CrossCurrencyHelperLeg {
    CrossCurrencyHelperLeg::new(FloatingLegIndex::Ibor(Arc::clone(index)))
}

fn overnight_leg(index: &Arc<OvernightIndex>) -> CrossCurrencyHelperLeg {
    CrossCurrencyHelperLeg::new(FloatingLegIndex::Overnight(
        Arc::clone(index),
        OvernightConventions::default(),
    ))
}

fn paying(
    leg: CrossCurrencyHelperLeg,
    payment_frequency: Option<Frequency>,
) -> CrossCurrencyHelperLeg {
    CrossCurrencyHelperLeg {
        payment_frequency,
        ..leg
    }
}

/// The EUR/USD basis-swap market of most tests (C++'s `CommonVars`). The
/// indices forecast on the curves that also serve as collateral curves.
struct Market {
    today: Date,
    eur_curve: Curve,
    usd_curve: Curve,
    eur_index: Arc<IborIndex>,
    usd_index: Arc<IborIndex>,
}

impl Market {
    fn new() -> Self {
        let today = target().adjust(september_2013(), FOLLOWING);
        let eur_curve = flat_rate(today, 0.007, a365());
        let usd_curve = flat_rate(today, 0.015, a365());
        Self {
            today,
            eur_index: euribor(&eur_curve),
            usd_index: usd_libor(&usd_curve),
            eur_curve,
            usd_curve,
        }
    }

    fn collateral_curve(&self, collateral_leg: FxLeg) -> &Curve {
        match collateral_leg {
            FxLeg::Base => &self.eur_curve,
            FxLeg::Quote => &self.usd_curve,
        }
    }

    fn ibor_legs(&self) -> [CrossCurrencyHelperLeg; 2] {
        [ibor_leg(&self.eur_index), ibor_leg(&self.usd_index)]
    }

    fn terms(
        &self,
        tenor: Period,
        [fx_base, fx_quote]: [CrossCurrencyHelperLeg; 2],
        collateral_leg: FxLeg,
        basis_leg: FxLeg,
    ) -> CrossCurrencyBasisSwapHelperTerms {
        CrossCurrencyBasisSwapHelperTerms {
            common: CrossCurrencyHelperTerms::new(tenor, 2, target(), FOLLOWING, false),
            fx_base,
            fx_quote,
            collateral_curve: Arc::clone(self.collateral_curve(collateral_leg)),
            collateral_leg,
            basis_leg,
            use_indexed_coupons: None,
        }
    }

    fn const_notional_curve(&self, collateral_leg: FxLeg, basis_leg: FxLeg) -> Curve {
        let helpers = BASIS_DATA
            .iter()
            .map(|&(n, basis)| {
                let terms = self.terms(months(n), self.ibor_legs(), collateral_leg, basis_leg);
                const_notional(basis * 1.0e-4, terms, self.today) as Helper
            })
            .collect();
        bootstrap(self.today, helpers)
    }
}

fn euribor(curve: &Curve) -> Arc<IborIndex> {
    Arc::new(Euribor3M::with_forwarding(Some(Arc::clone(curve))).into_ibor())
}

fn usd_libor(curve: &Curve) -> Arc<IborIndex> {
    let index = USDLibor::with_forwarding(months(3), Some(Arc::clone(curve)));
    Arc::new(index.unwrap().into_ibor())
}

fn const_notional(
    basis: Spread,
    terms: CrossCurrencyBasisSwapHelperTerms,
    today: Date,
) -> Arc<ConstNotionalCrossCurrencyBasisSwapRateHelper> {
    Arc::new(
        ConstNotionalCrossCurrencyBasisSwapRateHelper::new(quote(basis), terms, false, today)
            .unwrap(),
    )
}

fn mtm(
    basis: Spread,
    terms: CrossCurrencyBasisSwapHelperTerms,
    resettable_leg: FxLeg,
    today: Date,
) -> Arc<MtmCrossCurrencyBasisSwapRateHelper> {
    let resets = FxResetTerms::new(resettable_leg);
    Arc::new(MtmCrossCurrencyBasisSwapRateHelper::new(quote(basis), terms, resets, today).unwrap())
}

fn reset_coupons(swap: &MtmCrossCurrencyBasisSwap) -> Vec<&FxResetCoupon> {
    swap.resetting_leg()
        .iter()
        .filter_map(FxResetFlow::as_coupon)
        .collect()
}

/// The first coupon of one leg of a mark-to-market swap.
fn first_mtm_coupon(swap: &MtmCrossCurrencyBasisSwap, leg: FxLeg) -> &dyn CashFlow {
    if leg == swap.terms().resettable_leg {
        reset_coupons(swap)[0].underlying().as_ref()
    } else {
        first_coupon(swap.constant_leg())
    }
}

fn first_coupon(leg: &Leg) -> &dyn CashFlow {
    leg.iter()
        .find(|cf| cf.as_coupon().is_some())
        .expect("a leg with coupons")
        .as_ref()
}

fn uses_indexed_coupons(cash_flow: &dyn CashFlow) -> bool {
    let pricer = cash_flow
        .as_floating_coupon()
        .and_then(FloatingRateCoupon::pricer)
        .unwrap();
    pricer
        .as_any()
        .downcast_ref::<BlackIborCouponPricer>()
        .unwrap()
        .use_indexed_coupon()
}

/// `testIndexedCouponOverrides`. C++ also flips the global default, which
/// is fixed here to par coupons.
#[test]
fn indexed_coupon_overrides() {
    let market = Market::new();
    let today = market.today;
    for (use_indexed_coupons, expected) in [(Some(true), true), (Some(false), false), (None, false)]
    {
        let semiannual = Some(Frequency::Semiannual);
        let legs = market.ibor_legs().map(|leg| paying(leg, semiannual));
        let terms = CrossCurrencyBasisSwapHelperTerms {
            use_indexed_coupons,
            ..market.terms(years(2), legs, FxLeg::Quote, FxLeg::Base)
        };
        let constant = const_notional(-20.0e-4, terms.clone(), today);
        for leg in constant.swap().cross_currency_swap().swap().legs() {
            assert_eq!(uses_indexed_coupons(first_coupon(leg)), expected);
        }
        let resetting = mtm(-20.0e-4, terms.clone(), FxLeg::Quote, today);
        for leg in [FxLeg::Base, FxLeg::Quote] {
            let coupon = first_mtm_coupon(resetting.swap(), leg);
            assert_eq!(uses_indexed_coupons(coupon), expected);
        }
        let fixed_vs_floating = ConstNotionalCrossCurrencySwapRateHelper::new(
            quote(0.01),
            terms.common,
            CrossCurrencyHelperFixedLeg {
                frequency: Frequency::Annual,
                day_count: bond_basis(),
            },
            &ibor_leg(&market.usd_index),
            use_indexed_coupons,
            Arc::clone(&market.usd_curve),
            false,
            today,
        )
        .unwrap();
        let floating_leg = fixed_vs_floating
            .swap()
            .cross_currency_swap()
            .swap()
            .leg(1)
            .unwrap();
        assert_eq!(uses_indexed_coupons(first_coupon(floating_leg)), expected);
    }
}

/// Adds unlagged exchanges of `notional` at the start and end of `leg`.
fn with_exchanges(mut leg: Leg, notional: Real) -> Leg {
    let start = CashFlows::start_date(&leg).unwrap();
    let end = CashFlows::maturity_date(&leg).unwrap();
    for (amount, d) in [(-notional, start), (notional, end)] {
        leg.push(Arc::new(SimpleCashFlow::new(amount, d).unwrap()));
    }
    leg
}

/// The value of receiving `leg`.
fn leg_npv(leg: Leg, curve: &Curve, today: Date) -> Real {
    DiscountingSwapEngine::new(Arc::clone(curve), today)
        .calculate(&Swap::from_legs(vec![leg], &[false]).unwrap())
        .unwrap()
        .value
}

fn check_const_notional_swaps(collateral_leg: FxLeg, basis_leg: FxLeg) {
    let market = Market::new();
    let foreign_curve = market.const_notional_curve(collateral_leg, basis_leg);
    let settlement = advance(&target(), market.today, 2);
    let fx_spot = 1.25;
    for (n, basis) in BASIS_DATA {
        let npv = |leg, index: &Arc<IborIndex>, notional| {
            let schedule = MakeSchedule::new()
                .from(settlement)
                .to(settlement + months(n))
                .with_tenor(index.tenor())
                .with_calendar(target())
                .with_convention(FOLLOWING)
                .backwards()
                .build()
                .unwrap();
            let spread = if leg == basis_leg {
                basis * 1.0e-4
            } else {
                0.0
            };
            let coupons = IborLeg::new(schedule, Arc::clone(index))
                .with_notional(notional)
                .with_spread(spread)
                .build()
                .unwrap();
            let curve = if leg == collateral_leg {
                market.collateral_curve(collateral_leg)
            } else {
                &foreign_curve
            };
            leg_npv(with_exchanges(coupons, notional), curve, market.today)
        };
        let base = fx_spot * npv(FxLeg::Base, &market.eur_index, 1.0);
        let quote = npv(FxLeg::Quote, &market.usd_index, fx_spot);
        assert!((base - quote).abs() < 1.0e-12, "{n}M: {base} and {quote}");
    }
}

/// `testConstNotionalBasisSwapsWithCollateralInQuoteAndBasisInBaseCcy`.
#[test]
fn const_notional_basis_swaps_with_collateral_in_quote_and_basis_in_base_ccy() {
    check_const_notional_swaps(FxLeg::Quote, FxLeg::Base);
}

/// `testConstNotionalBasisSwapsWithCollateralInBaseAndBasisInQuoteCcy`.
#[test]
fn const_notional_basis_swaps_with_collateral_in_base_and_basis_in_quote_ccy() {
    check_const_notional_swaps(FxLeg::Base, FxLeg::Quote);
}

/// `testConstNotionalBasisSwapsWithCollateralAndBasisInBaseCcy`.
#[test]
fn const_notional_basis_swaps_with_collateral_and_basis_in_base_ccy() {
    check_const_notional_swaps(FxLeg::Base, FxLeg::Base);
}

/// `testConstNotionalBasisSwapsWithCollateralAndBasisInQuoteCcy`.
#[test]
fn const_notional_basis_swaps_with_collateral_and_basis_in_quote_ccy() {
    check_const_notional_swaps(FxLeg::Quote, FxLeg::Quote);
}

/// A curve over mark-to-market swaps, with its helpers.
fn resetting_curve(
    market: &Market,
    legs: &[CrossCurrencyHelperLeg; 2],
    payment_lag: Natural,
    (collateral_leg, basis_leg, resettable_leg): (FxLeg, FxLeg, FxLeg),
) -> (Curve, Vec<Helper>) {
    let helpers: Vec<Helper> = BASIS_DATA
        .iter()
        .map(|&(n, basis)| {
            let mut terms = market.terms(months(n), legs.clone(), collateral_leg, basis_leg);
            terms.common.payment_lag = payment_lag;
            mtm(basis * 1.0e-4, terms, resettable_leg, market.today) as Helper
        })
        .collect();
    (bootstrap(market.today, helpers.clone()), helpers)
}

/// The zero rates at the maturities of `helpers`.
fn zero_rates(curve: &Curve, helpers: &[Helper]) -> Vec<Rate> {
    helpers
        .iter()
        .map(|helper| {
            let maturity = helper.maturity_date();
            let time = a365().year_fraction(curve.reference_date(), maturity);
            -curve.discount(maturity, false).unwrap().ln() / time
        })
        .collect()
}

fn assert_rates_close(a: &[Rate], b: &[Rate], tolerance: Real) {
    assert_eq!(a.len(), b.len());
    for (a, b) in a.iter().zip(b) {
        assert!((a - b).abs() <= tolerance, "{a} and {b}");
    }
}

/// The curves over resetting and constant-notional swaps are expected to
/// differ by a few basis points only.
fn check_resetting_swaps(
    market: &Market,
    legs: &[CrossCurrencyHelperLeg; 2],
    payment_lag: Natural,
    roles: (FxLeg, FxLeg, FxLeg),
) {
    let (curve, helpers) = resetting_curve(market, legs, payment_lag, roles);
    let constant = market.const_notional_curve(roles.0, roles.1);
    assert_rates_close(
        &zero_rates(&curve, &helpers),
        &zero_rates(&constant, &helpers),
        5.0e-4,
    );
    assert_quotes_reproduced(&helpers, &curve);
}

/// Collateral in the quote currency, basis on the base-currency leg and
/// resets on the quote-currency one.
const USUAL_ROLES: (FxLeg, FxLeg, FxLeg) = (FxLeg::Quote, FxLeg::Base, FxLeg::Quote);

/// `testResettingBasisSwapsWithCollateralInQuoteAndBasisInBaseCcy`.
#[test]
fn resetting_basis_swaps_with_collateral_in_quote_and_basis_in_base_ccy() {
    let market = Market::new();
    check_resetting_swaps(&market, &market.ibor_legs(), 0, USUAL_ROLES);
}

/// `testResettingBasisSwapsWithCollateralInBaseAndBasisInQuoteCcy`.
#[test]
fn resetting_basis_swaps_with_collateral_in_base_and_basis_in_quote_ccy() {
    let market = Market::new();
    let roles = (FxLeg::Base, FxLeg::Quote, FxLeg::Base);
    check_resetting_swaps(&market, &market.ibor_legs(), 0, roles);
}

/// `testResettingBasisSwapsWithCollateralAndBasisInBaseCcy`.
#[test]
fn resetting_basis_swaps_with_collateral_and_basis_in_base_ccy() {
    let market = Market::new();
    let roles = (FxLeg::Base, FxLeg::Base, FxLeg::Base);
    check_resetting_swaps(&market, &market.ibor_legs(), 0, roles);
}

/// `testResettingBasisSwapsWithCollateralAndBasisInQuoteCcy`.
#[test]
fn resetting_basis_swaps_with_collateral_and_basis_in_quote_ccy() {
    let market = Market::new();
    let roles = (FxLeg::Quote, FxLeg::Quote, FxLeg::Quote);
    check_resetting_swaps(&market, &market.ibor_legs(), 0, roles);
}

fn ibor_legs_paying(
    market: &Market,
    base: Option<Frequency>,
    quote: Option<Frequency>,
) -> [CrossCurrencyHelperLeg; 2] {
    let [base_leg, quote_leg] = market.ibor_legs();
    [paying(base_leg, base), paying(quote_leg, quote)]
}

/// `testResettingBasisSwapsWithArbitraryFreq`.
#[test]
fn resetting_basis_swaps_with_arbitrary_freq() {
    let market = Market::new();
    let legs = ibor_legs_paying(&market, Some(Frequency::Weekly), None);
    check_resetting_swaps(&market, &legs, 0, USUAL_ROLES);
}

/// `testResettingBasisSwapsWithAsymmetricFrequencies`.
#[test]
fn resetting_basis_swaps_with_asymmetric_frequencies() {
    let market = Market::new();
    let legs = ibor_legs_paying(
        &market,
        Some(Frequency::Semiannual),
        Some(Frequency::Quarterly),
    );
    check_resetting_swaps(&market, &legs, 0, USUAL_ROLES);
}

/// Checks that two choices of payment frequencies give the same curve.
fn check_same_curve(first: [Option<Frequency>; 2], second: [Option<Frequency>; 2]) {
    let market = Market::new();
    let zeros = |[base, quote]: [Option<Frequency>; 2]| {
        let legs = ibor_legs_paying(&market, base, quote);
        let (curve, helpers) = resetting_curve(&market, &legs, 0, USUAL_ROLES);
        zero_rates(&curve, &helpers)
    };
    assert_rates_close(&zeros(first), &zeros(second), 1.0e-12);
}

/// `testResettingBasisSwapsTreatNoFrequencyAsUnset`.
#[test]
fn resetting_basis_swaps_treat_no_frequency_as_unset() {
    check_same_curve([None; 2], [Some(Frequency::NoFrequency); 2]);
}

/// `testResettingBasisSwapsQuoteFrequencyDefaultsToBase`.
#[test]
fn resetting_basis_swaps_quote_frequency_defaults_to_base() {
    let semiannual = Some(Frequency::Semiannual);
    check_same_curve([semiannual, None], [semiannual; 2]);
}

/// `testResettingBasisSwapsWithPaymentLag`.
#[test]
fn resetting_basis_swaps_with_payment_lag() {
    let market = Market::new();
    check_resetting_swaps(&market, &market.ibor_legs(), 2, USUAL_ROLES);
}

fn eur_usd_fixing(rate: Real, d: Date) -> Arc<ExchangeRateManager> {
    let mut fixings = ExchangeRateManager::new();
    let rate = ExchangeRate::new(EURCurrency::new(), USDCurrency::new(), rate).unwrap();
    fixings.add_for_range(rate, d, d).unwrap();
    Arc::new(fixings)
}

/// `testMtMHelperMatchesStandaloneWithAsymmetricFxHolidays`.
#[test]
fn mtm_helper_matches_standalone_with_asymmetric_fx_holidays() {
    let today = date(3, Month::July, 2024);
    let start = date(8, Month::July, 2024);
    let fx_calendar: Calendar = JointCalendar::new(
        vec![
            target(),
            UnitedStates::new(UnitedStatesMarket::Settlement).into(),
        ],
        JointCalendarRule::JoinHolidays,
    )
    .into();
    assert_eq!(advance(&target(), today, 3), start);
    assert_eq!(advance(&fx_calendar, start, -2), today);
    // 4 July is a US holiday but a TARGET business day, so that the FX
    // calendar gives another reset date than the legs'
    assert_eq!(advance(&target(), start, -2), date(4, Month::July, 2024));

    let usd_curve = flat_rate(today, 0.030, a365());
    let eur_index = euribor(&flat_rate(today, 0.015, a365()));
    let usd_index = usd_libor(&usd_curve);
    let fixings = eur_usd_fixing(1.25, today);
    let basis = 10.0e-4;
    let helper = MtmCrossCurrencyBasisSwapRateHelper::new(
        quote(basis),
        CrossCurrencyBasisSwapHelperTerms {
            common: CrossCurrencyHelperTerms {
                payment_lag: 2,
                ..CrossCurrencyHelperTerms::new(years(1), 3, target(), FOLLOWING, false)
            },
            fx_base: paying(ibor_leg(&eur_index), Some(Frequency::Quarterly)),
            fx_quote: paying(ibor_leg(&usd_index), Some(Frequency::Semiannual)),
            collateral_curve: Arc::clone(&usd_curve),
            collateral_leg: FxLeg::Quote,
            basis_leg: FxLeg::Quote,
            use_indexed_coupons: None,
        },
        FxResetTerms {
            fixing_days: 2,
            fixing_calendar: Some(fx_calendar.clone()),
            fx_fixings: Some(Arc::clone(&fixings)),
            ..FxResetTerms::new(FxLeg::Quote)
        },
        today,
    );
    let helper = Arc::new(helper.unwrap());
    let eur_curve = bootstrap(today, vec![Arc::clone(&helper) as Helper]);

    let swap = helper.swap();
    let standalone = |fixing_days, fixing_calendar| {
        let terms = swap.terms();
        MtmCrossCurrencyBasisSwap::new(MtmCrossCurrencyBasisSwapTerms {
            fx_reset_fixing_days: fixing_days,
            fx_reset_fixing_calendar: fixing_calendar,
            ..MtmCrossCurrencyBasisSwapTerms::new(
                FxLeg::Base,
                terms.fx_base.clone(),
                terms.fx_quote.clone(),
                FxLeg::Quote,
            )
        })
        .unwrap()
    };
    let engine = DiscountingMtmCrossCurrencyBasisSwapEngine::new(
        USDCurrency::new(),
        usd_curve,
        EURCurrency::new(),
        eur_curve,
        quote(1.0),
        today,
    )
    .with_include_settlement_date_flows(true)
    .with_fx_fixings(fixings);
    let npv_and_fair_spread = |swap: &MtmCrossCurrencyBasisSwap| {
        let results = engine.calculate(swap).unwrap();
        let fair = swap.fair_spread(FxLeg::Quote, &results).unwrap();
        (results.value(), fair)
    };

    let same = standalone(2, Some(fx_calendar));
    assert_eq!(swap.resetting_leg().len(), same.resetting_leg().len());
    for (a, b) in swap.resetting_leg().iter().zip(same.resetting_leg()) {
        assert_eq!(a.date(), b.date());
        assert_eq!(
            a.as_coupon().map(|c| *c.fx_reset()),
            b.as_coupon().map(|c| *c.fx_reset())
        );
    }
    let first_reset = reset_coupons(swap)[0].fx_reset();
    assert_eq!(first_reset.fixing_date(), today);
    assert_eq!(first_reset.value_date(), start);
    let (helper_npv, helper_fair) = npv_and_fair_spread(swap);
    let (npv, fair) = npv_and_fair_spread(&same);
    assert_small(helper_npv - npv, 1.0e-12);
    assert_small(helper_fair - fair, 1.0e-12);
    assert_small(helper_fair - basis, 1.0e-10);

    // without fixing days the first reset is in the future, and projected
    // instead of fixed
    let zero_lag = standalone(0, None);
    assert_eq!(reset_coupons(&zero_lag)[0].fx_reset().fixing_date(), start);
    let (_, zero_lag_fair) = npv_and_fair_spread(&zero_lag);
    assert!((zero_lag_fair - fair).abs() > 1.0e-8);
}

fn overnight_legs(market: &Market, frequency: Option<Frequency>) -> [CrossCurrencyHelperLeg; 2] {
    let eonia = Eonia::with_forwarding(Some(Arc::clone(&market.eur_curve))).into_overnight();
    let sofr = Sofr::with_forwarding(Some(Arc::clone(&market.usd_curve))).into_overnight();
    [eonia, sofr].map(|index| paying(overnight_leg(&Arc::new(index)), frequency))
}

/// `testResettingBasisSwapsWithOvernightIndex`.
#[test]
fn resetting_basis_swaps_with_overnight_index() {
    let market = Market::new();
    let legs = overnight_legs(&market, Some(Frequency::Quarterly));
    check_resetting_swaps(&market, &legs, 0, USUAL_ROLES);
}

/// `testResettingBasisSwapsWithOvernightIndexException`.
#[test]
fn resetting_basis_swaps_with_overnight_index_need_a_frequency() {
    let market = Market::new();
    let helper = MtmCrossCurrencyBasisSwapRateHelper::new(
        quote(0.0),
        market.terms(
            years(1),
            overnight_legs(&market, None),
            FxLeg::Quote,
            FxLeg::Base,
        ),
        FxResetTerms::new(FxLeg::Quote),
        market.today,
    );
    let error = helper.unwrap_err().to_string();
    assert!(error.contains("Require payment frequency"), "{error}");
}

/// `testExceptionWhenInstrumentTenorShorterThanIndexFrequency`.
#[test]
fn instrument_tenor_shorter_than_index_frequency() {
    let market = Market::new();
    let helper = ConstNotionalCrossCurrencyBasisSwapRateHelper::new(
        quote(10.0e-4),
        market.terms(months(1), market.ibor_legs(), FxLeg::Base, FxLeg::Base),
        false,
        market.today,
    );
    let error = helper.unwrap_err().to_string();
    assert!(error.contains("should not be smaller"), "{error}");
}

/// The terms of a fixed-vs-floating helper.
#[derive(Clone)]
struct FixedVsFloating {
    today: Date,
    common: CrossCurrencyHelperTerms,
    frequency: Frequency,
    day_count: DayCounter,
    floating: CrossCurrencyHelperLeg,
    use_indexed_coupons: Option<bool>,
    collateral_curve: Curve,
    collateral_on_fixed_leg: bool,
}

impl FixedVsFloating {
    fn helper(&self, fixed_rate: Rate) -> Result<Arc<ConstNotionalCrossCurrencySwapRateHelper>> {
        ConstNotionalCrossCurrencySwapRateHelper::new(
            quote(fixed_rate),
            self.common.clone(),
            CrossCurrencyHelperFixedLeg {
                frequency: self.frequency,
                day_count: self.day_count.clone(),
            },
            &self.floating,
            self.use_indexed_coupons,
            Arc::clone(&self.collateral_curve),
            self.collateral_on_fixed_leg,
            self.today,
        )
        .map(Arc::new)
    }
}

/// `testConstNotionalCrossCurrencySwapRateHelperRelinking`: the curves are
/// not relinkable, so the helper is rebuilt on the new one.
#[test]
fn const_notional_cross_currency_swap_rate_helper_depends_on_collateral_curve() {
    let today = date(15, Month::January, 2026);
    let curve = flat_rate(today, 0.02, Actual360::new().into());
    let implied = |collateral_rate| {
        let helper = FixedVsFloating {
            today,
            common: CrossCurrencyHelperTerms::new(years(5), 2, target(), FOLLOWING, true),
            frequency: Frequency::Annual,
            day_count: bond_basis(),
            floating: ibor_leg(&euribor(&flat_rate(today, 0.017, a365()))),
            use_indexed_coupons: None,
            collateral_curve: flat_rate(today, collateral_rate, a365()),
            collateral_on_fixed_leg: true,
        }
        .helper(0.018);
        helper.unwrap().implied_quote(curve.as_ref()).unwrap()
    };
    assert!((implied(0.02) - implied(0.03)).abs() > 1.0e-4);
}

/// A one-year helper with collateral on a floating overnight leg.
fn overnight_helper(
    today: Date,
    calendar: Calendar,
    index_calendar: Calendar,
) -> Arc<ConstNotionalCrossCurrencySwapRateHelper> {
    let collateral_curve = flat_rate(today, 0.04, Actual360::new().into());
    let index = OvernightIndex::with_forwarding(
        "ON",
        2,
        USDCurrency::new(),
        index_calendar,
        Actual360::new().into(),
        Some(Arc::clone(&collateral_curve)),
    );
    // an overnight index always rolls forward
    assert_eq!(index.business_day_convention(), FOLLOWING);
    FixedVsFloating {
        today,
        common: CrossCurrencyHelperTerms::new(years(1), 2, calendar, MODIFIED, false),
        frequency: Frequency::Semiannual,
        day_count: a365(),
        floating: paying(overnight_leg(&Arc::new(index)), Some(Frequency::Semiannual)),
        use_indexed_coupons: None,
        collateral_curve,
        collateral_on_fixed_leg: false,
    }
    .helper(0.0)
    .unwrap()
}

/// `testConstNotionalHelperFloatingLegConvention`.
#[test]
fn const_notional_helper_floating_leg_convention() {
    let weekends: Calendar = WeekendsOnly::new().into();
    let helper = overnight_helper(date(29, Month::July, 2026), weekends.clone(), weekends);
    // 31 July 2027 is a Saturday
    let maturity = date(30, Month::July, 2027);
    let swap = helper.swap();
    assert_eq!(helper.maturity_date(), maturity);
    assert_eq!(swap.fixed().schedule.end_date().unwrap(), maturity);
    assert_eq!(swap.floating().schedule.end_date().unwrap(), maturity);
    assert_eq!(swap.fixed().payment_convention, MODIFIED);
    assert_eq!(swap.floating().payment_convention, MODIFIED);
}

/// `testConstNotionalHelperIgnoresIndexFixingCalendar`.
#[test]
fn const_notional_helper_ignores_index_fixing_calendar() {
    let weekends: Calendar = WeekendsOnly::new().into();
    let us: Calendar = UnitedStates::new(UnitedStatesMarket::GovernmentBond).into();
    // 3 July 2027 is a Saturday, and Independence Day is observed on the 5th
    let maturity = date(5, Month::July, 2027);
    assert!(us.is_holiday(maturity));
    for index_calendar in [weekends.clone(), us] {
        let today = date(1, Month::July, 2026);
        let helper = overnight_helper(today, weekends.clone(), index_calendar);
        let swap = helper.swap();
        assert_eq!(helper.maturity_date(), maturity);
        assert_eq!(swap.fixed().schedule.end_date().unwrap(), maturity);
        assert_eq!(swap.floating().schedule.end_date().unwrap(), maturity);
    }
}

/// `testConstNotionalHelperFloatingPaymentFrequency`.
#[test]
fn const_notional_helper_floating_payment_frequency() {
    let today = date(15, Month::July, 2026);
    let collateral_curve = flat_rate(today, 0.04, Actual360::new().into());
    let overnight = Arc::new(OvernightIndex::with_forwarding(
        "ON",
        0,
        EURCurrency::new(),
        target(),
        Actual360::new().into(),
        Some(Arc::clone(&collateral_curve)),
    ));
    let overnight = overnight_leg(&overnight);
    let ibor = ibor_leg(&euribor(&collateral_curve));
    let schedule_sizes = |leg: &CrossCurrencyHelperLeg, frequency| -> Result<(Size, Size)> {
        let helper = FixedVsFloating {
            today,
            common: CrossCurrencyHelperTerms::new(years(1), 2, target(), FOLLOWING, false),
            frequency: Frequency::Annual,
            day_count: a365(),
            floating: paying(leg.clone(), frequency),
            use_indexed_coupons: None,
            collateral_curve: Arc::clone(&collateral_curve),
            collateral_on_fixed_leg: false,
        }
        .helper(0.01)?;
        let swap = helper.swap();
        Ok((swap.fixed().schedule.len(), swap.floating().schedule.len()))
    };
    // the one-day tenor of an overnight index is not a payment frequency
    assert!(schedule_sizes(&overnight, None).is_err());
    let semiannual = Some(Frequency::Semiannual);
    assert_eq!(schedule_sizes(&overnight, semiannual).unwrap(), (2, 3));
    assert_eq!(schedule_sizes(&ibor, None).unwrap(), (2, 5));
    assert_eq!(schedule_sizes(&ibor, semiannual).unwrap(), (2, 3));
    let no_frequency = Some(Frequency::NoFrequency);
    assert_eq!(schedule_sizes(&ibor, no_frequency).unwrap(), (2, 5));
}

/// `testPaymentLagDoesNotDelayNotionalExchanges`.
#[test]
fn payment_lag_does_not_delay_notional_exchanges() {
    let today = date(15, Month::July, 2026);
    let helper = FixedVsFloating {
        today,
        common: CrossCurrencyHelperTerms {
            payment_lag: 2,
            ..CrossCurrencyHelperTerms::new(months(3), 2, target(), FOLLOWING, false)
        },
        frequency: Frequency::Quarterly,
        day_count: Actual360::new().into(),
        floating: ibor_leg(&euribor(&flat_rate(today, 0.017, a365()))),
        use_indexed_coupons: None,
        collateral_curve: flat_rate(today, 0.02, a365()),
        collateral_on_fixed_leg: false,
    }
    .helper(0.02)
    .unwrap();
    let start = date(17, Month::July, 2026);
    let maturity = date(19, Month::October, 2026);
    let coupon_payment = date(21, Month::October, 2026);
    for leg in helper.swap().cross_currency_swap().swap().legs() {
        let dates: Vec<_> = leg.iter().map(|cf| cf.date()).collect();
        assert_eq!(dates, [start, maturity, coupon_payment]);
    }
    assert_eq!(helper.earliest_date(), start);
    assert_eq!(helper.maturity_date(), maturity);
    assert_eq!(helper.latest_relevant_date(), coupon_payment);
    assert_eq!(helper.pillar_date(), coupon_payment);
}

/// `testBasisHelpersWithPaymentLagMatchUnderlyingSwaps`. The quote-currency
/// basis and the lagged notional exchanges are not in QuantLib's suite.
#[test]
fn basis_helpers_with_payment_lag_match_underlying_swaps() {
    let market = Market::new();
    let today = market.today;
    let (usd, eur): (Currency, Currency) = (USDCurrency::new(), EURCurrency::new());
    let constant_engine = DiscountingConstNotionalCrossCurrencySwapEngine::new(
        usd.clone(),
        Arc::clone(&market.usd_curve),
        eur.clone(),
        Arc::clone(&market.eur_curve),
        quote(1.0),
        today,
    )
    .with_include_settlement_date_flows(true);
    let mtm_engine = DiscountingMtmCrossCurrencyBasisSwapEngine::new(
        usd,
        Arc::clone(&market.usd_curve),
        eur,
        Arc::clone(&market.eur_curve),
        quote(1.0),
        today,
    )
    .with_include_settlement_date_flows(true);
    for basis_leg in [FxLeg::Base, FxLeg::Quote] {
        let mut terms = market.terms(years(5), market.ibor_legs(), FxLeg::Quote, basis_leg);
        terms.common.payment_lag = 2;
        for lagged_exchanges in [false, true] {
            let helper = ConstNotionalCrossCurrencyBasisSwapRateHelper::new(
                quote(-20.0e-4),
                terms.clone(),
                lagged_exchanges,
                today,
            )
            .unwrap();
            let swap = helper.swap();
            let results = constant_engine.calculate(swap).unwrap();
            let fair = match basis_leg {
                FxLeg::Base => swap.fair_pay_spread(&results),
                FxLeg::Quote => swap.fair_rec_spread(&results),
            };
            let implied = helper.implied_quote(market.eur_curve.as_ref()).unwrap();
            assert_small(implied - fair.unwrap(), 1.0e-12);
            for leg in swap.cross_currency_swap().swap().legs() {
                let exchanges: Vec<_> = leg
                    .iter()
                    .filter(|cf| cf.as_coupon().is_none())
                    .map(|cf| cf.date())
                    .collect();
                let lag = if lagged_exchanges { 2 } else { 0 };
                let expected = [helper.earliest_date(), helper.maturity_date()]
                    .map(|d| advance(&target(), d, lag));
                assert_eq!(exchanges, expected);
            }
        }
        let helper = mtm(-20.0e-4, terms, FxLeg::Quote, today);
        let results = mtm_engine.calculate(helper.swap()).unwrap();
        let fair = helper.swap().fair_spread(basis_leg, &results).unwrap();
        let implied = helper.implied_quote(market.eur_curve.as_ref()).unwrap();
        assert_small(implied - fair, 1.0e-12);
    }
}

fn check_fixed_vs_floating_bootstrap(collateral_on_fixed_leg: bool, payment_lag: Natural) {
    let today = date(20, Month::March, 2030);
    let usd_collateral = flat_rate(today, 0.02, a365());
    let index = euribor(&flat_rate(today, 0.017, a365()));
    let calendar = target();
    let quotes = [
        (5, 0.018),
        (7, 0.019),
        (10, 0.022),
        (15, 0.024),
        (20, 0.028),
    ];
    let helpers = quotes
        .iter()
        .map(|&(n, rate)| {
            let helper = FixedVsFloating {
                today,
                common: CrossCurrencyHelperTerms {
                    payment_lag,
                    ..CrossCurrencyHelperTerms::new(years(n), 5, target(), FOLLOWING, true)
                },
                frequency: Frequency::Annual,
                day_count: bond_basis(),
                floating: ibor_leg(&index),
                use_indexed_coupons: None,
                collateral_curve: Arc::clone(&usd_collateral),
                collateral_on_fixed_leg,
            }
            .helper(rate);
            helper.unwrap() as Helper
        })
        .collect();
    let curve = bootstrap(today, helpers);
    let (fixed_curve, floating_curve) = if collateral_on_fixed_leg {
        (&usd_collateral, &curve)
    } else {
        (&curve, &usd_collateral)
    };
    let lag = Integer::try_from(payment_lag).unwrap();
    let settlement = advance(&calendar, today, 5);
    for (n, rate) in quotes {
        let maturity = calendar
            .advance(settlement, n, TimeUnit::Years, FOLLOWING, true)
            .unwrap();
        let schedule = |tenor, end_of_month| {
            Schedule::new(
                settlement,
                maturity,
                tenor,
                target(),
                FOLLOWING,
                FOLLOWING,
                DateGenerationRule::Forward,
                end_of_month,
                None,
                None,
            )
            .unwrap()
        };
        let fixed = FixedRateLeg::new(schedule(years(1), true))
            .with_notional(1.0)
            .with_coupon_rate(rate, bond_basis(), Compounding::Simple, Frequency::Annual)
            .unwrap()
            .with_payment_lag(lag)
            .build()
            .unwrap();
        let floating = IborLeg::new(schedule(months(3), false), Arc::clone(&index))
            .with_notional(1.0)
            .with_payment_lag(lag)
            .build()
            .unwrap();
        let npv = leg_npv(with_exchanges(floating, 1.0), floating_curve, today)
            - leg_npv(with_exchanges(fixed, 1.0), fixed_curve, today);
        assert_small(npv, 1.0e-10);
    }
}

/// `testConstNotionalHelperCollateralOnFixedLeg`.
#[test]
fn const_notional_helper_collateral_on_fixed_leg() {
    check_fixed_vs_floating_bootstrap(true, 0);
}

/// `testConstNotionalHelperCollateralOnFloatingLeg`.
#[test]
fn const_notional_helper_collateral_on_floating_leg() {
    check_fixed_vs_floating_bootstrap(false, 5);
}

/// The market of the stub-index tests. The spot start of the nine-month
/// swap, 29 May 2026, plus its tenor is 28 February 2027, so that its
/// backward quarterly schedule has a broken first period.
struct StubMarket {
    today: Date,
    bkbm2m: Arc<IborIndex>,
    bkbm3m: Arc<IborIndex>,
    sofr: Arc<OvernightIndex>,
    collateral_curve: Curve,
}

impl StubMarket {
    fn new() -> Self {
        let today = date(27, Month::May, 2026);
        let collateral_curve = flat_rate(today, 0.015, Actual360::new().into());
        Self {
            today,
            bkbm2m: Arc::new(
                Bkbm2M::with_forwarding(Some(flat_rate(today, 0.02, a365()))).into_ibor(),
            ),
            bkbm3m: Arc::new(
                Bkbm3M::with_forwarding(Some(flat_rate(today, 0.04, a365()))).into_ibor(),
            ),
            sofr: Arc::new(
                Sofr::with_forwarding(Some(Arc::clone(&collateral_curve))).into_overnight(),
            ),
            collateral_curve,
        }
    }

    fn common(tenor: Integer) -> CrossCurrencyHelperTerms {
        CrossCurrencyHelperTerms::new(
            months(tenor),
            2,
            NewZealand::default().into(),
            MODIFIED,
            false,
        )
    }

    /// The BKBM leg, with or without interpolated stubs.
    fn bkbm_leg(&self, interpolated: bool) -> CrossCurrencyHelperLeg {
        let indices = vec![Arc::clone(&self.bkbm2m), Arc::clone(&self.bkbm3m)];
        CrossCurrencyHelperLeg {
            stub_index_selection: interpolated.then(|| {
                StubIndexSelection::new(StubIndexConvention::Interpolated, indices).unwrap()
            }),
            ..ibor_leg(&self.bkbm3m)
        }
    }

    /// Terms with the collateral on the SOFR leg and the basis on the
    /// base-currency one.
    fn basis_terms(
        &self,
        tenor: Integer,
        bkbm: FxLeg,
        interpolated: bool,
    ) -> CrossCurrencyBasisSwapHelperTerms {
        let quarterly = Some(Frequency::Quarterly);
        let bkbm_leg = paying(self.bkbm_leg(interpolated), quarterly);
        let sofr_leg = paying(overnight_leg(&self.sofr), quarterly);
        let (fx_base, fx_quote) = match bkbm {
            FxLeg::Base => (bkbm_leg, sofr_leg),
            FxLeg::Quote => (sofr_leg, bkbm_leg),
        };
        CrossCurrencyBasisSwapHelperTerms {
            common: Self::common(tenor),
            fx_base,
            fx_quote,
            collateral_curve: Arc::clone(&self.collateral_curve),
            collateral_leg: bkbm.other(),
            basis_leg: FxLeg::Base,
            use_indexed_coupons: Some(true),
        }
    }

    /// Checks the interpolated rate of the broken first period.
    fn check_stub_coupon(&self, cash_flow: &dyn CashFlow) {
        let coupon: &StubIborCoupon = downcast_cashflow(cash_flow).expect("stub coupon");
        let start = coupon.accrual_start_date();
        let end = coupon.accrual_end_date();
        let short_maturity = self.bkbm2m.maturity_date(start).unwrap();
        let long_maturity = self.bkbm3m.maturity_date(start).unwrap();
        assert!(short_maturity < end && end < long_maturity);
        let weight = Real::from(end - short_maturity) / Real::from(long_maturity - short_maturity);
        let fixing = |index: &IborIndex| {
            index
                .fixing(coupon.fixing_date().unwrap(), self.today, false)
                .unwrap()
        };
        let (short, long) = (fixing(&self.bkbm2m), fixing(&self.bkbm3m));
        let calculated = coupon.index_fixing(self.today).unwrap();
        assert_small(calculated - (short + (long - short) * weight), 1.0e-14);
        assert!((calculated - long).abs() > 1.0e-4);
    }

    /// Bootstraps over six, nine and twelve months; the interpolated stubs
    /// change the nine-month pillar.
    fn check_bootstrap(&self, quotes: [Real; 3], helper: impl Fn(Real, Integer, bool) -> Helper) {
        let helpers = |interpolated| -> Vec<Helper> {
            quotes
                .into_iter()
                .zip([6, 9, 12])
                .map(|(quote, tenor)| helper(quote, tenor, interpolated))
                .collect()
        };
        let stub_helpers = helpers(true);
        let stub_curve = bootstrap(self.today, stub_helpers.clone());
        assert_quotes_reproduced(&stub_helpers, &stub_curve);
        let plain_curve = bootstrap(self.today, helpers(false));
        let discount = |curve: &Curve| {
            curve
                .discount(stub_helpers[1].maturity_date(), false)
                .unwrap()
        };
        assert!((discount(&stub_curve) - discount(&plain_curve)).abs() > 1.0e-6);
    }
}

const STUB_BASES: [Spread; 3] = [-5.0e-4, -7.0e-4, -9.0e-4];

fn check_resetting_stubs(bkbm: FxLeg) {
    let market = StubMarket::new();
    for resettable_leg in [FxLeg::Quote, FxLeg::Base] {
        let helper = |basis, tenor, interpolated| {
            let terms = market.basis_terms(tenor, bkbm, interpolated);
            mtm(basis, terms, resettable_leg, market.today)
        };
        let stub_helper = helper(STUB_BASES[1], 9, true);
        market.check_stub_coupon(first_mtm_coupon(stub_helper.swap(), bkbm));
        market.check_bootstrap(STUB_BASES, |q, tenor, interpolated| {
            helper(q, tenor, interpolated)
        });
    }
}

fn check_const_notional_stubs(bkbm: FxLeg) {
    let market = StubMarket::new();
    let helper = |basis, tenor, interpolated| {
        let terms = market.basis_terms(tenor, bkbm, interpolated);
        const_notional(basis, terms, market.today)
    };
    let stub_helper = helper(STUB_BASES[1], 9, true);
    let swap = stub_helper.swap().cross_currency_swap().swap();
    market.check_stub_coupon(first_coupon(swap.leg(bkbm.index()).unwrap()));
    market.check_bootstrap(STUB_BASES, |q, tenor, interpolated| {
        helper(q, tenor, interpolated)
    });
}

/// `testResettingBasisSwapsWithInterpolatedStubIndex`.
#[test]
fn resetting_basis_swaps_with_interpolated_stub_index() {
    check_resetting_stubs(FxLeg::Base);
}

/// `testConstNotionalBasisSwapsWithInterpolatedStubIndex`.
#[test]
fn const_notional_basis_swaps_with_interpolated_stub_index() {
    check_const_notional_stubs(FxLeg::Base);
}

/// `testBasisSwapsWithQuoteLegStubIndex`.
#[test]
fn basis_swaps_with_quote_leg_stub_index() {
    check_resetting_stubs(FxLeg::Quote);
    check_const_notional_stubs(FxLeg::Quote);
}

/// `testFixedVsFloatingSwapsWithFloatLegStubIndex`.
#[test]
fn fixed_vs_floating_swaps_with_float_leg_stub_index() {
    let market = StubMarket::new();
    let helper = |rate, tenor, interpolated| {
        FixedVsFloating {
            today: market.today,
            common: StubMarket::common(tenor),
            frequency: Frequency::Quarterly,
            day_count: a365(),
            floating: market.bkbm_leg(interpolated),
            use_indexed_coupons: Some(true),
            collateral_curve: Arc::clone(&market.collateral_curve),
            collateral_on_fixed_leg: true,
        }
        .helper(rate)
        .unwrap()
    };
    let stub_helper = helper(0.032, 9, true);
    let swap = stub_helper.swap().cross_currency_swap().swap();
    market.check_stub_coupon(first_coupon(swap.leg(1).unwrap()));
    market.check_bootstrap([0.030, 0.032, 0.034], |q, tenor, interpolated| {
        helper(q, tenor, interpolated)
    });
}

/// Not in QuantLib's suite: discount factors at the pillars from the C++
/// library, for all the helpers with lagged payments, each leg's own
/// frequency and a collateral curve other than the forecast curves.
#[test]
fn bootstrapped_discounts_match_cpp() {
    let market = Market::new();
    let today = market.today;
    let collateral_curve = flat_rate(today, 0.012, a365());
    let quotes = [(1, -14.5), (2, -20.5), (5, -26.5), (10, -26.25)];
    let terms = |tenor, basis_leg| {
        let legs = ibor_legs_paying(
            &market,
            Some(Frequency::Semiannual),
            Some(Frequency::Quarterly),
        );
        let mut terms = market.terms(years(tenor), legs, FxLeg::Quote, basis_leg);
        terms.common.payment_lag = 2;
        terms.collateral_curve = Arc::clone(&collateral_curve);
        terms
    };
    let check = |helper: &dyn Fn(Integer, Real) -> Helper, expected: [Real; 4]| {
        let helpers: Vec<_> = quotes
            .iter()
            .map(|&(tenor, bp)| helper(tenor, bp * 1.0e-4))
            .collect();
        let curve = bootstrap(today, helpers.clone());
        for (helper, expected) in helpers.iter().zip(expected) {
            let discount = curve.discount(helper.pillar_date(), false).unwrap();
            assert_small(discount - expected, 1.0e-11);
        }
    };
    check(
        &|tenor, basis| const_notional(basis, terms(tenor, FxLeg::Base), today),
        [
            0.997_413_127_120_61,
            0.996_053_817_190_158_4,
            0.993_011_732_475_064_8,
            0.985_094_520_407_279_2,
        ],
    );
    check(
        &|tenor, basis| {
            let resets = FxResetTerms {
                fixing_days: 2,
                fixing_calendar: Some(target()),
                ..FxResetTerms::new(FxLeg::Quote)
            };
            let helper = MtmCrossCurrencyBasisSwapRateHelper::new(
                quote(basis),
                terms(tenor, FxLeg::Base),
                resets,
                today,
            );
            Arc::new(helper.unwrap())
        },
        [
            0.997_424_169_759_696_7,
            0.996_105_327_718_138_8,
            0.993_372_416_416_299_5,
            0.986_559_001_742_795_5,
        ],
    );
    check(
        &|tenor, basis| mtm(basis, terms(tenor, FxLeg::Quote), FxLeg::Base, today),
        [
            0.994_457_355_786_907_5,
            0.987_787_633_807_492_5,
            0.967_000_859_402_123_4,
            0.935_453_277_785_642,
        ],
    );
    check(
        &|tenor, basis| {
            let helper = FixedVsFloating {
                today,
                common: terms(tenor, FxLeg::Base).common,
                frequency: Frequency::Annual,
                day_count: bond_basis(),
                floating: ibor_leg(&market.usd_index),
                use_indexed_coupons: None,
                collateral_curve: Arc::clone(&collateral_curve),
                collateral_on_fixed_leg: false,
            };
            helper.helper(0.02 + basis).unwrap()
        },
        [
            0.984_472_561_243_453_2,
            0.970_524_861_106_810_8,
            0.931_279_474_886_982_4,
            0.867_325_611_435_591_2,
        ],
    );
}
