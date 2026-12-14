//! Port of QuantLib `test-suite/basisswapratehelpers.cpp`.
//!
//! The C++ cases that do not set an evaluation date run on the day of the
//! build; here they run on 15 October 2025. The coupons' indexed/par choice
//! is a global setting in C++ and an argument here.

use std::sync::Arc;

use rustingale_cashflows::{
    CashFlow, Coupon, FloatingRateCoupon, IborCoupon, IborLeg, Leg, OvernightIndexedCoupon,
    OvernightLeg, StubIborCoupon, StubIndexConvention, StubIndexSelection, downcast_cashflow,
};
use rustingale_core::{Integer, Quote, Rate, Real, Result, SimpleQuote, Size, Spread};
use rustingale_currencies::NZDCurrency;
use rustingale_engines::DiscountingSwapEngine;
use rustingale_experimental::{
    BasisSwapRateHelper, BasisSwapTerms, IborBasisLeg, OvernightBasisLeg,
};
use rustingale_indexes::ibor::{Bkbm1M, Bkbm3M, Bkbm6M, FedFunds, Sofr, USDLibor};
use rustingale_indexes::{IborIndex, Index, InterestRateIndex, OvernightIndex, RateAveragingType};
use rustingale_instruments::{PricingEngine, Swap};
use rustingale_math::interpolations::{Linear, LogLinear};
use rustingale_termstructures::YieldTermStructure;
use rustingale_termstructures::bootstrap::BootstrapHelper;
use rustingale_termstructures::yields::{FlatForward, PiecewiseYieldCurve, YieldBootstrapTrait};
use rustingale_time::calendars::{NewZealand, UnitedStates, UnitedStatesMarket};
use rustingale_time::daycounters::Actual365Fixed;
use rustingale_time::{
    BusinessDayConvention, Calendar, Date, DateGenerationRule, Frequency, MakeSchedule, Month,
    Period, Schedule, TimeUnit,
};

const FOLLOWING: BusinessDayConvention = BusinessDayConvention::Following;

type Curve = Arc<dyn YieldTermStructure>;
type Helpers = Vec<Arc<BasisSwapRateHelper>>;

fn today() -> Date {
    Date::new(15, Month::October, 2025).unwrap()
}

/// Spot from this date is the last UK business day of the month, so that the
/// end-of-month rule of the Libor index shows.
fn january_2010() -> Date {
    Date::new(27, Month::January, 2010).unwrap()
}

fn months(n: Integer) -> Period {
    Period::new(n, TimeUnit::Months)
}

fn years(n: Integer) -> Period {
    Period::new(n, TimeUnit::Years)
}

fn us_calendar() -> Calendar {
    UnitedStates::new(UnitedStatesMarket::GovernmentBond).into()
}

fn flat_rate(reference: Date, rate: Rate) -> Curve {
    Arc::new(FlatForward::continuous(reference, rate, Actual365Fixed::new().into()).unwrap())
}

fn quote(value: Real) -> Arc<dyn Quote> {
    Arc::new(SimpleQuote::new(value))
}

fn usd_libor(tenor: Period, curve: Option<&Curve>) -> Arc<IborIndex> {
    Arc::new(
        USDLibor::with_forwarding(tenor, curve.cloned())
            .unwrap()
            .into_ibor(),
    )
}

fn sofr(curve: Option<&Curve>) -> Arc<OvernightIndex> {
    Arc::new(Sofr::with_forwarding(curve.cloned()).into_overnight())
}

fn fed_funds(curve: Option<&Curve>) -> Arc<OvernightIndex> {
    Arc::new(FedFunds::with_forwarding(curve.cloned()).into_overnight())
}

fn terms(tenor: Period) -> BasisSwapTerms {
    BasisSwapTerms::new(tenor, 2, us_calendar(), FOLLOWING, false)
}

fn bootstrap(reference: Date, helpers: &Helpers) -> Curve {
    let helpers = helpers
        .iter()
        .map(|h| Arc::clone(h) as Arc<dyn BootstrapHelper<dyn YieldTermStructure>>)
        .collect();
    Arc::new(
        PiecewiseYieldCurve::new(
            reference,
            helpers,
            Actual365Fixed::new().into(),
            Linear,
            YieldBootstrapTrait::ZeroYield,
        )
        .unwrap(),
    )
}

fn spot(calendar: &Calendar, evaluation_date: Date) -> Date {
    calendar
        .advance(evaluation_date, 2, TimeUnit::Days, FOLLOWING, false)
        .unwrap()
}

/// The schedule of the check swaps.
fn schedule(tenor: Period, frequency: Period, rule: DateGenerationRule) -> Schedule {
    let start = spot(&us_calendar(), today());
    MakeSchedule::new()
        .from(start)
        .to(start + tenor)
        .with_tenor(frequency)
        .with_calendar(us_calendar())
        .with_convention(FOLLOWING)
        .with_rule(rule)
        .build()
        .unwrap()
}

fn ibor_leg(tenor: Period, index: &Arc<IborIndex>, spread: Spread, payment_lag: Integer) -> Leg {
    let schedule = schedule(tenor, index.tenor(), DateGenerationRule::Backward);
    IborLeg::new(schedule, Arc::clone(index))
        .with_notional(100.0)
        .with_spread(spread)
        .with_payment_lag(payment_lag)
        .build()
        .unwrap()
}

fn swap_npv(first: Leg, second: Leg, discount: &Curve) -> Real {
    DiscountingSwapEngine::new(Arc::clone(discount), today())
        .calculate(&Swap::new(first, second))
        .unwrap()
        .value
}

fn assert_fair(npv: Real, what: &str) {
    assert!(npv.abs() < 1.0e-8, "failed to price fair {what}: {npv}");
}

const QUOTES: [(Integer, Spread); 8] = [
    (1, 0.0010),
    (2, 0.0012),
    (3, 0.0015),
    (5, 0.0015),
    (8, 0.0018),
    (10, 0.0020),
    (15, 0.0021),
    (20, 0.0021),
];

fn check_ibor_ibor_bootstrap(bootstrap_base_curve: bool, payment_lag: Integer) {
    let known = flat_rate(today(), 0.01);
    let discount = flat_rate(today(), 0.005);
    // the curve being bootstrapped is missing from its index
    let base_curve = (!bootstrap_base_curve).then_some(&known);
    let other_curve = bootstrap_base_curve.then_some(&known);
    let helpers: Helpers = QUOTES
        .iter()
        .map(|&(n, basis)| {
            let terms = BasisSwapTerms {
                payment_lag,
                discount_curve: Some(Arc::clone(&discount)),
                bootstrap_base_curve,
                ..terms(years(n))
            };
            Arc::new(
                BasisSwapRateHelper::ibor_ibor(
                    quote(basis),
                    terms,
                    IborBasisLeg::new(usd_libor(months(3), base_curve)),
                    IborBasisLeg::new(usd_libor(months(6), other_curve)),
                    today(),
                )
                .unwrap(),
            )
        })
        .collect();
    let curve = bootstrap(today(), &helpers);
    let base = usd_libor(months(3), Some(base_curve.unwrap_or(&curve)));
    let other = usd_libor(months(6), Some(other_curve.unwrap_or(&curve)));
    for (n, basis) in QUOTES {
        let npv = swap_npv(
            ibor_leg(years(n), &base, basis, payment_lag),
            ibor_leg(years(n), &other, 0.0, payment_lag),
            &discount,
        );
        assert_fair(npv, &format!("{n}-year Ibor-Ibor swap"));
    }
}

#[derive(Clone, Copy)]
struct OvernightIborCase {
    external_discount_curve: bool,
    bootstrap_base_curve: bool,
    payment_lag: Integer,
    averaging_method: RateAveragingType,
    telescopic_value_dates: bool,
}

impl OvernightIborCase {
    const fn new(external_discount_curve: bool, bootstrap_base_curve: bool) -> Self {
        Self {
            external_discount_curve,
            bootstrap_base_curve,
            payment_lag: 0,
            averaging_method: RateAveragingType::Compound,
            telescopic_value_dates: false,
        }
    }

    fn helpers(self, known: &Curve, discount: Option<&Curve>) -> Helpers {
        QUOTES
            .iter()
            .map(|&(n, basis)| {
                let terms = BasisSwapTerms {
                    payment_lag: self.payment_lag,
                    discount_curve: discount.cloned(),
                    bootstrap_base_curve: self.bootstrap_base_curve,
                    ..terms(years(n))
                };
                let base_curve = (!self.bootstrap_base_curve).then_some(known);
                let other_curve = self.bootstrap_base_curve.then_some(known);
                let helper = BasisSwapRateHelper::overnight_ibor(
                    quote(basis),
                    terms,
                    OvernightBasisLeg {
                        averaging_method: self.averaging_method,
                        telescopic_value_dates: self.telescopic_value_dates,
                        ..OvernightBasisLeg::new(sofr(base_curve))
                    },
                    IborBasisLeg::new(usd_libor(months(6), other_curve)),
                    false,
                    today(),
                );
                Arc::new(helper.unwrap())
            })
            .collect()
    }

    fn check(self) {
        let known = flat_rate(today(), 0.01);
        let external = self
            .external_discount_curve
            .then(|| flat_rate(today(), 0.005));
        let curve = bootstrap(today(), &self.helpers(&known, external.as_ref()));
        let (base_curve, other_curve) = if self.bootstrap_base_curve {
            (&curve, &known)
        } else {
            (&known, &curve)
        };
        let other = usd_libor(months(6), Some(other_curve));
        for (n, basis) in QUOTES {
            let schedule = schedule(years(n), other.tenor(), DateGenerationRule::Backward);
            let overnight = OvernightLeg::new(schedule, sofr(Some(base_curve)))
                .with_notional(100.0)
                .with_spread(basis)
                .with_payment_lag(self.payment_lag)
                .with_telescopic_value_dates(
                    self.telescopic_value_dates
                        && self.averaging_method == RateAveragingType::Compound,
                )
                .with_averaging_method(self.averaging_method)
                .build(Some(today()))
                .unwrap();
            let npv = swap_npv(
                overnight,
                ibor_leg(years(n), &other, 0.0, self.payment_lag),
                external.as_ref().unwrap_or(&curve),
            );
            assert_fair(npv, &format!("{n}-year overnight-Ibor swap"));
        }
    }
}

fn check_overnight_overnight_bootstrap(external_discount_curve: bool, bootstrap_base_curve: bool) {
    let quotes = [
        (1, 0.0008),
        (2, 0.0010),
        (3, 0.0011),
        (5, 0.0013),
        (10, 0.0015),
    ];
    let payment_lag = 2;
    let averaging = [RateAveragingType::Simple, RateAveragingType::Compound];
    let known = flat_rate(today(), 0.01);
    let external = external_discount_curve.then(|| flat_rate(today(), 0.005));
    let base_curve = (!bootstrap_base_curve).then_some(&known);
    let other_curve = bootstrap_base_curve.then_some(&known);
    let leg = |index, averaging_method| OvernightBasisLeg {
        averaging_method,
        payment_frequency: Some(Frequency::Quarterly),
        ..OvernightBasisLeg::new(index)
    };
    let helpers: Helpers = quotes
        .iter()
        .map(|&(n, basis)| {
            let terms = BasisSwapTerms {
                payment_lag,
                discount_curve: external.clone(),
                bootstrap_base_curve,
                ..terms(years(n))
            };
            Arc::new(
                BasisSwapRateHelper::overnight_overnight(
                    quote(basis),
                    terms,
                    leg(fed_funds(base_curve), averaging[0]),
                    leg(sofr(other_curve), averaging[1]),
                    today(),
                )
                .unwrap(),
            )
        })
        .collect();
    for (i, method) in averaging.into_iter().enumerate() {
        assert_eq!(overnight_coupon(&helpers[0], i).averaging_method(), method);
        assert_eq!(helpers[0].swap().leg(i).unwrap().len(), 4);
    }
    let curve = bootstrap(today(), &helpers);
    let indices = [
        fed_funds(Some(base_curve.unwrap_or(&curve))),
        sofr(Some(other_curve.unwrap_or(&curve))),
    ];
    for ((n, basis), helper) in quotes.into_iter().zip(&helpers) {
        // C++ also generates these schedules forwards, unlike the helper's
        let leg = |i: Size, spread| {
            let schedule = schedule(years(n), months(3), DateGenerationRule::Forward);
            OvernightLeg::new(schedule, Arc::clone(&indices[i]))
                .with_notional(100.0)
                .with_spread(spread)
                .with_payment_lag(payment_lag)
                .with_averaging_method(averaging[i])
                .build(Some(today()))
                .unwrap()
        };
        let npv = swap_npv(
            leg(0, basis),
            leg(1, 0.0),
            external.as_ref().unwrap_or(&curve),
        );
        assert_fair(npv, &format!("{n}-year overnight-overnight swap"));
        let implied = helper.implied_quote(curve.as_ref()).unwrap();
        assert!((implied - basis).abs() < 1.0e-8, "{implied} != {basis}");
    }
}

fn first_flow(helper: &BasisSwapRateHelper, leg: Size) -> &dyn CashFlow {
    helper.swap().leg(leg).unwrap().first().unwrap().as_ref()
}

fn overnight_coupon(helper: &BasisSwapRateHelper, leg: Size) -> &OvernightIndexedCoupon {
    downcast_cashflow(first_flow(helper, leg)).expect("overnight coupon")
}

fn ibor_coupon(helper: &BasisSwapRateHelper, leg: Size) -> &IborCoupon {
    downcast_cashflow(first_flow(helper, leg)).expect("Ibor coupon")
}

fn check_indexed_coupon_override(helper: impl Fn(bool) -> BasisSwapRateHelper, ibor_legs: &[Size]) {
    let indexed = helper(true);
    let at_par = helper(false);
    for &leg in ibor_legs {
        let coupon = ibor_coupon(&indexed, leg);
        assert_eq!(
            coupon.fixing_end_date().unwrap(),
            coupon.fixing_maturity_date().unwrap()
        );
        let coupon = ibor_coupon(&at_par, leg);
        assert_ne!(
            coupon.fixing_end_date().unwrap(),
            coupon.fixing_maturity_date().unwrap()
        );
    }
}

/// Checks the rate of the interpolated stub opening `leg` between `short`
/// and `long`.
fn check_stub_coupon(helper: &BasisSwapRateHelper, leg: Size, short: &IborIndex, long: &IborIndex) {
    let coupon: &StubIborCoupon = downcast_cashflow(first_flow(helper, leg)).expect("stub coupon");
    let fixing_date = coupon.fixing_date().unwrap();
    let start = coupon.accrual_start_date();
    let end = coupon.accrual_end_date();
    let short_maturity = short.maturity_date(start).unwrap();
    let long_maturity = long.maturity_date(start).unwrap();
    assert!(short_maturity < end && end < long_maturity);
    let weight = Real::from(end - short_maturity) / Real::from(long_maturity - short_maturity);
    let fixing = |index: &IborIndex| index.fixing(fixing_date, today(), false).unwrap();
    let expected = fixing(short) + (fixing(long) - fixing(short)) * weight;
    let calculated = coupon.index_fixing(today()).unwrap();
    assert!((calculated - expected).abs() < 1.0e-14);
}

fn assert_quotes_reproduced(helpers: &Helpers, curve: &Curve) {
    for helper in helpers {
        let implied = helper.implied_quote(curve.as_ref()).unwrap();
        let quoted = helper.quote().unwrap();
        assert!((implied - quoted).abs() < 1.0e-10, "{implied} != {quoted}");
    }
}

/// `testIborIborBaseCurveBootstrap`.
#[test]
fn ibor_ibor_base_curve_bootstrap() {
    check_ibor_ibor_bootstrap(true, 0);
}

/// `testIborIborOtherCurveBootstrap`.
#[test]
fn ibor_ibor_other_curve_bootstrap() {
    check_ibor_ibor_bootstrap(false, 0);
}

/// `testIborIborBootstrapWithPaymentLag`.
#[test]
fn ibor_ibor_bootstrap_with_payment_lag() {
    check_ibor_ibor_bootstrap(true, 2);
    check_ibor_ibor_bootstrap(false, 2);
}

/// `testIborIborIndexedCouponOverride`.
#[test]
fn ibor_ibor_indexed_coupon_override() {
    let curve = flat_rate(january_2010(), 0.01);
    let leg = |tenor, indexed| IborBasisLeg {
        use_indexed_coupons: Some(indexed),
        ..IborBasisLeg::new(usd_libor(tenor, Some(&curve)))
    };
    let helper = |indexed| {
        let terms = BasisSwapTerms {
            discount_curve: Some(Arc::clone(&curve)),
            ..terms(years(2))
        };
        BasisSwapRateHelper::ibor_ibor(
            quote(0.0010),
            terms,
            leg(months(3), indexed),
            leg(months(6), indexed),
            january_2010(),
        )
        .unwrap()
    };
    check_indexed_coupon_override(helper, &[0, 1]);
}

/// An overnight-Ibor helper traded on 27 January 2010, with every index on a
/// flat curve.
fn january_overnight_ibor(
    tenor: Period,
    ibor_tenor: Period,
    frequency: Frequency,
    rule: DateGenerationRule,
    use_indexed_coupons: Option<bool>,
) -> BasisSwapRateHelper {
    let curve = flat_rate(january_2010(), 0.01);
    BasisSwapRateHelper::overnight_ibor(
        quote(0.0010),
        BasisSwapTerms {
            discount_curve: Some(Arc::clone(&curve)),
            rule,
            ..terms(tenor)
        },
        OvernightBasisLeg {
            payment_frequency: Some(frequency),
            ..OvernightBasisLeg::new(sofr(Some(&curve)))
        },
        IborBasisLeg {
            use_indexed_coupons,
            ..IborBasisLeg::new(usd_libor(ibor_tenor, Some(&curve)))
        },
        false,
        january_2010(),
    )
    .unwrap()
}

/// `testOvernightIborDifferentPaymentFrequencies`.
#[test]
fn overnight_ibor_different_payment_frequencies() {
    for (frequency, overnight_coupons) in [(Frequency::Annual, 2), (Frequency::NoFrequency, 1)] {
        let helper = january_overnight_ibor(
            years(2),
            months(3),
            frequency,
            DateGenerationRule::Backward,
            None,
        );
        assert_eq!(helper.swap().leg(0).unwrap().len(), overnight_coupons);
        assert_eq!(helper.swap().leg(1).unwrap().len(), 8);
    }
}

/// `testOvernightIborIndexedCouponOverride`.
#[test]
fn overnight_ibor_indexed_coupon_override() {
    let helper = |indexed| {
        january_overnight_ibor(
            years(2),
            months(3),
            Frequency::Annual,
            DateGenerationRule::Backward,
            Some(indexed),
        )
    };
    check_indexed_coupon_override(helper, &[1]);
}

/// Checks the 18-month swap of `helper`, with annual payments, against the
/// place of its six-month stub.
fn check_stub_position(helper: &BasisSwapRateHelper, rule: DateGenerationRule) {
    let calendar = us_calendar();
    let start = spot(&calendar, january_2010());
    let first_period = match rule {
        DateGenerationRule::Backward => months(6),
        _ => years(1),
    };
    for i in 0..2 {
        assert_eq!(helper.swap().leg(i).unwrap().len(), 2);
        assert_eq!(
            first_flow(helper, i)
                .as_coupon()
                .unwrap()
                .accrual_end_date(),
            calendar.adjust(start + first_period, FOLLOWING)
        );
    }
    assert_eq!(
        helper.maturity_date(),
        calendar.adjust(start + months(18), FOLLOWING)
    );
}

/// `testOvernightIborDateGenerationRule`.
#[test]
fn overnight_ibor_date_generation_rule() {
    for rule in [DateGenerationRule::Backward, DateGenerationRule::Forward] {
        // an annual index, so that both legs have the same stub
        let helper = january_overnight_ibor(months(18), years(1), Frequency::Annual, rule, None);
        check_stub_position(&helper, rule);
    }
}

/// `testOvernightIborBootstrapWithoutDiscountCurve`.
#[test]
fn overnight_ibor_bootstrap_without_discount_curve() {
    OvernightIborCase::new(false, false).check();
}

/// `testOvernightIborBootstrapWithDiscountCurve`.
#[test]
fn overnight_ibor_bootstrap_with_discount_curve() {
    OvernightIborCase::new(true, false).check();
}

/// `testOvernightIborBaseCurveBootstrapWithoutDiscountCurve`.
#[test]
fn overnight_ibor_base_curve_bootstrap_without_discount_curve() {
    OvernightIborCase::new(false, true).check();
}

/// `testOvernightIborBaseCurveBootstrapWithDiscountCurve`.
#[test]
fn overnight_ibor_base_curve_bootstrap_with_discount_curve() {
    OvernightIborCase::new(true, true).check();
}

/// `testOvernightIborBootstrapWithPaymentLag`.
#[test]
fn overnight_ibor_bootstrap_with_payment_lag() {
    for external in [false, true] {
        for base in [false, true] {
            OvernightIborCase {
                payment_lag: 2,
                ..OvernightIborCase::new(external, base)
            }
            .check();
        }
    }
}

fn nz_terms(tenor: Period) -> BasisSwapTerms {
    BasisSwapTerms::new(
        tenor,
        0,
        NewZealand::default().into(),
        BusinessDayConvention::ModifiedFollowing,
        false,
    )
}

fn interpolated(indices: [&Arc<IborIndex>; 2]) -> StubIndexSelection {
    StubIndexSelection::new(
        StubIndexConvention::Interpolated,
        indices.into_iter().cloned().collect(),
    )
    .unwrap()
}

fn indexed_leg(index: &Arc<IborIndex>, selection: Option<&StubIndexSelection>) -> IborBasisLeg {
    IborBasisLeg {
        use_indexed_coupons: Some(true),
        stub_index_selection: selection.cloned(),
        ..IborBasisLeg::new(Arc::clone(index))
    }
}

const STUB_QUOTES: [(Integer, Spread); 3] = [(6, 10.0e-4), (8, 12.0e-4), (12, 15.0e-4)];

/// `testOvernightIborStubIndexBootstrap`.
#[test]
fn overnight_ibor_stub_index_bootstrap() {
    let short = flat_rate(today(), 0.02);
    let ibor = flat_rate(today(), 0.04);
    let overnight = |curve| {
        Arc::new(OvernightIndex::with_forwarding(
            "Nzionia",
            0,
            NZDCurrency::new(),
            NewZealand::default().into(),
            Actual365Fixed::new().into(),
            curve,
        ))
    };
    let bkbm1m = Arc::new(Bkbm1M::with_forwarding(Some(Arc::clone(&short))).into_ibor());
    let bkbm3m = Arc::new(Bkbm3M::with_forwarding(Some(ibor)).into_ibor());
    let selection = interpolated([&bkbm1m, &bkbm3m]);
    let helpers: Helpers = STUB_QUOTES
        .iter()
        .map(|&(n, basis)| {
            let terms = BasisSwapTerms {
                bootstrap_base_curve: true,
                ..nz_terms(months(n))
            };
            Arc::new(
                BasisSwapRateHelper::overnight_ibor(
                    quote(basis),
                    terms,
                    OvernightBasisLeg::new(overnight(None)),
                    indexed_leg(&bkbm3m, Some(&selection)),
                    false,
                    today(),
                )
                .unwrap(),
            )
        })
        .collect();
    // the 8M backward quarterly schedule has a broken front period
    check_stub_coupon(&helpers[1], 1, &bkbm1m, &bkbm3m);
    let curve: Curve = Arc::new(
        PiecewiseYieldCurve::new(
            today(),
            helpers
                .iter()
                .map(|h| Arc::clone(h) as Arc<dyn BootstrapHelper<dyn YieldTermStructure>>)
                .collect(),
            Actual365Fixed::new().into(),
            LogLinear,
            YieldBootstrapTrait::Discount,
        )
        .unwrap(),
    );
    assert_quotes_reproduced(&helpers, &curve);

    // rejected when the Ibor curve is the one being bootstrapped
    let rejected = BasisSwapRateHelper::overnight_ibor(
        quote(10.0e-4),
        nz_terms(months(8)),
        OvernightBasisLeg::new(overnight(Some(short))),
        indexed_leg(&bkbm3m, Some(&selection)),
        false,
        today(),
    );
    assert!(rejected.is_err());
}

/// `testIborIborStubIndexBootstrap`.
#[test]
fn ibor_ibor_stub_index_bootstrap() {
    let bkbm1m = Arc::new(Bkbm1M::with_forwarding(Some(flat_rate(today(), 0.02))).into_ibor());
    let bkbm3m = Arc::new(Bkbm3M::new().into_ibor());
    let bkbm6m = Arc::new(Bkbm6M::with_forwarding(Some(flat_rate(today(), 0.04))).into_ibor());
    let selection = interpolated([&bkbm1m, &bkbm6m]);
    let helper = |n, basis, base_selection, other_selection| -> Result<BasisSwapRateHelper> {
        BasisSwapRateHelper::ibor_ibor(
            quote(basis),
            BasisSwapTerms {
                discount_curve: Some(flat_rate(today(), 0.03)),
                bootstrap_base_curve: true,
                ..nz_terms(months(n))
            },
            indexed_leg(&bkbm3m, base_selection),
            indexed_leg(&bkbm6m, other_selection),
            today(),
        )
    };
    let helpers: Helpers = STUB_QUOTES
        .iter()
        .map(|&(n, basis)| Arc::new(helper(n, basis, None, Some(&selection)).unwrap()))
        .collect();
    // the 8M backward semiannual schedule has a broken front period
    check_stub_coupon(&helpers[1], 1, &bkbm1m, &bkbm6m);
    assert_quotes_reproduced(&helpers, &bootstrap(today(), &helpers));

    // rejected on the leg whose curve is being bootstrapped
    assert!(helper(8, 10.0e-4, Some(&selection), None).is_err());
}

/// `testOvernightIborAveragingAndTelescopicValueDates`.
#[test]
fn overnight_ibor_averaging_and_telescopic_value_dates() {
    let curve = flat_rate(today(), 0.01);
    let overnight = sofr(Some(&curve));
    let helper = |averaging_method, telescopic_value_dates| {
        BasisSwapRateHelper::overnight_ibor(
            quote(0.0010),
            BasisSwapTerms {
                discount_curve: Some(Arc::clone(&curve)),
                ..terms(years(2))
            },
            OvernightBasisLeg {
                index: Arc::clone(&overnight),
                payment_frequency: Some(Frequency::Annual),
                averaging_method,
                telescopic_value_dates,
            },
            IborBasisLeg::new(usd_libor(months(3), Some(&curve))),
            false,
            today(),
        )
        .unwrap()
    };
    let value_dates =
        |helper: &BasisSwapRateHelper| overnight_coupon(helper, 0).value_dates().len();
    let (simple, compound) = (RateAveragingType::Simple, RateAveragingType::Compound);
    let telescopic_compound = helper(compound, true);
    assert_eq!(
        overnight_coupon(&helper(simple, false), 0).averaging_method(),
        simple
    );
    assert_eq!(
        overnight_coupon(&telescopic_compound, 0).averaging_method(),
        compound
    );
    assert_eq!(
        value_dates(&helper(simple, true)),
        value_dates(&helper(simple, false))
    );
    assert!(value_dates(&telescopic_compound) < value_dates(&helper(compound, false)));

    let last = |leg| {
        telescopic_compound
            .swap()
            .leg(leg)
            .unwrap()
            .last()
            .unwrap()
            .as_ref()
    };
    let last_fixing = last(0).as_floating_coupon().unwrap().fixing_date().unwrap();
    let last_overnight_end = overnight
        .maturity_date(overnight.value_date(last_fixing).unwrap())
        .unwrap();
    let last_ibor: &IborCoupon = downcast_cashflow(last(1)).unwrap();
    let expected = [
        telescopic_compound.maturity_date(),
        last(0).date(),
        last(1).date(),
        last_overnight_end,
        last_ibor.fixing_end_date().unwrap(),
    ]
    .into_iter()
    .max()
    .unwrap();
    assert_eq!(telescopic_compound.latest_relevant_date(), expected);
    assert_eq!(telescopic_compound.pillar_date(), expected);

    OvernightIborCase {
        averaging_method: simple,
        telescopic_value_dates: true,
        ..OvernightIborCase::new(true, false)
    }
    .check();
}

/// `testOvernightOvernightOtherCurveBootstrap`.
#[test]
fn overnight_overnight_other_curve_bootstrap() {
    check_overnight_overnight_bootstrap(false, false);
    check_overnight_overnight_bootstrap(true, false);
}

/// `testOvernightOvernightBaseCurveBootstrap`.
#[test]
fn overnight_overnight_base_curve_bootstrap() {
    check_overnight_overnight_bootstrap(false, true);
    check_overnight_overnight_bootstrap(true, true);
}

/// `testOvernightOvernightDateGenerationRule`.
#[test]
fn overnight_overnight_date_generation_rule() {
    let curve = flat_rate(january_2010(), 0.01);
    let helper = |terms: BasisSwapTerms| {
        BasisSwapRateHelper::overnight_overnight(
            quote(0.0010),
            BasisSwapTerms {
                discount_curve: Some(Arc::clone(&curve)),
                ..terms
            },
            OvernightBasisLeg::new(fed_funds(Some(&curve))),
            OvernightBasisLeg::new(sofr(Some(&curve))),
            january_2010(),
        )
        .unwrap()
    };
    let defaults = terms(months(18));
    assert_eq!(defaults.rule, DateGenerationRule::Backward);
    check_stub_position(&helper(defaults.clone()), DateGenerationRule::Backward);
    let rule = DateGenerationRule::Forward;
    check_stub_position(&helper(BasisSwapTerms { rule, ..defaults }), rule);
}

/// `testOvernightOvernightNoFrequency`.
#[test]
fn overnight_overnight_no_frequency() {
    let curve = flat_rate(today(), 0.01);
    let leg = |index| OvernightBasisLeg {
        payment_frequency: Some(Frequency::NoFrequency),
        ..OvernightBasisLeg::new(index)
    };
    let helper = BasisSwapRateHelper::overnight_overnight(
        quote(0.0010),
        BasisSwapTerms {
            discount_curve: Some(Arc::clone(&curve)),
            ..terms(years(5))
        },
        leg(fed_funds(Some(&curve))),
        leg(sofr(Some(&curve))),
        today(),
    )
    .unwrap();
    for i in 0..2 {
        assert_eq!(helper.swap().leg(i).unwrap().len(), 1);
        let coupon = first_flow(&helper, i).as_coupon().unwrap();
        assert_eq!(coupon.accrual_start_date(), helper.earliest_date());
        assert_eq!(coupon.accrual_end_date(), helper.maturity_date());
    }
}

/// `testOvernightOvernightTelescopicValueDatesWithSimpleAveraging`.
#[test]
fn overnight_overnight_telescopic_value_dates_with_simple_averaging() {
    let curve = flat_rate(today(), 0.01);
    let helper = |telescopic_value_dates| {
        let leg = |index, averaging_method| OvernightBasisLeg {
            averaging_method,
            telescopic_value_dates,
            ..OvernightBasisLeg::new(index)
        };
        BasisSwapRateHelper::overnight_overnight(
            quote(0.0010),
            terms(years(1)),
            leg(fed_funds(Some(&curve)), RateAveragingType::Simple),
            leg(sofr(None), RateAveragingType::Compound),
            today(),
        )
        .unwrap()
    };
    let full = helper(false);
    let telescopic = helper(true);
    let value_dates = |helper, leg| overnight_coupon(helper, leg).value_dates().len();
    assert_eq!(value_dates(&telescopic, 0), value_dates(&full, 0));
    assert!(value_dates(&telescopic, 1) < value_dates(&full, 1));
    let rate = |helper| overnight_coupon(helper, 0).rate(today()).unwrap();
    assert!((rate(&telescopic) - rate(&full)).abs() < 1.0e-14);
}

/// `testOvernightIborMarginOnIborLeg`.
#[test]
fn overnight_ibor_margin_on_ibor_leg() {
    let quotes = [(1, -0.0010), (2, -0.0012), (5, -0.0015), (10, -0.0020)];
    let known = flat_rate(today(), 0.01);
    let discount = flat_rate(today(), 0.005);
    let helpers: Helpers = quotes
        .iter()
        .map(|&(n, basis)| {
            Arc::new(
                BasisSwapRateHelper::overnight_ibor(
                    quote(basis),
                    BasisSwapTerms {
                        discount_curve: Some(Arc::clone(&discount)),
                        ..terms(years(n))
                    },
                    OvernightBasisLeg::new(sofr(Some(&known))),
                    IborBasisLeg::new(usd_libor(months(6), None)),
                    true,
                    today(),
                )
                .unwrap(),
            )
        })
        .collect();
    let curve = bootstrap(today(), &helpers);
    let other = usd_libor(months(6), Some(&curve));
    for (n, basis) in quotes {
        let schedule = schedule(years(n), months(6), DateGenerationRule::Backward);
        let overnight = OvernightLeg::new(schedule, sofr(Some(&known)))
            .with_notional(100.0)
            .build(Some(today()))
            .unwrap();
        let npv = swap_npv(overnight, ibor_leg(years(n), &other, basis, 0), &discount);
        assert_fair(
            npv,
            &format!("{n}-year swap with the margin on the Ibor leg"),
        );
    }
}

/// Not in QuantLib's suite: C++ accepts an empty discount handle between
/// Ibor legs, and fails when pricing.
#[test]
fn ibor_ibor_needs_a_discount_curve() {
    let curve = flat_rate(today(), 0.01);
    let helper = BasisSwapRateHelper::ibor_ibor(
        quote(0.0010),
        terms(years(2)),
        IborBasisLeg::new(usd_libor(months(3), Some(&curve))),
        IborBasisLeg::new(usd_libor(months(6), Some(&curve))),
        today(),
    );
    assert!(helper.is_err());
}

/// Not in QuantLib's suite: pillar dates and discount factors from the C++
/// library.
#[test]
fn bootstrapped_discounts_match_cpp() {
    let known = flat_rate(today(), 0.01);
    let discount = flat_rate(today(), 0.005);
    let quotes = [(1, 0.0010), (5, 0.0015), (20, 0.0021)];
    let check = |helper: &dyn Fn(BasisSwapTerms, Spread) -> BasisSwapRateHelper,
                 expected: [Real; 3]| {
        let helpers: Helpers = quotes
            .iter()
            .map(|&(n, basis)| Arc::new(helper(terms(years(n)), basis)))
            .collect();
        let curve = bootstrap(today(), &helpers);
        let serials = [46314, 47773, 53252];
        for ((helper, serial), expected) in helpers.iter().zip(serials).zip(expected) {
            let pillar = helper.pillar_date();
            assert_eq!(pillar.serial_number(), serial);
            let calculated = curve.discount(pillar, false).unwrap();
            assert!(
                (calculated - expected).abs() < 1.0e-11,
                "{calculated} instead of {expected}"
            );
        }
    };
    check(
        &|terms, basis| {
            let terms = BasisSwapTerms {
                discount_curve: Some(Arc::clone(&discount)),
                bootstrap_base_curve: true,
                ..terms
            };
            BasisSwapRateHelper::ibor_ibor(
                quote(basis),
                terms,
                IborBasisLeg::new(usd_libor(months(3), None)),
                IborBasisLeg::new(usd_libor(months(6), Some(&known))),
                today(),
            )
            .unwrap()
        },
        [
            0.990_947_836_473_764_9,
            0.958_386_472_692_539_7,
            0.854_268_832_508_619_1,
        ],
    );
    let overnight_ibor = |terms, basis| {
        BasisSwapRateHelper::overnight_ibor(
            quote(basis),
            terms,
            OvernightBasisLeg::new(sofr(Some(&known))),
            IborBasisLeg::new(usd_libor(months(6), None)),
            false,
            today(),
        )
        .unwrap()
    };
    check(
        &|terms, basis| {
            let discount_curve = Some(Arc::clone(&discount));
            overnight_ibor(
                BasisSwapTerms {
                    discount_curve,
                    ..terms
                },
                basis,
            )
        },
        [
            0.988_932_510_278_154_4,
            0.943_963_556_091_998_2,
            0.784_384_443_791_928_7,
        ],
    );
    check(
        &overnight_ibor,
        [
            0.988_932_510_211_895_1,
            0.943_947_219_301_718_1,
            0.784_050_937_702_459_6,
        ],
    );
}
