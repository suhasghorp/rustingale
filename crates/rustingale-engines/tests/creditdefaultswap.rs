//! Port of QuantLib `test-suite/creditdefaultswap.cpp`.
//!
//! C++ reprices a swap after moving the global evaluation date; here the
//! engines and `MakeCreditDefaultSwap` take the evaluation date. The cases
//! on `Date::todaysDate()` use a fixed date.

use std::sync::Arc;

use rustingale_cashflows::{CashFlow, Coupon};
use rustingale_core::Real;
use rustingale_core::{Quote, SimpleQuote};
use rustingale_currencies::Currency;
use rustingale_engines::{
    AccrualBias, DepositRateHelper, ForwardsInCouponPeriod, IntegralCdsEngine, IsdaCdsEngine,
    MidPointCdsEngine, NumericalFix, SwapRateHelper, SwapRateHelperTerms, conventional_spread,
    implied_hazard_rate,
};
use rustingale_indexes::IborIndex;
use rustingale_instruments::{
    CdsPricingModel, Claim, CreditDefaultSwap, CreditDefaultSwapResults, FaceValueAccrualClaim,
    FixedRateBond, FixedRateBondTerms, InstrumentResults, MakeCreditDefaultSwap, PricingEngine,
    ProtectionSide,
};
use rustingale_math::interpolations::LogLinear;
use rustingale_termstructures::bootstrap::BootstrapHelper;
use rustingale_termstructures::credit::{
    DefaultProbabilityTermStructure, FlatHazardRate, InterpolatedHazardRateCurve,
};
use rustingale_termstructures::yields::{
    FlatForward, InterpolatedDiscountCurve, PiecewiseYieldCurve, YieldBootstrapSolver,
    YieldBootstrapTrait, YieldTermStructure,
};
use rustingale_time::calendars::target::Target;
use rustingale_time::calendars::united_states::{UnitedStates, UnitedStatesMarket};
use rustingale_time::calendars::weekends_only::WeekendsOnly;
use rustingale_time::daycounters::{Actual360, Actual365Fixed, Thirty360, Thirty360Convention};
use rustingale_time::{
    BusinessDayConvention, Calendar, Date, DateGenerationRule, DayCounter, Frequency, MakeSchedule,
    Month, Period, Schedule, TimeUnit, cds_maturity,
};

use BusinessDayConvention::{Following, ModifiedFollowing, Unadjusted};
use ProtectionSide::{Buyer, Seller};

/// Relative tolerance against QuantLib's values.
const QUANTLIB_TOLERANCE: Real = 1e-12;

fn a360() -> DayCounter {
    DayCounter::new(Actual360::new())
}

fn a365() -> DayCounter {
    DayCounter::new(Actual365Fixed::new())
}

fn target() -> Calendar {
    Calendar::new(Target::new())
}

fn date(d: i32, m: Month, y: i32) -> Date {
    Date::new(d, m, y).unwrap()
}

fn years(n: i32) -> Period {
    Period::new(n, TimeUnit::Years)
}

fn months(n: i32) -> Period {
    Period::new(n, TimeUnit::Months)
}

/// The fixed date standing in for C++'s `Date::todaysDate()`.
fn todays_date() -> Date {
    target().adjust(date(8, Month::December, 2026), Following)
}

fn flat_forward(today: Date, rate: Real) -> Arc<dyn YieldTermStructure> {
    Arc::new(FlatForward::continuous(today, rate, a360()).unwrap())
}

fn flat_hazard(
    today: Date,
    calendar: Calendar,
    h: Real,
) -> Arc<dyn DefaultProbabilityTermStructure> {
    Arc::new(FlatHazardRate::from_settlement_days(today, 0, calendar, h, a360()).unwrap())
}

fn assert_close(what: &str, calculated: Real, expected: Real, tol: Real) {
    let error = (calculated - expected).abs();
    assert!(
        error <= tol,
        "{what}: expected {expected}, calculated {calculated}, error {error:e}, tolerance {tol:e}"
    );
}

fn assert_quantlib(what: &str, calculated: Real, quantlib: Real) {
    assert_close(
        what,
        calculated,
        quantlib,
        QUANTLIB_TOLERANCE * quantlib.abs().max(1.0),
    );
}

/// All of the results against QuantLib's `[NPV, default leg, coupon leg,
/// upfront, accrual rebate, fair spread, coupon-leg BPS]`.
fn assert_results(what: &str, r: &CreditDefaultSwapResults, quantlib: [Real; 7]) {
    let calculated = [
        r.value,
        r.default_leg_npv,
        r.coupon_leg_npv,
        r.upfront_npv,
        r.accrual_rebate_npv,
        r.fair_spread().unwrap(),
        r.coupon_leg_bps().unwrap(),
    ];
    let names = [
        "NPV",
        "default leg",
        "coupon leg",
        "upfront",
        "accrual rebate",
        "fair spread",
        "coupon-leg BPS",
    ];
    for ((name, c), q) in names.iter().zip(calculated).zip(quantlib) {
        assert_quantlib(&format!("{what} {name}"), c, q);
    }
}

fn semiannual(issue: Date, maturity: Date, calendar: &Calendar) -> Schedule {
    Schedule::new(
        issue,
        maturity,
        Period::from_frequency(Frequency::Semiannual).unwrap(),
        calendar.clone(),
        ModifiedFollowing,
        ModifiedFollowing,
        DateGenerationRule::Forward,
        false,
        None,
        None,
    )
    .unwrap()
}

/// C++ `testCachedValue`: the mid-point engine against cached values, and
/// the integral engine in steps of a day and a week against them.
#[test]
fn test_cached_value() {
    let today = date(9, Month::June, 2006);
    let calendar = target();
    let probability = flat_hazard(today, calendar.clone(), 0.01234);
    let discount = flat_forward(today, 0.06);
    let issue = calendar
        .advance(today, -1, TimeUnit::Years, Following, false)
        .unwrap();
    let maturity = calendar
        .advance(issue, 10, TimeUnit::Years, Following, false)
        .unwrap();
    let schedule = semiannual(issue, maturity, &calendar);
    let (notional, recovery) = (10000.0, 0.4);
    let cds =
        CreditDefaultSwap::builder(Seller, notional, 0.012, schedule, ModifiedFollowing, a360())
            .build()
            .unwrap();
    let (npv, fair_rate) = (295.0153398, 0.007517539081);

    let midpoint = MidPointCdsEngine::new(
        Arc::clone(&probability),
        recovery,
        Arc::clone(&discount),
        today,
    )
    .calculate(&cds)
    .unwrap();
    assert_close("mid-point NPV", midpoint.value, npv, 1e-7);
    assert_close(
        "mid-point fair rate",
        midpoint.fair_spread().unwrap(),
        fair_rate,
        1e-7,
    );
    assert!(midpoint.fair_upfront().is_err(), "the upfront is paid");
    assert_results(
        "mid-point vs QuantLib",
        &midpoint,
        [
            295.01533975642167,
            -494.75897857206098,
            789.77431832848265,
            0.0,
            0.0,
            0.0075174737960969906,
            6.5814526527373554,
        ],
    );

    let integral = |step, quantlib| {
        let results = IntegralCdsEngine::new(
            step,
            Arc::clone(&probability),
            recovery,
            Arc::clone(&discount),
            today,
        )
        .calculate(&cds)
        .unwrap();
        assert_close(
            &format!("integral {step} NPV"),
            results.value,
            npv,
            notional * 1e-5 * 10.0,
        );
        assert_close(
            &format!("integral {step} fair rate"),
            results.fair_spread().unwrap(),
            fair_rate,
            1e-5,
        );
        assert_results(&format!("integral {step} vs QuantLib"), &results, quantlib);
    };
    integral(
        Period::new(1, TimeUnit::Days),
        [
            295.04978870917131,
            -494.72824919388466,
            789.77803790305597,
            0.0,
            0.0,
            0.0075169714849114885,
            6.5814836491921334,
        ],
    );
    integral(
        Period::new(1, TimeUnit::Weeks),
        [
            295.3773939431764,
            -494.48160141947216,
            789.85899536264856,
            0.0,
            0.0,
            0.0075124538074156965,
            6.5821582946887389,
        ],
    );
}

/// A bought swap with an upfront, paying neither the accrual nor at
/// default time, against QuantLib (mid-point and weekly integral engines).
#[test]
fn test_buyer_with_upfront_paying_at_period_end() {
    let today = date(9, Month::June, 2006);
    let calendar = target();
    let probability = flat_hazard(today, calendar.clone(), 0.01234);
    let discount = flat_forward(today, 0.06);
    let issue = calendar
        .advance(today, -1, TimeUnit::Years, Following, false)
        .unwrap();
    let maturity = calendar
        .advance(issue, 10, TimeUnit::Years, Following, false)
        .unwrap();
    let cds = CreditDefaultSwap::builder(
        Buyer,
        10000.0,
        0.012,
        semiannual(issue, maturity, &calendar),
        ModifiedFollowing,
        a360(),
    )
    .with_upfront(0.02)
    .settles_accrual(false)
    .pays_at_default_time(false)
    .build()
    .unwrap();
    let quantlib = [
        -300.00047502429948,
        487.26910094436255,
        -787.26957596866202,
        0.0,
        0.0,
        0.0074272261875963875,
        -6.5605797997388509,
    ];
    let midpoint =
        MidPointCdsEngine::new(Arc::clone(&probability), 0.4, Arc::clone(&discount), today);
    assert_results("mid-point", &midpoint.calculate(&cds).unwrap(), quantlib);
    let integral = IntegralCdsEngine::new(
        Period::new(1, TimeUnit::Weeks),
        probability,
        0.4,
        discount,
        today,
    );
    let integral = integral.calculate(&cds).unwrap();
    assert_results("integral", &integral, quantlib);
    // the upfront is paid, so there is no fair upfront (C++'s Null)
    assert!(midpoint.calculate(&cds).unwrap().fair_upfront().is_err());
    assert!(integral.fair_upfront().is_err());
}

/// A claim net of a reference bond's accrued interest at default
/// (`FaceValueAccrualClaim`, Rust-only), with the mid-point engine,
/// against QuantLib.
#[test]
fn test_face_value_accrual_claim() {
    let today = date(13, Month::January, 2025);
    let calendar = target();
    let bond = FixedRateBond::new(FixedRateBondTerms::new(
        0,
        100.0,
        semiannual(
            date(13, Month::November, 2023),
            date(13, Month::November, 2033),
            &calendar,
        ),
        vec![0.05],
        a360(),
    ))
    .unwrap();
    let claim: Arc<dyn Claim> = Arc::new(FaceValueAccrualClaim::new(Arc::new(bond.bond().clone())));
    let cds = CreditDefaultSwap::builder(
        Buyer,
        1e6,
        0.012,
        semiannual(
            date(13, Month::November, 2023),
            date(13, Month::November, 2028),
            &calendar,
        ),
        ModifiedFollowing,
        a360(),
    )
    .with_claim(claim)
    .build()
    .unwrap();
    let engine = MidPointCdsEngine::new(
        flat_hazard(today, calendar, 0.015),
        0.4,
        flat_forward(today, 0.03),
        today,
    );
    let r = engine.calculate(&cds).unwrap();
    assert_eq!(r.npv(), r.value);
    let quantlib = [
        -13100.990048203403,
        31409.332428308127,
        -44510.32247651153,
        0.0,
        0.0,
        0.0084679680615344262,
        -370.91935397092942,
    ];
    assert_results("mid-point", &r, quantlib);
}

/// `MakeCreditDefaultSwap` with a date rule other than the CDS ones:
/// protection starts the day after the trade and ends a tenor after it,
/// as in QuantLib.
#[test]
fn test_make_cds_with_forward_rule() {
    let today = date(13, Month::January, 2025);
    let cds = MakeCreditDefaultSwap::from_tenor(years(5), 0.01, today)
        .with_date_generation_rule(DateGenerationRule::Forward)
        .build()
        .unwrap();
    assert_eq!(cds.protection_start_date(), date(14, Month::January, 2025));
    assert_eq!(cds.protection_end_date(), date(13, Month::January, 2030));
    assert_eq!(cds.coupons().len(), 20);
    assert_eq!(
        cds.coupons().last().unwrap().date(),
        date(14, Month::January, 2030)
    );
}

/// A sold, seasoned swap from `MakeCreditDefaultSwap` with an upfront
/// still to be paid and an accrual rebate, settling the accrual at period
/// end or at default time (Rust-only), against QuantLib: the mid-point
/// engine and the integral engine in steps of five days. Checks the
/// legs, the fair spread and upfront, and both BPS.
#[test]
fn test_seller_with_upfront_and_rebate() {
    let today = date(13, Month::January, 2025);
    let probability = flat_hazard(today, target(), 0.015);
    let discount = flat_forward(today, 0.03);
    let quantlib: [[Real; 9]; 4] = [
        [
            34733.772063255557,
            -41964.356070990812,
            47399.898051857512,
            29992.500937421879,
            -694.27085503302237,
            0.0089848608378914913,
            -0.0047424565917922063,
            473.99898051857514,
            99.975003124739615,
        ],
        [
            34733.77206325555,
            -41964.356070990812,
            47399.898051857504,
            29992.500937421879,
            -694.27085503302237,
            0.0089848608378914931,
            -0.0047424565917921985,
            473.99898051857502,
            99.975003124739615,
        ],
        [
            34486.769106554406,
            -42123.46835188313,
            47312.007376048678,
            29992.500937421879,
            -694.27085503302237,
            0.0090359317065712812,
            -0.0044953918766323939,
            473.12007376048683,
            99.975003124739615,
        ],
        [
            34501.219834877207,
            -42114.130065637059,
            47317.119818125408,
            29992.500937421879,
            -694.27085503302237,
            0.0090329379268468731,
            -0.0045098462180888981,
            473.17119818125411,
            99.975003124739615,
        ],
    ];
    let mut expected = quantlib.iter();
    for at_default in [false, true] {
        let cds = MakeCreditDefaultSwap::from_tenor(years(5), 0.01, today)
            .with_side(Seller)
            .with_nominal(1e6)
            .with_upfront_rate(0.03)
            .pay_at_default_time(at_default)
            .build()
            .unwrap();
        let midpoint =
            MidPointCdsEngine::new(Arc::clone(&probability), 0.4, Arc::clone(&discount), today);
        let integral = IntegralCdsEngine::new(
            Period::new(5, TimeUnit::Days),
            Arc::clone(&probability),
            0.4,
            Arc::clone(&discount),
            today,
        );
        let results = [
            ("mid-point", midpoint.calculate(&cds).unwrap()),
            ("integral", integral.calculate(&cds).unwrap()),
        ];
        for (engine, r) in results {
            let calculated = [
                r.value,
                r.default_leg_npv,
                r.coupon_leg_npv,
                r.upfront_npv,
                r.accrual_rebate_npv,
                r.fair_spread().unwrap(),
                r.fair_upfront().unwrap(),
                r.coupon_leg_bps().unwrap(),
                r.upfront_bps().unwrap(),
            ];
            let q = expected.next().unwrap();
            for (i, (c, q)) in calculated.into_iter().zip(q).enumerate() {
                assert_quantlib(
                    &format!("{engine}, paying at default time {at_default}, result {i}"),
                    c,
                    *q,
                );
            }
        }
    }
}

/// A seasoned swap whose current coupon started before today (Rust-only):
/// the integral engine integrates that coupon from today. Against
/// QuantLib.
#[test]
fn test_integral_engine_mid_coupon() {
    let today = date(13, Month::January, 2025);
    let calendar = target();
    let cds = CreditDefaultSwap::builder(
        Buyer,
        1e6,
        0.012,
        semiannual(
            date(13, Month::November, 2023),
            date(13, Month::November, 2028),
            &calendar,
        ),
        ModifiedFollowing,
        a360(),
    )
    .build()
    .unwrap();
    let integral = IntegralCdsEngine::new(
        Period::new(5, TimeUnit::Days),
        flat_hazard(today, calendar, 0.015),
        0.4,
        flat_forward(today, 0.03),
        today,
    );
    let quantlib = [
        -12412.437081859578,
        32101.936576629399,
        -44514.373658488978,
        0.0,
        0.0,
        0.0086539067554888532,
        -370.95311382074152,
    ];
    assert_results("integral", &integral.calculate(&cds).unwrap(), quantlib);
}

/// C++ `testCachedMarketValue`: a discount curve and a piecewise flat
/// hazard rate curve from market default probabilities.
#[test]
fn test_cached_market_value() {
    use TimeUnit::{Months, Weeks, Years};
    let eval_date = date(9, Month::June, 2006);
    let calendar = Calendar::new(UnitedStates::new(UnitedStatesMarket::GovernmentBond));
    let advance = |n, unit| {
        calendar
            .advance(eval_date, n, unit, ModifiedFollowing, false)
            .unwrap()
    };
    let discount_dates = vec![
        eval_date,
        advance(1, Weeks),
        advance(1, Months),
        advance(2, Months),
        advance(3, Months),
        advance(6, Months),
        advance(12, Months),
        advance(2, Years),
        advance(3, Years),
        advance(4, Years),
        advance(5, Years),
        advance(6, Years),
        advance(7, Years),
        advance(8, Years),
        advance(9, Years),
        advance(10, Years),
        advance(15, Years),
    ];
    let dfs = vec![
        1.0,
        0.9990151375768731,
        0.99570502636871183,
        0.99118260474528685,
        0.98661167950906203,
        0.9732592953359388,
        0.94724424481038083,
        0.89844996737120875,
        0.85216647839921411,
        0.80775477692556874,
        0.76517289234200347,
        0.72401019553182933,
        0.68503909569219212,
        0.64797499814013748,
        0.61263171936255534,
        0.5791942350748791,
        0.43518868769953606,
    ];
    let discount: Arc<dyn YieldTermStructure> =
        Arc::new(InterpolatedDiscountCurve::new(discount_dates, dfs, a360()).unwrap());

    let day_counter = DayCounter::new(Thirty360::new(Thirty360Convention::BondBasis));
    let dates = vec![
        eval_date,
        advance(6, Months),
        advance(1, Years),
        advance(2, Years),
        advance(3, Years),
        advance(4, Years),
        advance(5, Years),
        advance(7, Years),
        advance(10, Years),
    ];
    let default_probabilities: [Real; 9] = [
        0.0, 0.0047, 0.0093, 0.0286, 0.0619, 0.0953, 0.1508, 0.2288, 0.3666,
    ];
    let mut hazard_rates = vec![0.0];
    for i in 1..dates.len() {
        let t1 = day_counter.year_fraction(dates[0], dates[i - 1]);
        let t2 = day_counter.year_fraction(dates[0], dates[i]);
        let s1 = 1.0 - default_probabilities[i - 1];
        let s2 = 1.0 - default_probabilities[i];
        hazard_rates.push((s1 / s2).ln() / (t2 - t1));
    }
    let probability: Arc<dyn DefaultProbabilityTermStructure> =
        Arc::new(InterpolatedHazardRateCurve::new(dates, hazard_rates, day_counter).unwrap());

    let schedule = semiannual(
        date(20, Month::March, 2006),
        date(20, Month::June, 2013),
        &calendar,
    );
    let cds =
        CreditDefaultSwap::builder(Seller, 100.0, 0.0224, schedule, ModifiedFollowing, a360())
            .build()
            .unwrap();
    let results = MidPointCdsEngine::new(probability, 0.25, discount, eval_date)
        .calculate(&cds)
        .unwrap();
    assert_close("NPV", results.value, -1.364048777, 1e-9);
    assert_close(
        "fair rate",
        results.fair_spread().unwrap(),
        0.0248429452,
        1e-9,
    );
}

/// C++ `testImpliedHazardRate`: the implied flat hazard rate lies between
/// the curve's two rates, grows with maturity, and reprices the swap; also
/// the conventional spread, against QuantLib.
#[test]
#[expect(clippy::too_many_lines, reason = "C++'s test case, check by check")]
fn test_implied_hazard_rate() {
    // QuantLib's NPV, implied rate, repriced NPV and conventional spread
    const QUANTLIB: [[Real; 4]; 5] = [
        [
            -4304.4421033468589,
            0.3071549290250658,
            -4304.4421033468434,
            0.011999999999999971,
        ],
        [
            -4590.1233647604276,
            0.31696971333315854,
            -4590.1233647604267,
            0.011999999999999946,
        ],
        [
            -4775.8842070237279,
            0.3226347164421558,
            -4775.8842118378452,
            0.011999999999999915,
        ],
        [
            -4896.6729852152948,
            0.32550108914086967,
            -4896.6729862010334,
            0.011999999999999844,
        ],
        [
            -4975.5581606316528,
            0.32647371019896698,
            -4975.5581611447387,
            0.011999999999999752,
        ],
    ];
    let calendar = target();
    let today = todays_date();
    let (h1, h2) = (0.30, 0.40);
    let probability: Arc<dyn DefaultProbabilityTermStructure> = Arc::new(
        InterpolatedHazardRateCurve::new(
            vec![today, today + years(5), today + years(10)],
            vec![h1, h1, h2],
            a365(),
        )
        .unwrap(),
    );
    let discount = Arc::new(FlatForward::continuous(today, 0.03, a360()).unwrap())
        as Arc<dyn YieldTermStructure>;
    let issue = calendar
        .advance(today, -6, TimeUnit::Months, Following, false)
        .unwrap();
    let recovery = 0.4;
    let mut latest = None;
    for (n, [q_npv, q_h, q_npv2, q_spread]) in (6..=10).zip(QUANTLIB) {
        let maturity = calendar
            .advance(issue, n, TimeUnit::Years, Following, false)
            .unwrap();
        let cds = CreditDefaultSwap::builder(
            Seller,
            10000.0,
            0.012,
            semiannual(issue, maturity, &calendar),
            ModifiedFollowing,
            a360(),
        )
        .build()
        .unwrap();
        let npv = MidPointCdsEngine::new(
            Arc::clone(&probability),
            recovery,
            Arc::clone(&discount),
            today,
        )
        .calculate(&cds)
        .unwrap()
        .value;
        let flat_rate = implied_hazard_rate(
            &cds,
            npv,
            &discount,
            &a365(),
            recovery,
            1e-8,
            CdsPricingModel::Midpoint,
            today,
        )
        .unwrap();
        assert!(
            (h1..=h2).contains(&flat_rate),
            "{n} years: implied rate {flat_rate}"
        );
        if let Some(previous) = latest {
            assert!(
                flat_rate >= previous,
                "{n} years: implied rate {flat_rate} below {previous}"
            );
        }
        latest = Some(flat_rate);

        let flat: Arc<dyn DefaultProbabilityTermStructure> =
            Arc::new(FlatHazardRate::new(today, flat_rate, a365()));
        let npv2 = MidPointCdsEngine::new(flat, recovery, Arc::clone(&discount), today)
            .calculate(&cds)
            .unwrap()
            .value;
        assert_close(&format!("{n} years: repriced"), npv2, npv, 1.0);

        let spread = conventional_spread(
            &cds,
            recovery,
            &discount,
            &a365(),
            CdsPricingModel::Midpoint,
            today,
        )
        .unwrap();
        assert_quantlib(&format!("{n} years: NPV"), npv, q_npv);
        assert_close(&format!("{n} years: implied rate"), flat_rate, q_h, 1e-8);
        assert_close(&format!("{n} years: repriced NPV"), npv2, q_npv2, 1e-4);
        assert_close(
            &format!("{n} years: conventional spread"),
            spread,
            q_spread,
            1e-12,
        );
    }
}

fn twentieth_imm_schedule(issue: Date, calendar: &Calendar) -> Schedule {
    let maturity = calendar
        .advance(issue, 10, TimeUnit::Years, Following, false)
        .unwrap();
    MakeSchedule::new()
        .from(issue)
        .to(maturity)
        .with_frequency(Frequency::Quarterly)
        .unwrap()
        .with_calendar(calendar.clone())
        .with_termination_date_convention(Following)
        .with_rule(DateGenerationRule::TwentiethIMM)
        .build()
        .unwrap()
}

/// C++ `testFairSpread`: a swap at the fair spread is worth zero.
#[test]
fn test_fair_spread() {
    let calendar = target();
    let today = todays_date();
    let engine = MidPointCdsEngine::new(
        flat_hazard(today, calendar.clone(), 0.01234),
        0.4,
        flat_forward(today, 0.06),
        today,
    );
    let issue = calendar
        .advance(today, -1, TimeUnit::Years, Following, false)
        .unwrap();
    let schedule = twentieth_imm_schedule(issue, &calendar);
    let swap = |spread| {
        CreditDefaultSwap::builder(Seller, 10000.0, spread, schedule.clone(), Following, a360())
            .build()
            .unwrap()
    };
    let fair_rate = engine
        .calculate(&swap(0.001))
        .unwrap()
        .fair_spread()
        .unwrap();
    let fair_npv = engine.calculate(&swap(fair_rate)).unwrap().value;
    assert!(
        fair_npv.abs() <= 1e-9,
        "NPV {fair_npv} at the fair spread {fair_rate}"
    );
    assert_quantlib("fair spread vs QuantLib", fair_rate, 0.007225617390287045);
}

/// C++ `testFairUpfront`: a swap at the fair upfront is worth zero,
/// starting from an upfront and from none; settlement-date flows included.
#[test]
fn test_fair_upfront() {
    let calendar = target();
    let today = todays_date();
    let engine = MidPointCdsEngine::new(
        flat_hazard(today, calendar.clone(), 0.01234),
        0.4,
        flat_forward(today, 0.06),
        today,
    )
    .with_include_settlement_date_flows(true);
    let schedule = twentieth_imm_schedule(today, &calendar);
    let swap = |upfront| {
        CreditDefaultSwap::builder(Seller, 10000.0, 0.05, schedule.clone(), Following, a360())
            .with_upfront(upfront)
            .build()
            .unwrap()
    };
    for upfront in [0.001, 0.0] {
        let fair_upfront = engine
            .calculate(&swap(upfront))
            .unwrap()
            .fair_upfront()
            .unwrap();
        let fair_npv = engine.calculate(&swap(fair_upfront)).unwrap().value;
        assert!(
            fair_npv.abs() <= 1e-9,
            "NPV {fair_npv} at the fair upfront {fair_upfront}"
        );
        assert_quantlib(
            "fair upfront vs QuantLib",
            fair_upfront,
            -0.30438447705859695,
        );
    }
}

/// C++ `testAccrualRebateAmounts`: the rebate on various trade dates, from
/// the ISDA CDS model's documentation.
#[test]
fn test_accrual_rebate_amounts() {
    let (notional, spread, maturity) = (10_000_000.0, 0.0100, date(20, Month::June, 2014));
    let inputs = [
        (date(18, Month::March, 2009), 24166.67),
        (date(19, Month::March, 2009), 0.00),
        (date(20, Month::March, 2009), 277.78),
        (date(23, Month::March, 2009), 1111.11),
        (date(19, Month::June, 2009), 25555.56),
        (date(20, Month::June, 2009), 25833.33),
        (date(21, Month::June, 2009), 0.00),
        (date(22, Month::June, 2009), 277.78),
        (date(18, Month::June, 2014), 25277.78),
        (date(19, Month::June, 2014), 25555.56),
    ];
    for (trade_date, expected) in inputs {
        let cds = MakeCreditDefaultSwap::from_term_date(maturity, spread, trade_date)
            .with_nominal(notional)
            .build()
            .unwrap();
        let rebate = cds.accrual_rebate().unwrap().fixed_amount();
        assert_close(&format!("{trade_date}"), rebate, expected, 0.01);
    }
}

/// C++ `testDefaultConventions`: `MakeCreditDefaultSwap`'s defaults and
/// overrides.
#[test]
#[expect(clippy::too_many_lines, reason = "C++'s test case, check by check")]
fn test_default_conventions() {
    let today = date(6, Month::March, 2026); // a Friday
    let make = || MakeCreditDefaultSwap::from_tenor(years(5), 0.01, today);
    let first_and_last = |cds: &CreditDefaultSwap| {
        let coupons = cds.coupons();
        (coupons[0].clone(), coupons[coupons.len() - 1].clone())
    };

    let cds = make().build().unwrap();
    assert_eq!(cds.running_spread(), 0.01);
    assert_eq!(cds.notional(), 1.0);
    assert_eq!(cds.upfront(), Some(0.0));
    assert_eq!(cds.trade_date(), today);
    assert_eq!(cds.cash_settlement_days(), 3);
    assert_eq!(cds.upfront_payment().date(), today + 5);
    assert_eq!(cds.protection_start_date(), today);
    assert_eq!(
        cds.protection_end_date(),
        cds_maturity(today, years(5), DateGenerationRule::CDS)
            .unwrap()
            .unwrap()
    );
    assert_eq!(cds.coupons().len(), 21);
    assert!(cds.settles_accrual());
    assert!(cds.pays_at_default_time());
    assert!(cds.rebates_accrual());
    let (first, last) = first_and_last(&cds);
    assert_eq!(first.day_counter().name(), "Actual/360");
    assert_eq!(last.day_counter().name(), "Actual/360 (inc)");

    let term_date = cds_maturity(today, years(3), DateGenerationRule::CDS2015)
        .unwrap()
        .unwrap();
    let cds = MakeCreditDefaultSwap::from_term_date(term_date, 0.01, today)
        .build()
        .unwrap();
    assert_eq!(cds.protection_end_date(), term_date);

    let term_date = cds_maturity(today - 4, years(10), DateGenerationRule::CDS2015)
        .unwrap()
        .unwrap();
    let schedule = Schedule::new(
        today - 4,
        term_date,
        months(3),
        Calendar::new(WeekendsOnly::new()),
        Following,
        Unadjusted,
        DateGenerationRule::CDS2015,
        false,
        None,
        None,
    )
    .unwrap();
    let cds = MakeCreditDefaultSwap::from_schedule(schedule.clone(), 0.01, today)
        .build()
        .unwrap();
    assert_eq!(cds.protection_start_date(), schedule.dates()[0]);
    assert_eq!(
        cds.protection_end_date(),
        schedule.dates()[schedule.len() - 1]
    );

    let cds = make()
        .with_nominal(10000.0)
        .with_upfront_rate(0.02)
        .build()
        .unwrap();
    assert_eq!(cds.notional(), 10000.0);
    assert_eq!(first_and_last(&cds).0.nominal(), 10000.0);
    assert_eq!(cds.upfront(), Some(0.02));
    assert_eq!(cds.upfront_payment().fixed_amount(), 200.0);

    let cds = make().with_cash_settlement_days(2).build().unwrap();
    assert_eq!(cds.cash_settlement_days(), 2);
    assert_eq!(cds.upfront_payment().date(), today + 4);

    let cds = make()
        .with_cash_settlement_days(2)
        .with_upfront_date(today + 7)
        .build()
        .unwrap();
    assert_eq!(cds.cash_settlement_days(), 2);
    assert_eq!(cds.upfront_payment().date(), today + 7);

    let cds = make().with_protection_start(today + 2).build().unwrap();
    assert_eq!(cds.protection_start_date(), today + 2);

    let cds = make().with_coupon_tenor(months(6)).build().unwrap();
    assert_eq!(cds.coupons().len(), 11);

    let cds = make().with_trade_date(today + 3).build().unwrap();
    assert_eq!(cds.trade_date(), today + 3);
    assert_eq!(cds.cash_settlement_days(), 3);
    assert_eq!(cds.upfront_payment().date(), today + 6);
    assert_eq!(cds.protection_start_date(), today + 3);

    assert!(
        !make()
            .settle_accrual(false)
            .build()
            .unwrap()
            .settles_accrual()
    );
    assert!(
        !make()
            .pay_at_default_time(false)
            .build()
            .unwrap()
            .pays_at_default_time()
    );
    assert!(
        !make()
            .rebate_accrual(false)
            .build()
            .unwrap()
            .rebates_accrual()
    );

    let cds = make().with_day_counter(a365()).build().unwrap();
    let (first, last) = first_and_last(&cds);
    assert_eq!(first.day_counter().name(), "Actual/365 (Fixed)");
    assert_eq!(last.day_counter().name(), "Actual/360 (inc)");

    let cds = make().with_last_period_day_counter(a365()).build().unwrap();
    let (first, last) = first_and_last(&cds);
    assert_eq!(first.day_counter().name(), "Actual/360");
    assert_eq!(last.day_counter().name(), "Actual/365 (Fixed)");
}

/// The instrument's and engines' errors, and an expired swap.
#[test]
fn test_cds_errors_and_expiry() {
    let today = date(9, Month::June, 2006);
    let calendar = target();
    let issue = calendar
        .advance(today, -1, TimeUnit::Years, Following, false)
        .unwrap();
    let schedule = semiannual(issue, issue + years(2), &calendar);
    let error =
        CreditDefaultSwap::builder(Seller, 100.0, 0.01, schedule.clone(), Following, a360())
            .with_protection_start(issue + 10)
            .build()
            .unwrap_err()
            .to_string();
    assert!(
        error.contains("protection can not start after accrual"),
        "{error}"
    );
    let error =
        CreditDefaultSwap::builder(Seller, 100.0, 0.01, schedule.clone(), Following, a360())
            .with_protection_start(issue - 10)
            .with_upfront(0.01)
            .with_upfront_date(issue - 20)
            .build()
            .unwrap_err()
            .to_string();
    assert!(
        error.contains("must not be before the protection start"),
        "{error}"
    );

    let cds = CreditDefaultSwap::builder(Seller, 100.0, 0.01, schedule, Following, a360())
        .build()
        .unwrap();
    let later = issue + years(3);
    let engine = MidPointCdsEngine::new(
        flat_hazard(later, calendar.clone(), 0.01),
        0.4,
        flat_forward(later, 0.05),
        later,
    );
    assert_eq!(
        engine.calculate(&cds).unwrap(),
        CreditDefaultSwapResults::expired()
    );
    let integral = IntegralCdsEngine::new(
        Period::new(0, TimeUnit::Days),
        flat_hazard(today, calendar, 0.01),
        0.4,
        flat_forward(today, 0.05),
        today,
    );
    assert!(
        integral
            .calculate(&cds)
            .unwrap_err()
            .to_string()
            .contains("null period set")
    );
}

/// An ISDA discount curve: deposits and swaps on WeekendsOnly, bootstrapped
/// log-linearly in the discount factors on Act/365 (Fixed).
fn isda_curve(
    today: Date,
    deposits: &[(i32, Real)],
    swaps: &[(i32, Real)],
    ibor_tenor: Period,
    fixed_frequency: Frequency,
) -> Arc<dyn YieldTermStructure> {
    let calendar = Calendar::new(WeekendsOnly::new());
    let quote = |q: Real| -> Arc<dyn Quote> { Arc::new(SimpleQuote::new(q)) };
    let mut helpers: Vec<Arc<dyn BootstrapHelper<dyn YieldTermStructure>>> = Vec::new();
    for &(n, q) in deposits {
        helpers.push(Arc::new(
            DepositRateHelper::new(
                quote(q),
                months(n),
                2,
                calendar.clone(),
                ModifiedFollowing,
                false,
                a360(),
                today,
            )
            .unwrap(),
        ));
    }
    let index = Arc::new(IborIndex::new(
        "IsdaIbor",
        ibor_tenor,
        2,
        Currency::default(),
        calendar.clone(),
        ModifiedFollowing,
        false,
        a360(),
    ));
    for &(n, q) in swaps {
        helpers.push(Arc::new(
            SwapRateHelper::new(
                quote(q),
                Arc::clone(&index),
                SwapRateHelperTerms::tenor(
                    years(n),
                    calendar.clone(),
                    fixed_frequency,
                    ModifiedFollowing,
                    DayCounter::new(Thirty360::new(Thirty360Convention::BondBasis)),
                ),
                today,
            )
            .unwrap(),
        ));
    }
    Arc::new(
        PiecewiseYieldCurve::from_reference_date(
            today,
            helpers,
            a365(),
            Vec::new(),
            Vec::new(),
            LogLinear,
            YieldBootstrapTrait::Discount,
            YieldBootstrapSolver::default(),
        )
        .unwrap(),
    )
}

/// The results against QuantLib's `[NPV, default leg, coupon leg, upfront,
/// accrual rebate]`.
fn assert_legs(what: &str, r: &CreditDefaultSwapResults, quantlib: &[Real]) {
    let calculated = [
        r.value,
        r.default_leg_npv,
        r.coupon_leg_npv,
        r.upfront_npv,
        r.accrual_rebate_npv,
    ];
    let names = [
        "NPV",
        "default leg",
        "coupon leg",
        "upfront",
        "accrual rebate",
    ];
    for ((name, c), &q) in names.iter().zip(calculated).zip(quantlib) {
        assert_close(&format!("{what} {name}"), c, q, 1e-10 * q.abs().max(1.0));
    }
}

/// C++ `testIsdaEngine`: Markit's upfronts on a grid of maturities, quoted
/// spreads and recoveries, the implied ISDA hazard rate and QuantLib's
/// values; a trade at the fair upfront is worth zero on either side.
#[test]
#[expect(clippy::too_many_lines, reason = "C++'s test case, check by check")]
fn test_isda_engine() {
    // QuantLib's implied hazard rate, NPV, default leg, coupon leg, upfront,
    // accrual rebate and fair upfront
    const QUANTLIB: [[Real; 7]; 20] = [
        [
            0.0012649183169094135,
            -97794.109271749941,
            10866.012141309175,
            -126159.37267423056,
            0.0,
            17499.251261171456,
            -0.0097798293579160703,
        ],
        [
            0.0016865588346678929,
            -97771.935532774572,
            10863.548392534132,
            -126134.73518648015,
            0.0,
            17499.251261171456,
            -0.0097776118891439636,
        ],
        [
            0.12651589995346776,
            914932.45055168367,
            1016591.6117244038,
            -119158.4124338916,
            0.0,
            17499.251261171456,
            0.091497159768090947,
        ],
        [
            0.16869869420964878,
            894947.33781192568,
            994385.93090279563,
            -116937.84435204134,
            0.0,
            17499.251261171456,
            0.089498562984000107,
        ],
        [
            0.0012652836908812043,
            -186913.36195261468,
            20768.151328074771,
            -225180.7645418609,
            0.0,
            17499.251261171456,
            -0.018692135939715825,
        ],
        [
            0.0016870459003168554,
            -186831.82080106452,
            20759.091200124276,
            -225090.16326236023,
            0.0,
            17499.251261171456,
            -0.018683981475671445,
        ],
        [
            0.12655017531952317,
            1646553.2193351139,
            1829503.5770416886,
            -200449.60896774623,
            0.0,
            17499.251261171456,
            0.16466236702537754,
        ],
        [
            0.1687433585563359,
            1579736.0320256376,
            1755262.2578116069,
            -193025.47704714083,
            0.0,
            17499.251261171456,
            0.15798036240435523,
        ],
        [
            0.0012644981988056293,
            -274287.18435314269,
            30476.353817024283,
            -322262.78943133843,
            0.0,
            17499.251261171456,
            -0.027429892025325683,
        ],
        [
            0.0016859990841917112,
            -274110.74410764838,
            30456.749345302775,
            -322066.74471412261,
            0.0,
            17499.251261171456,
            -0.027412247245843024,
        ],
        [
            0.12648252049058298,
            2279633.3897721912,
            2532925.988655888,
            -270791.85014486819,
            0.0,
            17499.251261171456,
            0.22797309282329192,
        ],
        [
            0.16865778926236558,
            2147880.6235612505,
            2386534.0262174024,
            -256152.65391732345,
            0.0,
            17499.251261171456,
            0.21479725247286879,
        ],
        [
            0.0012626612334256089,
            -592394.8829469484,
            65821.653660782729,
            -675715.78786890255,
            0.0,
            17499.251261171456,
            -0.059242022969142279,
        ],
        [
            0.001683551427259801,
            -591545.91894758539,
            65727.324327519003,
            -674772.49453627586,
            0.0,
            17499.251261171456,
            -0.059157122936751648,
        ],
        [
            0.12633517795275007,
            3993379.3403504719,
            4437088.155944949,
            -461208.06685564853,
            0.0,
            17499.251261171456,
            0.39935502046989713,
        ],
        [
            0.16847719232510919,
            3545691.7076686975,
            3939657.4529651818,
            -411464.99655765557,
            0.0,
            17499.251261171456,
            0.35458434168483111,
        ],
        [
            0.0012620728705212973,
            -797467.02103638614,
            88607.446781831488,
            -903573.719079389,
            0.0,
            17499.251261171456,
            -0.079750114218326104,
        ],
        [
            0.0016827677048894731,
            -795881.92532212182,
            88431.325035800241,
            -901812.50161909347,
            0.0,
            17499.251261171456,
            -0.079591597864765454,
        ],
        [
            0.12629424849335513,
            4701833.5104822097,
            5224259.4560912643,
            -539925.19687022653,
            0.0,
            17499.251261171456,
            0.47020346873930541,
        ],
        [
            0.1684304316159615,
            4042168.0470155161,
            4491297.8300170936,
            -466629.03426274896,
            0.0,
            17499.251261171456,
            0.40423409988818465,
        ],
    ];
    const MARKIT: [Real; 20] = [
        -97798.29358,
        -97776.11889,
        914971.5977,
        894985.6298,
        -186921.3594,
        -186839.8148,
        1646623.672,
        1579803.626,
        -274298.9203,
        -274122.4725,
        2279730.93,
        2147972.527,
        -592420.2297,
        -591571.2294,
        3993550.206,
        3545843.418,
        -797501.1422,
        -795915.9787,
        4702034.688,
        4042340.999,
    ];
    let trade_date = date(21, Month::May, 2009);
    let discount = isda_curve(
        trade_date,
        &[
            (1, 0.003081),
            (2, 0.005525),
            (3, 0.007163),
            (6, 0.012413),
            (9, 0.014),
            (12, 0.015488),
        ],
        &[
            (2, 0.011907),
            (3, 0.01699),
            (4, 0.021198),
            (5, 0.02444),
            (6, 0.026937),
            (7, 0.028967),
            (8, 0.030504),
            (9, 0.031719),
            (10, 0.03279),
            (12, 0.034535),
            (15, 0.036217),
            (20, 0.036981),
            (25, 0.037246),
            (30, 0.037605),
        ],
        months(3),
        Frequency::Semiannual,
    );
    let term_dates = [2010, 2011, 2012, 2016, 2019].map(|y| date(20, Month::June, y));
    let cases = term_dates.iter().flat_map(|&t| {
        [0.001, 0.1]
            .into_iter()
            .flat_map(move |s| [0.2, 0.4].map(|r| (t, s, r)))
    });
    let nominal = 1e7;
    // C++'s tolerance with par coupons
    let tolerance = 1e-6;
    for (((term_date, spread, recovery), quantlib), markit) in cases.zip(QUANTLIB).zip(MARKIT) {
        let what = format!("{term_date} {spread} {recovery}");
        let quoted = MakeCreditDefaultSwap::from_term_date(term_date, spread, trade_date)
            .with_nominal(nominal)
            .build()
            .unwrap();
        let h = implied_hazard_rate(
            &quoted,
            0.0,
            &discount,
            &a365(),
            recovery,
            1e-10,
            CdsPricingModel::Isda,
            trade_date,
        )
        .unwrap();
        assert_close(&format!("{what} hazard rate"), h, quantlib[0], 1e-10);
        let probability: Arc<dyn DefaultProbabilityTermStructure> = Arc::new(
            FlatHazardRate::from_settlement_days(
                trade_date,
                0,
                Calendar::new(WeekendsOnly::new()),
                h,
                a365(),
            )
            .unwrap(),
        );
        let engine = IsdaCdsEngine::new(probability, recovery, Arc::clone(&discount), trade_date)
            .with_numerical_fix(NumericalFix::Taylor)
            .with_accrual_bias(AccrualBias::HalfDayBias)
            .with_forwards_in_coupon_period(ForwardsInCouponPeriod::Piecewise);
        let make = || {
            MakeCreditDefaultSwap::from_term_date(term_date, 0.01, trade_date).with_nominal(nominal)
        };
        let results = engine.calculate(&make().build().unwrap()).unwrap();
        let fair_upfront = results.fair_upfront().unwrap();
        // QL_CHECK_CLOSE: a relative tolerance in percent
        let upfront = nominal * fair_upfront;
        assert_close(
            &format!("{what} vs Markit"),
            upfront,
            markit,
            tolerance / 100.0 * markit.abs(),
        );
        assert_legs(&what, &results, &quantlib[1..6]);
        assert_close(
            &format!("{what} fair upfront vs QuantLib"),
            fair_upfront,
            quantlib[6],
            1e-12,
        );
        for side in [Buyer, Seller] {
            let swap = make()
                .with_upfront_rate(fair_upfront)
                .with_side(side)
                .build()
                .unwrap();
            let npv = engine.calculate(&swap).unwrap().value;
            assert!(
                npv.abs() <= tolerance,
                "{what} {side:?}: NPV {npv} at the fair upfront"
            );
        }
    }
}

fn reconcile_curve(today: Date) -> Arc<dyn YieldTermStructure> {
    isda_curve(
        today,
        &[
            (1, -0.0056),
            (3, -0.005440),
            (6, -0.005190),
            (12, -0.004930),
        ],
        &[
            (2, -0.004820),
            (3, -0.004420),
            (4, -0.003990),
            (5, -0.003520),
            (6, -0.002970),
            (7, -0.002370),
            (8, -0.001760),
            (9, -0.001140),
            (10, -0.000540),
            (12, 0.000570),
            (15, 0.001880),
            (20, 0.002940),
            (30, 0.002820),
        ],
        months(6),
        Frequency::Annual,
    )
}

/// The ISDA engine on the reconciliation's curves, on a trade made
/// `trade_date` (C++'s default: the value date).
/// `quantlib_spread` is QuantLib's conventional spread of the trade.
fn reconcile(
    trade_date: Option<Date>,
    quantlib_spread: Real,
) -> (CreditDefaultSwap, CreditDefaultSwapResults, Real) {
    let value_date = date(26, Month::July, 2021);
    let discount = reconcile_curve(value_date);
    let maturity = date(20, Month::June, 2026);
    let (nominal, recovery) = (1e6, 0.4);
    let quoted = MakeCreditDefaultSwap::from_term_date(maturity, 0.006713, value_date)
        .with_nominal(nominal)
        .build()
        .unwrap();
    let h = implied_hazard_rate(
        &quoted,
        0.0,
        &discount,
        &a365(),
        recovery,
        1e-10,
        CdsPricingModel::Isda,
        value_date,
    )
    .unwrap();
    assert_close("hazard rate vs QuantLib", h, 0.011349120546010207, 1e-10);
    let probability: Arc<dyn DefaultProbabilityTermStructure> = Arc::new(
        FlatHazardRate::from_settlement_days(
            value_date,
            0,
            Calendar::new(WeekendsOnly::new()),
            h,
            a365(),
        )
        .unwrap(),
    );
    let mut make =
        MakeCreditDefaultSwap::from_term_date(maturity, 0.01, value_date).with_nominal(nominal);
    if let Some(d) = trade_date {
        make = make.with_trade_date(d);
    }
    let swap = make.build().unwrap();
    let engine = IsdaCdsEngine::new(probability, recovery, Arc::clone(&discount), value_date);
    let results = engine.calculate(&swap).unwrap();
    let spread = conventional_spread(
        &swap,
        recovery,
        &discount,
        &a365(),
        CdsPricingModel::Isda,
        value_date,
    )
    .unwrap();
    assert_close(
        "conventional spread vs QuantLib",
        spread,
        quantlib_spread,
        1e-12,
    );
    (swap, results, nominal)
}

/// C++ `testIsdaCalculatorReconcileSingleQuote`: Markit's value and accrual
/// on a 2021 trade, and QuantLib's values.
#[test]
fn test_isda_calculator_reconcile_single_quote() {
    let (swap, results, nominal) = reconcile(None, 0.010000000000195111);
    let (markit_value, expected_accrual, tolerance) = (-16070.7, 1000.0, 1e-3 / 100.0);
    let npv = results.value;
    let upfront = nominal * results.fair_upfront().unwrap();
    let df = upfront / npv;
    let derived_accrual = df * (npv - results.default_leg_npv - results.coupon_leg_npv);
    let rebate = swap.accrual_rebate().unwrap();
    assert_close("NPV", npv, markit_value, tolerance * markit_value.abs());
    assert_close(
        "upfront",
        upfront,
        df * markit_value,
        tolerance * (df * markit_value).abs(),
    );
    assert_close(
        "derived accrual",
        derived_accrual,
        expected_accrual,
        tolerance * expected_accrual,
    );
    assert_close(
        "accrual",
        rebate.fixed_amount(),
        expected_accrual,
        tolerance * expected_accrual,
    );
    assert_eq!(
        rebate.date(),
        Calendar::new(WeekendsOnly::new())
            .advance(
                date(26, Month::July, 2021),
                3,
                TimeUnit::Days,
                Following,
                false
            )
            .unwrap()
    );
    assert_legs(
        "vs QuantLib",
        &results,
        &[
            -16070.725360070652,
            32821.046347725074,
            -49891.818387533625,
            0.0,
            1000.0466797378999,
        ],
    );
    assert_close(
        "fair upfront vs QuantLib",
        results.fair_upfront().unwrap(),
        -0.016069975217837654,
        1e-12,
    );
    assert_close(
        "accrual vs QuantLib",
        rebate.fixed_amount(),
        999.99999999988984,
        1e-9,
    );
}

/// C++ `testIsdaCalculatorReconcileSingleWithIssueDateInThePast`: a trade
/// made in 2019 has no accrual rebate (or upfront) left to pay.
#[test]
fn test_isda_calculator_reconcile_single_with_issue_date_in_the_past() {
    let (_, results, _) = reconcile(Some(date(20, Month::July, 2019)), 0.0099999999237689145);
    let (markit_value, tolerance) = (-17070.77, 1e-3 / 100.0);
    assert_close(
        "NPV",
        results.value,
        markit_value,
        tolerance * markit_value.abs(),
    );
    let accrual = results.value - results.default_leg_npv - results.coupon_leg_npv;
    assert!(accrual.abs() <= 1e-12, "accrual {accrual}");
    assert_legs(
        "vs QuantLib",
        &results,
        &[
            -17070.772039808551,
            32821.046347725074,
            -49891.818387533625,
            0.0,
            0.0,
        ],
    );
    let error = results.fair_upfront().unwrap_err().to_string();
    assert!(error.contains("fair upfront not available"), "{error}");
}

/// QuantLib's NPV, default leg, coupon leg, upfront and accrual rebate of
/// the ISDA engine's variants (default, no fix, no bias, flat forwards) on
/// flat curves at 2% and at 0.001%.
const ISDA_VARIANTS: [[[Real; 5]; 4]; 2] = [
    [
        [
            0.0086819932497585756,
            0.055213790726992153,
            -0.048281318090851066,
            0.0,
            0.0017495206136174898,
        ],
        [
            0.0086819932497585756,
            0.055213790726992153,
            -0.048281318090851066,
            0.0,
            0.0017495206136174898,
        ],
        [
            0.008683270725762535,
            0.055213790726992153,
            -0.048280040614847107,
            0.0,
            0.0017495206136174898,
        ],
        [
            0.0086819932497585756,
            0.055213790726992153,
            -0.048281318090851066,
            0.0,
            0.0017495206136174898,
        ],
    ],
    [
        [
            -0.051522360377971407,
            3.0508037701970635e-05,
            -0.053302868175947288,
            0.0,
            0.0017499997602739073,
        ],
        [
            -0.051522360377982121,
            3.0508037701970635e-05,
            -0.053302868175958001,
            0.0,
            0.0017499997602739073,
        ],
        [
            -0.051522359672147307,
            3.0508037701970635e-05,
            -0.053302867470123187,
            0.0,
            0.0017499997602739073,
        ],
        [
            -0.051522360377971407,
            3.0508037701970635e-05,
            -0.053302868175947288,
            0.0,
            0.0017499997602739073,
        ],
    ],
];

/// As [`ISDA_TAYLOR_VARIANTS`], on a log-linear survival curve with
/// monthly nodes (hazard rates alternating between 1.95% and 2.05%) and a
/// -1.9% interest rate.
const ISDA_NODE_VARIANTS: [[Real; 4]; 4] = [
    [
        0.009348199458463869,
        0.060898568269365676,
        -0.053300824349633645,
        0.0017504555387318392,
    ],
    [
        0.0093481994587310095,
        0.060898568269357044,
        -0.053300824349357873,
        0.0017504555387318392,
    ],
    [
        0.0093496083714849666,
        0.060898568269365676,
        -0.053299415436612547,
        0.0017504555387318392,
    ],
    [
        0.0093482084641436959,
        0.060898568269365676,
        -0.053300815343953818,
        0.0017504555387318392,
    ],
];

/// QuantLib 1.44's NPV, default leg, coupon leg and accrual rebate for the
/// ISDA engine's variants (default, no numerical fix, no accrual bias, flat
/// forwards) with a 2% hazard rate and a -1.999% interest rate.
const ISDA_TAYLOR_VARIANTS: [[Real; 4]; 4] = [
    [
        0.0093292919000853673,
        0.061017626716781445,
        -0.053438814094643454,
        0.0017504792779473766,
    ],
    [
        0.0093292919475973825,
        0.061017626716822308,
        -0.053438814047172302,
        0.0017504792779473766,
    ],
    [
        0.0093307035841519344,
        0.061017626716781445,
        -0.053437402410576887,
        0.0017504792779473766,
    ],
    [
        0.0093292919000853673,
        0.061017626716781445,
        -0.053438814094643454,
        0.0017504792779473766,
    ],
];

/// The ISDA engine's requirements on the curves and the swap.
#[test]
fn test_isda_engine_errors() {
    let today = date(21, Month::May, 2009);
    let flat_a365: Arc<dyn DefaultProbabilityTermStructure> =
        Arc::new(FlatHazardRate::new(today, 0.01, a365()));
    let discount_a365: Arc<dyn YieldTermStructure> =
        Arc::new(FlatForward::continuous(today, 0.02, a365()).unwrap());
    let swap = MakeCreditDefaultSwap::from_term_date(date(20, Month::June, 2014), 0.01, today)
        .build()
        .unwrap();
    let error = |engine: IsdaCdsEngine, swap: &CreditDefaultSwap| {
        engine.calculate(swap).unwrap_err().to_string()
    };
    let engine =
        |p: &Arc<dyn DefaultProbabilityTermStructure>, d: &Arc<dyn YieldTermStructure>, eval| {
            IsdaCdsEngine::new(Arc::clone(p), 0.4, Arc::clone(d), eval)
        };

    let discount_a360 = flat_forward(today, 0.02);
    assert!(
        error(engine(&flat_a365, &discount_a360, today), &swap)
            .contains("should be Act/365(Fixed)")
    );
    let hazard_a360 = flat_hazard(today, target(), 0.01);
    assert!(
        error(engine(&hazard_a360, &discount_a365, today), &swap)
            .contains("should be Act/365(Fixed)")
    );
    assert!(
        error(engine(&flat_a365, &discount_a365, today + 1), &swap)
            .contains("should be evaluation date")
    );
    let later: Arc<dyn DefaultProbabilityTermStructure> =
        Arc::new(FlatHazardRate::new(today + 1, 0.01, a365()));
    assert!(
        error(engine(&later, &discount_a365, today), &swap).contains("should be evaluation date")
    );
    let no_accrual =
        MakeCreditDefaultSwap::from_term_date(date(20, Month::June, 2014), 0.01, today)
            .settle_accrual(false)
            .build()
            .unwrap();
    assert!(
        error(engine(&flat_a365, &discount_a365, today), &no_accrual)
            .contains("non accrual paying")
    );
    let at_end = MakeCreditDefaultSwap::from_term_date(date(20, Month::June, 2014), 0.01, today)
        .pay_at_default_time(false)
        .build()
        .unwrap();
    assert!(
        error(engine(&flat_a365, &discount_a365, today), &at_end).contains("end period payment")
    );
    let a365_coupons =
        MakeCreditDefaultSwap::from_term_date(date(20, Month::June, 2014), 0.01, today)
            .with_day_counter(DayCounter::new(Thirty360::new(
                Thirty360Convention::BondBasis,
            )))
            .build()
            .unwrap();
    assert!(
        error(engine(&flat_a365, &discount_a365, today), &a365_coupons)
            .contains("coupon day counter")
    );
    let linear: Arc<dyn DefaultProbabilityTermStructure> = Arc::new(
        rustingale_termstructures::credit::InterpolatedSurvivalProbabilityCurve::with_interpolator(
            vec![today, today + years(10)],
            vec![1.0, 0.9],
            a365(),
            target(),
            &rustingale_math::interpolations::Linear,
        )
        .unwrap(),
    );
    assert!(
        error(engine(&linear, &discount_a365, today), &swap).contains("Credit curve must be flat")
    );
}

/// `base`, then without the numerical fix, without the accrual bias, and
/// with flat forwards in coupon periods.
fn isda_variants(base: IsdaCdsEngine) -> [IsdaCdsEngine; 4] {
    [
        base.clone(),
        base.clone().with_numerical_fix(NumericalFix::None),
        base.clone().with_accrual_bias(AccrualBias::NoBias),
        base.with_forwards_in_coupon_period(ForwardsInCouponPeriod::Flat),
    ]
}

/// The ISDA engine's variants (no numerical fix, no accrual bias, flat
/// forwards) against QuantLib, on flat curves and on a survival curve with
/// nodes; near-zero exponents take the Taylor expansions.
#[test]
fn test_isda_engine_variants() {
    let today = date(21, Month::May, 2009);
    let swap = MakeCreditDefaultSwap::from_term_date(date(20, Month::June, 2014), 0.01, today)
        .build()
        .unwrap();
    let engine =
        |p: &Arc<dyn DefaultProbabilityTermStructure>, d: &Arc<dyn YieldTermStructure>, eval| {
            IsdaCdsEngine::new(Arc::clone(p), 0.4, Arc::clone(d), eval)
        };

    // the variants on flat curves, the second with rates small enough for
    // the Taylor expansion
    for (rate, quantlib) in [0.02, 1e-5].into_iter().zip(ISDA_VARIANTS) {
        let probability: Arc<dyn DefaultProbabilityTermStructure> =
            Arc::new(FlatHazardRate::new(today, rate, a365()));
        let discount: Arc<dyn YieldTermStructure> =
            Arc::new(FlatForward::continuous(today, rate, a365()).unwrap());
        let base = engine(&probability, &discount, today);
        let variants = isda_variants(base);
        for (i, (e, q)) in variants.into_iter().zip(quantlib).enumerate() {
            let r = e.calculate(&swap).unwrap();
            let calculated = [
                r.value,
                r.default_leg_npv,
                r.coupon_leg_npv,
                r.upfront_npv,
                r.accrual_rebate_npv,
            ];
            // tight enough to tell the Taylor expansion from the formula
            for (c, q) in calculated.into_iter().zip(q) {
                assert_close(&format!("rate {rate} variant {i}"), c, q, 1e-15);
            }
        }
    }
    // a 2% hazard rate against a -1.999% interest rate: the exponent in
    // each period, fhat + hhat, is about 5e-5, so the Taylor expansions
    // price both legs, at a size where their terms show
    let probability: Arc<dyn DefaultProbabilityTermStructure> =
        Arc::new(FlatHazardRate::new(today, 0.02, a365()));
    let discount: Arc<dyn YieldTermStructure> =
        Arc::new(FlatForward::continuous(today, -0.01999, a365()).unwrap());
    let base = engine(&probability, &discount, today);
    let variants = isda_variants(base);
    for (i, (e, q)) in variants.into_iter().zip(ISDA_TAYLOR_VARIANTS).enumerate() {
        let r = e.calculate(&swap).unwrap();
        let calculated = [
            r.value,
            r.default_leg_npv,
            r.coupon_leg_npv,
            r.accrual_rebate_npv,
        ];
        for (c, q) in calculated.into_iter().zip(q) {
            assert!(
                ((c - q) / q).abs() <= 1e-14,
                "near-zero exponent, variant {i}: {c} vs QuantLib {q}"
            );
        }
        assert_eq!(r.upfront_npv, 0.0);
    }

    // the same, on a survival curve with monthly nodes and hazard rates
    // alternating around 2%: the protection leg runs over many pieces, some
    // past the Taylor threshold, and the accrual on default splits each
    // coupon period at the nodes
    let mut dates = vec![today];
    let mut probabilities = vec![1.0];
    let mut survival: Real = 1.0;
    for i in 1..=72 {
        let d = today + months(i);
        let h = if i % 2 == 0 { 0.0195 } else { 0.0205 };
        survival *= (-h * a365().year_fraction(*dates.last().unwrap(), d)).exp();
        dates.push(d);
        probabilities.push(survival);
    }
    let probability: Arc<dyn DefaultProbabilityTermStructure> = Arc::new(
        rustingale_termstructures::credit::InterpolatedSurvivalProbabilityCurve::with_interpolator(
            dates,
            probabilities,
            a365(),
            target(),
            &LogLinear,
        )
        .unwrap(),
    );
    let discount: Arc<dyn YieldTermStructure> =
        Arc::new(FlatForward::continuous(today, -0.019, a365()).unwrap());
    let base = engine(&probability, &discount, today);
    let variants = isda_variants(base);
    for (i, (e, q)) in variants.into_iter().zip(ISDA_NODE_VARIANTS).enumerate() {
        let r = e.calculate(&swap).unwrap();
        let calculated = [
            r.value,
            r.default_leg_npv,
            r.coupon_leg_npv,
            r.accrual_rebate_npv,
        ];
        for (c, q) in calculated.into_iter().zip(q) {
            assert!(
                ((c - q) / q).abs() <= 1e-14,
                "monthly survival nodes, variant {i}: {c} vs QuantLib {q}"
            );
        }
    }
}
