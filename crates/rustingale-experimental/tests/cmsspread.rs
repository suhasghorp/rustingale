//! Port of QuantLib `test-suite/cmsspread.cpp`.

use std::sync::Arc;

use rustingale_cashflows::{
    CappedFlooredCoupon, CmsCoupon, CmsCouponPricer, Coupon, FixedRateCoupon, FloatingRateCoupon,
    FloatingRateCouponPricer, LinearTsrPricer, LinearTsrSettings, downcast_cashflow,
    set_coupon_pricer,
};
use rustingale_core::{QL_EPSILON, Rate, Real, SimpleQuote, Spread};
use rustingale_experimental::{
    CmsSpreadCoupon, CmsSpreadCouponPricer, CmsSpreadLeg, LognormalCmsSpreadPricer,
    SpreadVolatility, SwapSpreadIndex,
};
use rustingale_indexes::swap::{EuriborSwapIsdaFixA, EuriborSwapIsdaFixB, UsdLiborSwapIsdaFixAm};
use rustingale_indexes::{Index, InterestRateIndex, SwapIndex};
use rustingale_math::Matrix;
use rustingale_math::distributions::InverseCumulativeNormal;
use rustingale_math::randomnumbers::SobolRsg;
use rustingale_termstructures::volatility::swaption::{
    ConstantSwaptionVolatility, SwaptionVolatilityMatrix,
};
use rustingale_termstructures::yields::FlatForward;
use rustingale_termstructures::{SwaptionVolatilityStructure, VolatilityType, YieldTermStructure};
use rustingale_time::calendars::Target;
use rustingale_time::daycounters::{Actual360, Actual365Fixed};
use rustingale_time::{
    BusinessDayConvention, Calendar, Date, Frequency, MakeSchedule, Month, Period, TimeUnit,
};

const PRECEDING: BusinessDayConvention = BusinessDayConvention::Preceding;
const CORRELATION: Real = 0.6;

fn years(n: i32) -> Period {
    Period::new(n, TimeUnit::Years)
}

fn february_23(year: i32) -> Date {
    Date::new(23, Month::February, year).unwrap()
}

fn assert_close(actual: Real, expected: Real, tolerance: Real) {
    assert!(
        (actual - expected).abs() <= tolerance,
        "{actual} vs expected {expected} (tolerance {tolerance})"
    );
}

struct TestData {
    ref_date: Date,
    curve: Arc<dyn YieldTermStructure>,
    cms10y: Arc<SwapIndex>,
    cms2y: Arc<SwapIndex>,
    cms10y2y: Arc<SwapSpreadIndex>,
}

impl TestData {
    fn new() -> Self {
        let ref_date = february_23(2018);
        let curve: Arc<dyn YieldTermStructure> = Arc::new(
            FlatForward::continuous(ref_date, 0.02, Actual365Fixed::new().into()).unwrap(),
        );
        let swap_index = |n| {
            Arc::new(
                EuriborSwapIsdaFixA::with_curves(
                    years(n),
                    Some(Arc::clone(&curve)),
                    Some(Arc::clone(&curve)),
                )
                .unwrap()
                .into_swap_index(),
            )
        };
        let (cms10y, cms2y) = (swap_index(10), swap_index(2));
        let cms10y2y = Arc::new(
            SwapSpreadIndex::new("cms10y2y", Arc::clone(&cms10y), Arc::clone(&cms2y)).unwrap(),
        );
        Self {
            ref_date,
            curve,
            cms10y,
            cms2y,
            cms10y2y,
        }
    }

    fn vol(
        &self,
        vol: Real,
        kind: VolatilityType,
        shift: Real,
    ) -> Arc<dyn SwaptionVolatilityStructure> {
        Arc::new(ConstantSwaptionVolatility::new(
            self.ref_date,
            Target::new().into(),
            BusinessDayConvention::Following,
            vol,
            Actual365Fixed::new().into(),
            kind,
            shift,
        ))
    }

    fn lognormal(&self) -> Arc<dyn SwaptionVolatilityStructure> {
        self.vol(0.20, VolatilityType::ShiftedLognormal, 0.0)
    }

    fn shifted_lognormal(&self) -> Arc<dyn SwaptionVolatilityStructure> {
        self.vol(0.10, VolatilityType::ShiftedLognormal, 0.01)
    }

    fn normal(&self) -> Arc<dyn SwaptionVolatilityStructure> {
        self.vol(0.0075, VolatilityType::Normal, 0.01)
    }

    /// A surface with a shift of 3% for the 2-year rate and 1% for the 10-year one.
    fn different_shifts(&self) -> Arc<dyn SwaptionVolatilityStructure> {
        let vols = Matrix::from_elem(2, 2, 0.1);
        let shifts = Matrix::from_row_slice(2, 2, &[0.03, 0.01, 0.03, 0.01]);
        Arc::new(
            SwaptionVolatilityMatrix::new(
                self.ref_date,
                Target::new().into(),
                BusinessDayConvention::Following,
                &[years(1), years(20)],
                &[years(2), years(10)],
                &vols,
                Actual365Fixed::new().into(),
                true,
                VolatilityType::ShiftedLognormal,
                Some(&shifts),
            )
            .unwrap(),
        )
    }

    fn cms_pricer(&self, vol: &Arc<dyn SwaptionVolatilityStructure>) -> Arc<LinearTsrPricer> {
        Arc::new(
            LinearTsrPricer::new(
                Arc::clone(vol),
                Arc::new(SimpleQuote::new(0.01)),
                Some(Arc::clone(&self.curve)),
                LinearTsrSettings::default(),
                None,
            )
            .unwrap(),
        )
    }

    fn spread_pricer(
        &self,
        vol: &Arc<dyn SwaptionVolatilityStructure>,
    ) -> LognormalCmsSpreadPricer {
        LognormalCmsSpreadPricer::new(
            self.cms_pricer(vol) as Arc<dyn CmsCouponPricer>,
            Arc::new(SimpleQuote::new(CORRELATION)),
            Some(Arc::clone(&self.curve)),
        )
        .unwrap()
    }

    /// Coupon for the year to 23 February 2029, fixing two days before its start.
    fn spread_coupon(
        index: &Arc<SwapSpreadIndex>,
        gearing: Real,
        spread: Spread,
    ) -> CmsSpreadCoupon {
        let (start, end) = coupon_period();
        CmsSpreadCoupon::new(
            end,
            10_000.0,
            start,
            end,
            Some(2),
            Arc::clone(index),
            gearing,
            spread,
            None,
            None,
            Some(Actual360::new().into()),
            false,
            None,
            PRECEDING,
        )
        .unwrap()
    }
}

fn coupon_period() -> (Date, Date) {
    (february_23(2028), february_23(2029))
}

fn cms_coupon(index: &Arc<SwapIndex>, start: Date, end: Date) -> CmsCoupon {
    CmsCoupon::new(
        end,
        10_000.0,
        start,
        end,
        Some(2),
        Arc::clone(index),
        1.0,
        0.0,
        None,
        None,
        Some(Actual360::new().into()),
        false,
        None,
        PRECEDING,
    )
    .unwrap()
}

/// `testFixings`.
///
/// The setting `enforcesTodaysHistoricFixings` does not exist here: `fixing`
/// falls back to a forecast for today, and `past_fixing` never does.
#[test]
fn fixings_come_from_the_two_swap_indexes() {
    let d = TestData::new();
    let today = d.ref_date;
    let check = |date: Date| {
        let spread = d.cms10y2y.fixing(date, today, false).unwrap();
        let expected = d.cms10y.fixing(date, today, false).unwrap()
            - d.cms2y.fixing(date, today, false).unwrap();
        assert_close(spread, expected, 0.0);
    };

    assert!(d.cms10y2y.fixing(today - 1, today, false).is_err());
    assert_eq!(d.cms10y2y.past_fixing(today).unwrap(), None);
    check(today);
    d.cms10y.add_fixing(today, 0.05, false).unwrap();
    assert_eq!(d.cms10y2y.past_fixing(today).unwrap(), None);
    assert!(!d.cms10y2y.has_historical_fixing(today));
    check(today);
    d.cms2y.add_fixing(today, 0.04, false).unwrap();
    check(today);
    assert_close(d.cms10y2y.past_fixing(today).unwrap().unwrap(), 0.01, 1e-15);
    assert!(d.cms10y2y.has_historical_fixing(today));

    let future =
        Calendar::from(Target::new()).adjust(today + years(1), BusinessDayConvention::Following);
    check(future);
}

/// Payoffs of the four coupons of `testCouponPricing`.
const COLLARS: [(Option<Rate>, Option<Rate>); 4] = [
    (None, None),
    (Some(0.03), None),
    (None, Some(0.01)),
    (Some(0.03), Some(0.01)),
];

/// Monte Carlo expectation of `g1 * S1 + g2 * S2` within each collar.
fn mc_reference_values(
    coupons: [&CmsCoupon; 2],
    gearings: [Real; 2],
    vol: &Arc<dyn SwaptionVolatilityStructure>,
    collars: &[(Option<Rate>, Option<Rate>)],
    eval_date: Date,
) -> Vec<Real> {
    const SAMPLES: u32 = 1_000_000;
    let lognormal = vol.volatility_type() == VolatilityType::ShiftedLognormal;
    let marginals = coupons.map(|c| {
        let fixing_date = c.fixing_date().unwrap();
        let tenor = c.index().tenor();
        let atm = c.index_fixing(eval_date).unwrap();
        let adjusted = c.adjusted_fixing(eval_date).unwrap();
        let std_dev = vol
            .black_variance(fixing_date, tenor, atm, false)
            .unwrap()
            .sqrt();
        let shift = if lognormal {
            vol.shift(fixing_date, tenor, false).unwrap()
        } else {
            0.0
        };
        (adjusted, std_dev, shift)
    });
    let rate = |i: usize, z: Real| {
        let (adjusted, std_dev, shift) = marginals[i];
        if lognormal {
            (adjusted + shift) * (std_dev * z - 0.5 * std_dev * std_dev).exp() - shift
        } else {
            adjusted + std_dev * z
        }
    };

    let inverse = InverseCumulativeNormal::default();
    let mut sobol = SobolRsg::with_seed(2, 42).unwrap();
    let mut sums = vec![0.0; collars.len()];
    for _ in 0..SAMPLES {
        let u = &sobol.next_sequence().value;
        let (z1, w) = (inverse.value(u[0]), inverse.value(u[1]));
        let z2 = CORRELATION * z1 + (1.0 - CORRELATION * CORRELATION).sqrt() * w;
        let spread = gearings[0] * rate(0, z1) + gearings[1] * rate(1, z2);
        for (sum, (cap, floor)) in sums.iter_mut().zip(collars) {
            *sum += spread
                .max(floor.unwrap_or(Real::NEG_INFINITY))
                .min(cap.unwrap_or(Real::INFINITY));
        }
    }
    sums.iter().map(|s| s / Real::from(SAMPLES)).collect()
}

/// `testCouponPricing`, first part: a coupon fixing today.
#[test]
fn a_coupon_fixing_today_pays_the_difference_of_the_cms_rates() {
    let d = TestData::new();
    let vol = d.lognormal();
    let value_date = d.cms10y2y.value_date(d.ref_date).unwrap();
    let pay_date = value_date + years(1);
    let cms_pricer = d.cms_pricer(&vol);
    let [cpn1a, cpn1b] = [&d.cms10y, &d.cms2y].map(|index| {
        cms_coupon(index, value_date, pay_date)
            .with_pricer(Arc::clone(&cms_pricer) as Arc<dyn FloatingRateCouponPricer>)
            .unwrap()
    });
    let cpn1 = CmsSpreadCoupon::new(
        pay_date,
        10_000.0,
        value_date,
        pay_date,
        None,
        Arc::clone(&d.cms10y2y),
        1.0,
        0.0,
        None,
        None,
        Some(Actual360::new().into()),
        false,
        None,
        PRECEDING,
    )
    .unwrap();
    assert_eq!(cpn1.fixing_date().unwrap(), d.ref_date);
    cpn1.set_pricer(Some(Arc::new(
        d.spread_pricer(&vol).with_integration_points(32).unwrap(),
    )))
    .unwrap();

    let check = || {
        let expected = cpn1a.rate(d.ref_date).unwrap() - cpn1b.rate(d.ref_date).unwrap();
        assert_close(
            cpn1.rate(d.ref_date).unwrap(),
            expected,
            100.0 * QL_EPSILON * expected.abs(),
        );
    };
    check();
    d.cms10y.add_fixing(d.ref_date, 0.05, false).unwrap();
    check();
    d.cms2y.add_fixing(d.ref_date, 0.03, false).unwrap();
    check();
    assert_close(cpn1.rate(d.ref_date).unwrap(), 0.02, 1e-15);
}

/// Compares coupons with the Monte Carlo simulation.
fn check_against_monte_carlo(
    d: &TestData,
    vol: &Arc<dyn SwaptionVolatilityStructure>,
    index: &Arc<SwapSpreadIndex>,
    collars: &[(Option<Rate>, Option<Rate>)],
    tolerance: Real,
) {
    let (start, end) = coupon_period();
    let cms_pricer = d.cms_pricer(vol);
    let [cpn2a, cpn2b] = [&d.cms10y, &d.cms2y].map(|swap_index| {
        cms_coupon(swap_index, start, end)
            .with_pricer(Arc::clone(&cms_pricer) as Arc<dyn FloatingRateCouponPricer>)
            .unwrap()
    });
    let pricer: Arc<dyn FloatingRateCouponPricer> =
        Arc::new(d.spread_pricer(vol).with_integration_points(32).unwrap());
    let references = mc_reference_values(
        [&cpn2a, &cpn2b],
        [index.gearing1(), index.gearing2()],
        vol,
        collars,
        d.ref_date,
    );
    for (&(cap, floor), reference) in collars.iter().zip(references) {
        let coupon = TestData::spread_coupon(index, 1.0, 0.0)
            .capped_floored(cap, floor)
            .unwrap();
        coupon.set_pricer(Some(Arc::clone(&pricer))).unwrap();
        assert_close(coupon.rate(d.ref_date).unwrap(), reference, tolerance);
    }
}

/// `testCouponPricing`, lognormal volatilities.
#[test]
fn lognormal_coupons_match_monte_carlo() {
    let d = TestData::new();
    check_against_monte_carlo(&d, &d.lognormal(), &d.cms10y2y, &COLLARS, 1e-6);
}

/// `testCouponPricing`, shifted lognormal volatilities.
#[test]
fn shifted_lognormal_coupons_match_monte_carlo() {
    let d = TestData::new();
    check_against_monte_carlo(&d, &d.shifted_lognormal(), &d.cms10y2y, &COLLARS, 1e-6);
}

/// `testCouponPricing`, normal volatilities.
#[test]
fn normal_coupons_match_monte_carlo() {
    let d = TestData::new();
    check_against_monte_carlo(&d, &d.normal(), &d.cms10y2y, &COLLARS, 1e-6);
}

/// Not in QuantLib's suite. C++ 1.44 fails on these: with different shifts it
/// gives NaN for a cap at 1% (the shifted strike is negative) and 4.06% for a
/// floor at -0.4% on a spread of about 0.02%; with gearings 1.5 and -0.5 it
/// gives NaN for the floor at zero and below.
#[test]
fn strikes_whose_sign_changes_with_the_shifts_match_monte_carlo() {
    let d = TestData::new();
    let collars = [
        (Some(0.03), None),
        (Some(0.01), None),
        (None, Some(0.005)),
        (Some(0.002), Some(-0.004)),
        (None, Some(-0.03)),
    ];
    check_against_monte_carlo(&d, &d.different_shifts(), &d.cms10y2y, &collars, 2e-6);

    let geared = Arc::new(
        SwapSpreadIndex::with_gearings(
            "geared",
            Arc::clone(&d.cms10y),
            Arc::clone(&d.cms2y),
            1.5,
            -0.5,
        )
        .unwrap(),
    );
    check_against_monte_carlo(&d, &d.shifted_lognormal(), &geared, &collars, 2e-6);
}

/// Cap, floor and rate of a coupon.
type Quoted = (Option<Rate>, Option<Rate>, Rate);

/// Not in QuantLib's suite: rates and prices from C++ 1.44, with the default
/// 16 integration points and, for the CMS pricer, no coupon discount curve.
#[test]
fn rates_and_prices_match_cpp() {
    let d = TestData::new();
    let collars = [
        (Some(0.01), None),
        (None, Some(0.005)),
        (None, Some(0.0)),
        (Some(0.002), Some(-0.004)),
        (Some(-0.002), None),
    ];
    let cases: [(_, [Rate; 5], [Real; 3]); 3] = [
        (
            d.lognormal(),
            [
                -0.001_024_790_629_735_795,
                0.007_944_101_520_150_919,
                0.004_995_113_998_258_996,
                -0.000_576_614_978_583_254_4,
                -0.005_390_871_718_353_546,
            ],
            [
                0.000_612_536_818_471_123_2,
                0.002_401_680_264_041_503,
                0.005_867_943_459_094_736,
            ],
        ),
        (
            d.shifted_lognormal(),
            [
                -0.000_310_041_599_313_179,
                0.006_635_107_341_775_015,
                0.003_604_090_121_287_046,
                -0.000_611_449_461_675_811_3,
                -0.004_384_029_810_361_705,
            ],
            [
                0.000_287_922_528_553_398_4,
                0.001_333_855_169_548_928,
                0.005_124_732_654_519_91,
            ],
        ),
        (
            d.normal(),
            [
                -0.002_979_514_386_620_505,
                0.012_101_126_089_452_74,
                0.009_565_564_399_065_505,
                -0.000_650_266_441_020_572_5,
                -0.008_561_569_633_764_015,
            ],
            [
                0.001_730_158_073_626_913,
                0.005_792_814_637_939_399,
                0.008_141_456_577_836_699,
            ],
        ),
    ];
    for (vol, rates, prices) in cases {
        let quoted: Vec<Quoted> = collars
            .iter()
            .zip(rates)
            .map(|(&(cap, floor), rate)| (cap, floor, rate))
            .collect();
        check_rates(&d, &vol, &d.cms10y2y, (1.0, 0.0), &quoted);
        check_prices(&d, &vol, (1.0, 0.0), prices);
    }

    let reversed = [
        (Some(0.01), None, 0.009_337_008_357_047_68),
        (None, Some(0.005), 0.019_900_278_458_510_29),
        (Some(0.002), Some(-0.004), 0.001_902_591_772_662_895),
    ];
    let vol = d.shifted_lognormal();
    check_rates(&d, &vol, &d.cms10y2y, (-1.0, 0.02), &reversed);
    check_prices(
        &d,
        &vol,
        (-1.0, 0.02),
        [
            0.016_027_277_525_543_46,
            -0.001_333_855_169_548_928,
            -0.005_124_732_654_519_91,
        ],
    );
}

fn check_rates(
    d: &TestData,
    vol: &Arc<dyn SwaptionVolatilityStructure>,
    index: &Arc<SwapSpreadIndex>,
    (gearing, spread): (Real, Spread),
    quoted: &[Quoted],
) {
    let pricer: Arc<dyn FloatingRateCouponPricer> = Arc::new(d.spread_pricer(vol));
    for &(cap, floor, expected) in quoted {
        let coupon = TestData::spread_coupon(index, gearing, spread)
            .capped_floored(cap, floor)
            .unwrap();
        coupon.set_pricer(Some(Arc::clone(&pricer))).unwrap();
        assert_close(coupon.rate(d.ref_date).unwrap(), expected, 1e-11);
    }
}

/// Swaplet, caplet and floorlet prices, the options struck at 0.5%.
fn check_prices(
    d: &TestData,
    vol: &Arc<dyn SwaptionVolatilityStructure>,
    (gearing, spread): (Real, Spread),
    [swaplet, caplet, floorlet]: [Real; 3],
) {
    // the curve of the first index is the one given explicitly elsewhere
    let pricer = LognormalCmsSpreadPricer::new(
        d.cms_pricer(vol) as Arc<dyn CmsCouponPricer>,
        Arc::new(SimpleQuote::new(CORRELATION)),
        None,
    )
    .unwrap();
    let coupon = TestData::spread_coupon(&d.cms10y2y, gearing, spread);
    let today = d.ref_date;
    assert_close(
        pricer.swaplet_price(&coupon, today).unwrap(),
        swaplet,
        1e-11,
    );
    assert_close(
        pricer.caplet_price(&coupon, 0.005, today).unwrap(),
        caplet,
        1e-11,
    );
    assert_close(
        pricer.floorlet_price(&coupon, 0.005, today).unwrap(),
        floorlet,
        1e-11,
    );
}

/// Not in QuantLib's suite.
#[test]
fn zero_volatility_leaves_the_intrinsic_value() {
    let d = TestData::new();
    let vol = d.vol(1e-300, VolatilityType::ShiftedLognormal, 0.01);
    let pricer = d.spread_pricer(&vol).with_integration_points(64).unwrap();
    let coupon = TestData::spread_coupon(&d.cms10y2y, 1.0, 0.0);
    let forward = coupon.index_fixing(d.ref_date).unwrap();
    for strike in [-0.01, 0.0, 0.01] {
        let caplet = pricer.caplet_rate(&coupon, strike, d.ref_date).unwrap();
        assert_close(caplet, (forward - strike).max(0.0), 1e-9);
    }
}

/// Not in QuantLib's suite.
#[test]
fn explicit_volatility_types_need_a_convertible_smile() {
    let d = TestData::new();
    let coupon = TestData::spread_coupon(&d.cms10y2y, 1.0, 0.0);
    let vol = d.shifted_lognormal();
    let inherited = d.spread_pricer(&vol);
    let same = inherited
        .clone()
        .with_volatility(SpreadVolatility::ShiftedLognormal {
            shift1: 0.01,
            shift2: 0.01,
        });
    assert_close(
        same.caplet_rate(&coupon, 0.01, d.ref_date).unwrap(),
        inherited.caplet_rate(&coupon, 0.01, d.ref_date).unwrap(),
        1e-15,
    );
    // the flat smile section has no at-the-money level
    let normal = inherited.with_volatility(SpreadVolatility::Normal);
    assert!(normal.caplet_rate(&coupon, 0.01, d.ref_date).is_err());
}

/// Not in QuantLib's suite.
#[test]
fn legs_mix_plain_capped_and_fixed_coupons() {
    let d = TestData::new();
    let schedule = MakeSchedule::new()
        .from(february_23(2026))
        .to(february_23(2029))
        .with_frequency(Frequency::Annual)
        .unwrap()
        .with_calendar(Target::new())
        .build()
        .unwrap();
    let leg = CmsSpreadLeg::new(schedule.clone(), Arc::clone(&d.cms10y2y))
        .with_notionals([100.0, 200.0, 300.0])
        .with_payment_day_counter(Actual360::new().into())
        .with_gearings([1.0, 0.0, 2.0])
        .with_spreads([0.001, 0.002, 0.003])
        .with_floors([0.0])
        .build()
        .unwrap();
    assert_eq!(leg.len(), 3);
    assert!(downcast_cashflow::<CappedFlooredCoupon>(&*leg[0]).is_some());
    let fixed = downcast_cashflow::<FixedRateCoupon>(&*leg[1]).unwrap();
    assert_close(fixed.rate(d.ref_date).unwrap(), 0.002, 0.0);

    let pricer: Arc<dyn FloatingRateCouponPricer> = Arc::new(d.spread_pricer(&d.normal()));
    set_coupon_pricer(&leg, pricer).unwrap();
    for cash_flow in &leg {
        assert!(cash_flow.amount(d.ref_date).unwrap() > 0.0);
    }

    let plain = CmsSpreadLeg::new(schedule.clone(), Arc::clone(&d.cms10y2y))
        .with_notionals([100.0])
        .with_fixing_days([3])
        .build()
        .unwrap();
    let coupon = downcast_cashflow::<CmsSpreadCoupon>(&*plain[0]).unwrap();
    assert_eq!(coupon.fixing_days(), 3);
    assert_eq!(coupon.day_counter(), d.cms10y2y.day_counter());

    let without_notional = CmsSpreadLeg::new(schedule.clone(), Arc::clone(&d.cms10y2y));
    assert!(without_notional.build().is_err());
    let crossed = CmsSpreadLeg::new(schedule, Arc::clone(&d.cms10y2y))
        .with_notionals([100.0])
        .with_caps([0.01])
        .with_floors([0.02]);
    assert!(crossed.build().is_err());
}

/// Not in QuantLib's suite.
#[test]
fn the_index_describes_itself_and_rejects_mismatches() {
    let d = TestData::new();
    let index = &d.cms10y2y;
    assert_eq!(
        index.name(),
        "EuriborSwapIsdaFixA10Y 30/360 (Bond Basis)(1.0000) + \
         EuriborSwapIsdaFixA2Y 30/360 (Bond Basis)(-1.0000)"
    );
    assert_eq!(index.family_name(), "cms10y2y");
    assert_eq!(index.tenor(), years(10));
    assert!(index.maturity_date(d.ref_date).is_err());
    assert!(!index.allows_native_fixings());
    assert!(index.add_fixing(d.ref_date, 0.01, false).is_err());

    let same_family = EuriborSwapIsdaFixB::new(years(2))
        .unwrap()
        .into_swap_index();
    assert!(SwapSpreadIndex::new("ok", Arc::clone(&d.cms10y), Arc::new(same_family)).is_ok());
    let usd = UsdLiborSwapIsdaFixAm::new(years(2))
        .unwrap()
        .into_swap_index();
    assert!(SwapSpreadIndex::new("no", Arc::clone(&d.cms10y), Arc::new(usd)).is_err());
}

/// Not in QuantLib's suite.
#[test]
fn pricers_and_coupons_reject_bad_input() {
    let d = TestData::new();
    let vol = d.lognormal();
    let pricer = d.spread_pricer(&vol);
    assert_close(pricer.correlation().unwrap(), CORRELATION, 0.0);
    assert!(pricer.clone().with_integration_points(3).is_err());

    let coupon = TestData::spread_coupon(&d.cms10y2y, 1.0, 0.0);
    assert!(coupon.rate(d.ref_date).is_err(), "no pricer");
    assert!(coupon.set_pricer(Some(d.cms_pricer(&vol))).is_err());

    let (start, end) = coupon_period();
    let cms = cms_coupon(&d.cms10y, start, end);
    assert!(pricer.swaplet_rate(&cms, d.ref_date).is_err());

    let sum = SwapSpreadIndex::with_gearings(
        "sum",
        Arc::clone(&d.cms10y),
        Arc::clone(&d.cms2y),
        1.0,
        1.0,
    )
    .unwrap();
    let coupon = TestData::spread_coupon(&Arc::new(sum), 1.0, 0.0);
    assert!(pricer.swaplet_rate(&coupon, d.ref_date).is_err());
}
