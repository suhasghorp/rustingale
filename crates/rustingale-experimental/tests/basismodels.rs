//! Port of QuantLib `test-suite/basismodels.cpp`.
//!
//! C++ evaluates as of the day it runs; here the date is fixed at 8 February
//! 2018. As in C++, the indexes called 3M and 6M by the volatility tests are
//! both 6M Euribor, on curves 1% apart; the tests not in QuantLib's suite
//! use actual 3M and 6M indexes.

use std::sync::Arc;

use rustingale_cashflows::{IborLeg, Leg, SimpleCashFlow};
use rustingale_core::{Compounding, Quote, Rate, Real, Result, SimpleQuote, Time, Volatility};
use rustingale_engines::swap::DiscountingSwapEngine;
use rustingale_experimental::basismodels::{
    CorrelationStructure, IborLegCashFlows, SwapFixedLegConvention, SwaptionCashFlows,
    TenorOptionletVolatility, TenorSpreadCompounding, TenorSwaptionVolatility,
    TwoParameterCorrelation,
};
use rustingale_indexes::IborIndex;
use rustingale_indexes::ibor::Euribor;
use rustingale_instruments::{PricingEngine, SwapType, Swaption, VanillaSwap, VanillaSwapTerms};
use rustingale_math::interpolations::{Cubic, Extrapolator, Interpolator, Linear};
use rustingale_math::matrix::Matrix;
use rustingale_termstructures::yields::InterpolatedZeroCurve;
use rustingale_termstructures::{
    OptionletVolatilityStructure, SmileSection, StrippedOptionlet, StrippedOptionletAdapter,
    SwaptionVolatilityMatrix, SwaptionVolatilityStructure, TermStructure, VolatilityTermStructure,
    VolatilityType, YieldTermStructure,
};
use rustingale_time::calendars::{NullCalendar, Target};
use rustingale_time::daycounters::{Actual360, Actual365Fixed, Thirty360, Thirty360Convention};
use rustingale_time::{
    BusinessDayConvention, Calendar, Date, DateGenerationRule, DayCounter, Exercise, Frequency,
    Month, Period, Schedule, TimeUnit,
};

const TERMS: [i32; 10] = [0, 1, 2, 3, 5, 7, 10, 15, 20, 61];
const DISC_RATES: [Real; 10] = [
    -0.00147407,
    -0.001761684,
    -0.001736745,
    -0.00119244,
    0.000896055,
    0.003537077,
    0.007213824,
    0.011391278,
    0.013334611,
    0.013982809,
];
const PROJ_3M_RATES: [Real; 10] = [
    -0.000483439,
    -0.000578569,
    -0.000383832,
    0.000272656,
    0.002478699,
    0.005100113,
    0.008750643,
    0.012788095,
    0.014534052,
    0.014942896,
];
const PROJ_6M_RATES: [Real; 10] = [
    0.000233608,
    0.000218862,
    0.000504018,
    0.001240556,
    0.003554415,
    0.006153921,
    0.009688264,
    0.013521628,
    0.015136391,
    0.015377704,
];
const CAPLET_TERMS: [i32; 10] = [1, 2, 3, 5, 7, 10, 15, 20, 25, 30];
const CAPLET_STRIKES: [Rate; 8] = [
    -0.0050, 0.0000, 0.0050, 0.0100, 0.0150, 0.0200, 0.0300, 0.0500,
];
const CAPLET_VOLS: [[Volatility; 8]; 10] = [
    [
        0.003010094,
        0.002628065,
        0.00456118,
        0.006731268,
        0.008678572,
        0.010570881,
        0.014149552,
        0.021000638,
    ],
    [
        0.004173715,
        0.003727039,
        0.004180263,
        0.005726083,
        0.006905876,
        0.008263514,
        0.010555395,
        0.014976523,
    ],
    [
        0.005870143,
        0.005334526,
        0.005599775,
        0.006633987,
        0.007773317,
        0.009036581,
        0.011474391,
        0.016277549,
    ],
    [
        0.007458597,
        0.007207522,
        0.007263995,
        0.007308727,
        0.007813586,
        0.008274858,
        0.009743988,
        0.012555171,
    ],
    [
        0.007711531,
        0.007608826,
        0.007572816,
        0.007684107,
        0.007971932,
        0.008283118,
        0.009268828,
        0.011574083,
    ],
    [
        0.007619605,
        0.007639059,
        0.007719825,
        0.007823373,
        0.00800813,
        0.008113384,
        0.008616374,
        0.009785436,
    ],
    [
        0.007312199,
        0.007352993,
        0.007369116,
        0.007468333,
        0.007515657,
        0.00767695,
        0.008020447,
        0.009072769,
    ],
    [
        0.006905851,
        0.006966315,
        0.007056413,
        0.007116494,
        0.007259661,
        0.00733308,
        0.007667563,
        0.008419696,
    ],
    [
        0.006529553,
        0.006630731,
        0.006749022,
        0.006858027,
        0.007001959,
        0.007139097,
        0.007390404,
        0.008036255,
    ],
    [
        0.006225482,
        0.006404012,
        0.00651594,
        0.006642273,
        0.006640887,
        0.006885713,
        0.007093024,
        0.00767373,
    ],
];
const SWAPTION_TERMS: [i32; 5] = [1, 5, 10, 20, 30];
const SWAPTION_VOLS: [[Volatility; 5]; 5] = [
    [0.002616, 0.00468, 0.0056, 0.005852, 0.005823],
    [0.006213, 0.00643, 0.006622, 0.006124, 0.005958],
    [0.006658, 0.006723, 0.006602, 0.005802, 0.005464],
    [0.005728, 0.005814, 0.005663, 0.004689, 0.004276],
    [0.005041, 0.005059, 0.004746, 0.003927, 0.003608],
];

fn today() -> Date {
    Date::new(8, Month::February, 2018).unwrap()
}

fn years(n: i32) -> Period {
    Period::new(n, TimeUnit::Years)
}

fn months(n: i32) -> Period {
    Period::new(n, TimeUnit::Months)
}

fn target() -> Calendar {
    Calendar::new(Target::new())
}

fn act365() -> DayCounter {
    DayCounter::new(Actual365Fixed::new())
}

fn bond_basis() -> DayCounter {
    DayCounter::new(Thirty360::new(Thirty360Convention::BondBasis))
}

fn curve(rates: &[Real], spread: Real) -> Arc<dyn YieldTermStructure> {
    let dates = TERMS.iter().map(|&n| today() + years(n)).collect();
    Arc::new(
        InterpolatedZeroCurve::with_interpolator(
            dates,
            rates.iter().map(|r| r + spread).collect(),
            act365(),
            Calendar::new(NullCalendar::new()),
            &Cubic::default(),
            Compounding::Continuous,
            Frequency::Annual,
        )
        .unwrap(),
    )
}

fn discount_curve() -> Arc<dyn YieldTermStructure> {
    curve(&DISC_RATES, 0.0)
}

fn euribor(tenor: Period, forwarding: Arc<dyn YieldTermStructure>) -> Arc<IborIndex> {
    Arc::new(
        Euribor::with_forwarding(tenor, Some(forwarding))
            .unwrap()
            .into_ibor(),
    )
}

fn euribor_3m() -> Arc<IborIndex> {
    euribor(months(3), curve(&PROJ_3M_RATES, 0.0))
}

fn euribor_6m() -> Arc<IborIndex> {
    euribor(months(6), curve(&PROJ_6M_RATES, 0.0))
}

fn optionlet_vol() -> Arc<dyn OptionletVolatilityStructure> {
    let dates: Vec<_> = CAPLET_TERMS
        .iter()
        .map(|&n| {
            target()
                .advance_period(today(), years(n), BusinessDayConvention::Following, false)
                .unwrap()
        })
        .collect();
    let quotes = CAPLET_VOLS
        .iter()
        .map(|row| {
            row.iter()
                .map(|&v| Arc::new(SimpleQuote::new(v)) as Arc<dyn Quote>)
                .collect()
        })
        .collect();
    let stripped = StrippedOptionlet::new(
        today(),
        2,
        target(),
        BusinessDayConvention::Following,
        &dates,
        &CAPLET_STRIKES,
        quotes,
        act365(),
        VolatilityType::Normal,
        0.0,
        Vec::new(),
    )
    .unwrap();
    Arc::new(StrippedOptionletAdapter::new(Arc::new(stripped)).unwrap())
}

fn swaption_vol() -> Arc<dyn SwaptionVolatilityStructure> {
    let vols = Matrix::from_row_slice(5, 5, SWAPTION_VOLS.as_flattened());
    let terms = SWAPTION_TERMS.map(years);
    Arc::new(
        SwaptionVolatilityMatrix::new(
            today(),
            target(),
            BusinessDayConvention::Following,
            &terms,
            &terms,
            &vols,
            act365(),
            true,
            VolatilityType::Normal,
            None,
        )
        .unwrap(),
    )
}

/// Both swaps and swaptions start in five years and last ten.
fn swap_and_swaption() -> (VanillaSwap, Swaption) {
    let start = target()
        .advance_period(today(), years(5), BusinessDayConvention::Following, false)
        .unwrap();
    let end = target()
        .advance_period(start, years(10), BusinessDayConvention::Following, false)
        .unwrap();
    let exercise = target()
        .advance(
            start,
            -2,
            TimeUnit::Days,
            BusinessDayConvention::Preceding,
            false,
        )
        .unwrap();
    let swap = vanilla_swap(
        (start, end),
        BusinessDayConvention::ModifiedFollowing,
        years(1),
        bond_basis(),
        &euribor_6m(),
        0.03,
        10_000.0,
    );
    let swaption = Swaption::physical(&swap, Exercise::european(exercise));
    (swap, swaption)
}

fn vanilla_swap(
    (start, end): (Date, Date),
    termination_convention: BusinessDayConvention,
    fixed_tenor: Period,
    fixed_day_count: DayCounter,
    index: &Arc<IborIndex>,
    fixed_rate: Rate,
    nominal: Real,
) -> VanillaSwap {
    use rustingale_indexes::InterestRateIndex;
    let schedule = |tenor| {
        Schedule::new(
            start,
            end,
            tenor,
            target(),
            BusinessDayConvention::ModifiedFollowing,
            termination_convention,
            DateGenerationRule::Backward,
            false,
            None,
            None,
        )
        .unwrap()
    };
    VanillaSwap::new(VanillaSwapTerms {
        swap_type: SwapType::Payer,
        nominal,
        fixed_schedule: schedule(fixed_tenor),
        fixed_rate,
        fixed_day_count,
        floating_schedule: schedule(index.tenor()),
        ibor_index: Arc::clone(index),
        spread: 0.0,
        floating_day_count: index.day_counter().clone(),
        payment_convention: None,
        use_indexed_coupons: None,
    })
    .unwrap()
}

fn discounted(curve: &dyn YieldTermStructure, times: &[Time], weights: &[Real]) -> Real {
    times
        .iter()
        .zip(weights)
        .map(|(&t, w)| w * curve.discount_time(t, false).unwrap())
        .sum()
}

fn check_swaption_cash_flows(compounding: TenorSpreadCompounding) {
    let curve = discount_curve();
    let (swap, swaption) = swap_and_swaption();
    let flows = SwaptionCashFlows::new(&swaption, &*curve, compounding).unwrap();
    let exercise_time = act365().year_fraction(today(), swaption.exercise().dates()[0]);
    assert!((flows.exercise_times()[0] - exercise_time).abs() < 1.0e-15);

    let tolerance = 1.0e-8;
    let results = DiscountingSwapEngine::new(Arc::clone(&curve), today())
        .calculate(&swap)
        .unwrap();
    let (flows, float) = (flows.swap(), flows.swap().float());
    let fixed_leg = discounted(&*curve, flows.fixed_times(), flows.fixed_weights());
    let expected = -results.leg_npv(0).unwrap(); // a payer swap
    assert!(
        (fixed_leg - expected).abs() <= tolerance,
        "{fixed_leg} vs {expected}"
    );
    let float_leg = discounted(&*curve, float.times(), float.weights());
    let expected = results.leg_npv(1).unwrap();
    assert!(
        (float_leg - expected).abs() <= tolerance,
        "{float_leg} vs {expected}"
    );

    // no spread on the index's own curve, the coupons being at par
    let own_curve = self::curve(&PROJ_6M_RATES, 0.0);
    let flows = SwaptionCashFlows::new(&swaption, &*own_curve, compounding).unwrap();
    let weights = flows.swap().float().weights();
    for (k, spread) in weights[1..weights.len() - 1].iter().enumerate() {
        assert!(spread.abs() <= tolerance, "spread {k}: {spread}");
    }
}

#[test]
fn test_swaptioncfs_cont_comp_spread() {
    check_swaption_cash_flows(TenorSpreadCompounding::Continuous);
}

#[test]
fn test_swaptioncfs_simple_comp_spread() {
    check_swaption_cash_flows(TenorSpreadCompounding::Simple);
}

fn correlation(rho_inf: [Real; 2], beta: [Real; 2]) -> Arc<dyn CorrelationStructure> {
    let linear = |values: [Real; 2]| {
        Linear
            .interpolate(vec![0.0, 50.0], values.to_vec())
            .unwrap()
    };
    Arc::new(TwoParameterCorrelation::new(linear(rho_inf), linear(beta)))
}

/// For each caplet, the base volatility and the target one at the strike
/// shifted by the spread between the indexes.
fn shifted_optionlet_vols(correlation: Arc<dyn CorrelationStructure>) -> Vec<(i32, Real, Real)> {
    let spread = 0.01;
    let base = optionlet_vol();
    let target = TenorOptionletVolatility::new(
        Arc::clone(&base),
        euribor(months(6), curve(&PROJ_3M_RATES, 0.0)),
        euribor(months(6), curve(&PROJ_3M_RATES, spread)),
        correlation,
    )
    .unwrap();
    let mut vols = Vec::new();
    for term in CAPLET_TERMS {
        for strike in CAPLET_STRIKES {
            let vol_3m = base.volatility_tenor(years(term), strike, true).unwrap();
            let vol_6m = target
                .volatility_tenor(years(term), strike + spread, true)
                .unwrap();
            vols.push((term, vol_3m, vol_6m));
        }
    }
    vols
}

#[test]
fn test_tenoroptionletvts() {
    // decorrelation lowers the volatility for the longer tenor
    for (term, vol_3m, vol_6m) in shifted_optionlet_vols(correlation([0.3; 2], [0.9; 2])) {
        assert!(vol_6m - vol_3m <= 0.0001, "{term}Y: {vol_6m} vs {vol_3m}");
    }
    // perfect correlation keeps it
    for (term, vol_3m, vol_6m) in shifted_optionlet_vols(correlation([0.0; 2], [0.0; 2])) {
        let tolerance = if term < 5 { 0.001 } else { 0.0001 };
        assert!(
            (vol_6m - vol_3m).abs() <= tolerance,
            "{term}Y: {vol_6m} vs {vol_3m}"
        );
    }
}

fn annual_bond_basis() -> SwapFixedLegConvention {
    SwapFixedLegConvention {
        tenor: years(1),
        day_counter: bond_basis(),
    }
}

fn tenor_swaption_vol(
    base: Arc<dyn SwaptionVolatilityStructure>,
    base_index: Arc<IborIndex>,
    target_index: Arc<IborIndex>,
) -> Arc<dyn SwaptionVolatilityStructure> {
    Arc::new(TenorSwaptionVolatility::new(
        base,
        discount_curve(),
        base_index,
        target_index,
        annual_bond_basis(),
        annual_bond_basis(),
    ))
}

#[test]
fn test_tenorswaptionvts() {
    let vols = |structure: &dyn SwaptionVolatilityStructure| -> Vec<Volatility> {
        let mut vols = Vec::new();
        for option_term in SWAPTION_TERMS {
            for swap_term in SWAPTION_TERMS {
                let (option, swap) = (years(option_term), years(swap_term));
                vols.push(
                    structure
                        .volatility_tenor(option, swap, 0.01, true)
                        .unwrap(),
                );
            }
        }
        vols
    };
    let low = euribor(months(6), curve(&PROJ_3M_RATES, 0.0));
    let high = euribor(months(6), curve(&PROJ_3M_RATES, 0.01));
    let base = swaption_vol();
    let expected = vols(&*base);
    let same = tenor_swaption_vol(Arc::clone(&base), Arc::clone(&high), Arc::clone(&high));
    let there = tenor_swaption_vol(Arc::clone(&base), Arc::clone(&high), Arc::clone(&low));
    let back = tenor_swaption_vol(Arc::clone(&there), low, high);
    // the vols on the higher rates are slightly larger due to the basis
    for (vol_3m, vol_6m) in vols(&*there).iter().zip(&expected) {
        assert!(vol_3m <= vol_6m, "{vol_3m} vs {vol_6m}");
    }
    for unchanged in [same, back] {
        for (vol, vol_6m) in vols(&*unchanged).iter().zip(&expected) {
            assert!((vol - vol_6m).abs() <= 1.0e-8, "{vol} vs {vol_6m}");
        }
    }
}

// Not in QuantLib's suite. Expected values computed with QuantLib 1.44.

#[track_caller]
fn assert_close(actual: Real, expected: Real, tolerance: Real) {
    assert!(
        (actual - expected).abs() <= tolerance * expected.abs().max(1.0e-4),
        "{actual}, expected {expected}"
    );
}

#[test]
fn swaption_cash_flows_match_quantlib() {
    let (_, swaption) = swap_and_swaption();
    let cases = [
        (
            TenorSpreadCompounding::Continuous,
            [
                (0, 5.0027397260274, 10000.0),
                (1, 5.0027397260274, 13.9141299767975),
                (2, 5.4986301369863, 12.8442928512729),
                (20, 14.5095890410959, 5.22729786330167),
                (21, 15.0109589041096, -10000.0),
            ],
        ),
        (
            TenorSpreadCompounding::Simple,
            [
                (0, 5.0027397260274, 10000.0),
                (1, 5.4986301369863, 13.9674977289261),
                (2, 6.0027397260274, 12.9064249578215),
                (20, 15.0109589041096, 5.27922845359408),
                (21, 15.0109589041096, -10000.0),
            ],
        ),
    ];
    for (compounding, expected) in cases {
        let flows = SwaptionCashFlows::new(&swaption, &*discount_curve(), compounding).unwrap();
        let (swap, float) = (flows.swap(), flows.swap().float());
        assert_eq!(float.leg().len(), 22);
        for (k, time, weight) in expected {
            assert_close(float.times()[k], time, 1.0e-12);
            assert_close(float.weights()[k], weight, 1.0e-9);
        }
        assert_close(flows.exercise_times()[0], 4.9972602739726, 1.0e-12);
        assert_close(swap.fixed_times()[3], 9.00547945205479, 1.0e-12);
        assert_close(swap.fixed_weights()[3], 299.166666666666, 1.0e-12);
        assert_close(swap.annuity_weights()[3], 9972.22222222222, 1.0e-12);
        assert_eq!(swap.fixed_leg().len(), 10);
    }
}

#[test]
fn optionlet_vols_match_quantlib() {
    let correlation = correlation([0.3, 0.5], [0.9, 0.2]);
    let vol = TenorOptionletVolatility::new(
        optionlet_vol(),
        euribor_3m(),
        euribor_6m(),
        Arc::clone(&correlation),
    )
    .unwrap();
    // option term, forward rate, volatilities at 0, 1.2% and 3%
    let cases = [
        (
            1,
            0.000502232544007306,
            [0.00254266773547377, 0.00678587293694239, 0.0129253823878517],
        ),
        (
            5,
            0.0104707576221722,
            [0.00704251839173434, 0.00718022714499286, 0.0092365405146157],
        ),
        (
            10,
            0.0192736022267078,
            [
                0.00744518409112471,
                0.00767973621665533,
                0.00835892457421976,
            ],
        ),
        (
            25,
            0.0152795015289292,
            [
                0.00651349843716859,
                0.00678674335992809,
                0.00725606604676221,
            ],
        ),
    ];
    for (term, forward, expected) in cases {
        let section = vol.smile_section_tenor(years(term), true).unwrap();
        assert_close(section.atm_level().unwrap(), forward, 1.0e-10);
        assert_eq!(section.volatility_type(), VolatilityType::Normal);
        for (strike, expected) in [0.0, 0.012, 0.03].into_iter().zip(expected) {
            let by_date = vol.volatility_tenor(years(term), strike, true).unwrap();
            assert_close(by_date, expected, 1.0e-9);
            let time = section.exercise_time();
            let by_time = vol.volatility_time(time, strike, true).unwrap();
            assert_close(by_time, expected, 1.0e-9);
        }
        // the range is that of both 3M rates
        assert!(section.min_strike() > -0.005 && section.max_strike() < 0.055);
        assert!(section.min_strike() < forward && forward < section.max_strike());
    }
    // past the last caplet C++ refuses to extrapolate even when asked
    assert!(vol.volatility_tenor(years(30), 0.01, true).is_ok());
    assert!(vol.volatility_tenor(years(30), 0.01, false).is_err());

    // four rates in one
    let euribor_12m = euribor(years(1), curve(&PROJ_6M_RATES, 0.0));
    let vol =
        TenorOptionletVolatility::new(optionlet_vol(), euribor_3m(), euribor_12m, correlation)
            .unwrap();
    let vol = vol.volatility_tenor(years(5), 0.012, true).unwrap();
    assert_close(vol, 0.00694845425842781, 1.0e-9);
}

/// The target swaps of the second structure have another fixed leg.
#[test]
fn swaption_vols_match_quantlib() {
    let same_fixed_leg = tenor_swaption_vol(swaption_vol(), euribor_6m(), euribor_3m());
    let other_fixed_leg = TenorSwaptionVolatility::new(
        swaption_vol(),
        discount_curve(),
        euribor_6m(),
        euribor_3m(),
        annual_bond_basis(),
        SwapFixedLegConvention {
            tenor: months(6),
            day_counter: DayCounter::new(Actual360::new()),
        },
    );
    let cases = [
        (
            1,
            1,
            0.00261360282417663,
            0.00257888245478318,
            -0.000177622848928749,
        ),
        (
            1,
            5,
            0.00467535091391005,
            0.00460462732276116,
            0.00459294646247355,
        ),
        (
            1,
            20,
            0.00583739133529281,
            0.00573347080315354,
            0.0147380605860818,
        ),
        (
            5,
            1,
            0.00620660039771485,
            0.00610672709561247,
            0.0101418705172849,
        ),
        (
            5,
            5,
            0.00642319253247164,
            0.00630950246374751,
            0.0148213392759974,
        ),
        (
            5,
            20,
            0.00611592486962612,
            0.00600280003668487,
            0.0174823792349402,
        ),
        (
            10,
            1,
            0.00665452544282678,
            0.00651475249156627,
            0.0191782527500429,
        ),
        (
            10,
            5,
            0.00671961629922594,
            0.00658744612334241,
            0.0206636345508446,
        ),
        (
            10,
            20,
            0.00580123341164713,
            0.00569346484835137,
            0.0177397452068728,
        ),
    ];
    for (option, swap, same, other, rate) in cases {
        let (option, swap) = (years(option), years(swap));
        let vol = same_fixed_leg.volatility_tenor(option, swap, 0.01, true);
        assert_close(vol.unwrap(), same, 1.0e-9);
        let vol = other_fixed_leg.volatility_tenor(option, swap, 0.01, true);
        assert_close(vol.unwrap(), other, 1.0e-9);
        let section = other_fixed_leg.smile_section_tenor(option, swap, true);
        assert_close(section.unwrap().atm_level().unwrap(), rate, 1.0e-9);
    }
}

/// A swaption volatility linear in the strike, between 0 and 10%.
#[derive(Debug)]
struct SkewedVolatility {
    day_counter: DayCounter,
    calendar: Calendar,
}

const LEVEL: Volatility = 0.005;
const SKEW: Real = 0.1;

struct SkewedSection {
    day_counter: DayCounter,
    time: Time,
}

impl SmileSection for SkewedSection {
    fn min_strike(&self) -> Rate {
        0.0
    }

    fn max_strike(&self) -> Rate {
        0.1
    }

    fn atm_level(&self) -> Option<Real> {
        None
    }

    fn exercise_time(&self) -> Time {
        self.time
    }

    fn day_counter(&self) -> &DayCounter {
        &self.day_counter
    }

    fn volatility_type(&self) -> VolatilityType {
        VolatilityType::Normal
    }

    fn volatility_impl(&self, strike: Rate) -> Result<Volatility> {
        Ok(SKEW.mul_add(strike, LEVEL))
    }
}

impl Extrapolator for SkewedVolatility {
    fn enable_extrapolation(&mut self) {}

    fn disable_extrapolation(&mut self) {}

    fn allows_extrapolation(&self) -> bool {
        false
    }
}

impl TermStructure for SkewedVolatility {
    fn day_counter(&self) -> &DayCounter {
        &self.day_counter
    }

    fn reference_date(&self) -> Date {
        today()
    }

    fn max_date(&self) -> Date {
        Date::max_date()
    }

    fn calendar(&self) -> &Calendar {
        &self.calendar
    }
}

impl VolatilityTermStructure for SkewedVolatility {
    fn business_day_convention(&self) -> BusinessDayConvention {
        BusinessDayConvention::Following
    }

    fn min_strike(&self) -> Rate {
        0.0
    }

    fn max_strike(&self) -> Rate {
        0.1
    }
}

impl SwaptionVolatilityStructure for SkewedVolatility {
    fn max_swap_tenor(&self) -> Period {
        years(30)
    }

    fn smile_section_impl(&self, time: Time, _: Time) -> Result<Arc<dyn SmileSection>> {
        Ok(Arc::new(SkewedSection {
            day_counter: self.day_counter.clone(),
            time,
        }))
    }

    fn volatility_impl(&self, _: Time, _: Time, strike: Rate) -> Result<Volatility> {
        Ok(SKEW.mul_add(strike, LEVEL))
    }

    fn volatility_type(&self) -> VolatilityType {
        VolatilityType::Normal
    }
}

/// An at-the-money strike corresponds to the at-the-money strike of the base
/// swap, whatever the fixed legs: not so in C++.
#[test]
fn at_the_money_strikes_correspond() {
    let skewed = Arc::new(SkewedVolatility {
        day_counter: act365(),
        calendar: target(),
    });
    let monthly = SwapFixedLegConvention {
        tenor: months(3),
        day_counter: DayCounter::new(Actual360::new()),
    };
    let vol = TenorSwaptionVolatility::new(
        skewed,
        discount_curve(),
        euribor_6m(),
        euribor_3m(),
        annual_bond_basis(),
        monthly,
    );
    let option_date = vol.option_date_from_tenor(years(5)).unwrap();
    let start = target()
        .advance(
            option_date,
            2,
            TimeUnit::Days,
            BusinessDayConvention::Following,
            false,
        )
        .unwrap();
    let end = start + months(90);
    let base_swap = vanilla_swap(
        (start, end),
        BusinessDayConvention::Unadjusted,
        years(1),
        bond_basis(),
        &euribor_6m(),
        1.0,
        1.0,
    );
    let results = DiscountingSwapEngine::new(discount_curve(), today())
        .calculate(&base_swap)
        .unwrap();
    let base_rate = base_swap.fair_rate(&results).unwrap();

    // seven and a half years: C++ would take seven
    let section = vol.smile_section(option_date, months(90), true).unwrap();
    let vol_at = |strike| section.volatility(strike).unwrap();
    // the target volatility is a fixed multiple of the base one
    let (low, high) = (section.min_strike(), section.max_strike());
    let ratio = vol_at(low) / LEVEL;
    assert_close(vol_at(high) / SKEW.mul_add(0.1, LEVEL), ratio, 1.0e-12);
    let at_the_money = vol_at(section.atm_level().unwrap());
    assert_close(at_the_money / ratio, SKEW.mul_add(base_rate, LEVEL), 1.0e-6);
}

#[test]
fn started_coupons_are_left_out() {
    let curve = discount_curve();
    let start = today() - months(3);
    let schedule = Schedule::new(
        start,
        start + years(2),
        months(6),
        target(),
        BusinessDayConvention::ModifiedFollowing,
        BusinessDayConvention::ModifiedFollowing,
        DateGenerationRule::Backward,
        false,
        None,
        None,
    )
    .unwrap();
    let leg = |nominals: Vec<Real>| {
        IborLeg::new(schedule.clone(), euribor_6m())
            .with_notionals(nominals)
            .build()
            .unwrap()
    };
    let continuous = TenorSpreadCompounding::Continuous;
    let flows = IborLegCashFlows::new(&leg(vec![100.0]), &*curve, continuous).unwrap();
    // three of the four coupons, and the notional twice
    assert_eq!(flows.weights().len(), 5);
    assert!(flows.times()[0] > 0.0);
    assert_eq!(flows.reference_date(), today());

    let nothing = IborLegCashFlows::new(&Leg::new(), &*curve, continuous).unwrap();
    assert!(nothing.leg().is_empty() && nothing.times().is_empty());

    // the notional must not change, and every flow must be a coupon
    let amortizing = leg(vec![100.0, 75.0, 50.0, 25.0]);
    assert!(IborLegCashFlows::new(&amortizing, &*curve, continuous).is_err());
    let mut redeemed = leg(vec![100.0]);
    redeemed.push(Arc::new(
        SimpleCashFlow::new(100.0, start + years(2)).unwrap(),
    ));
    assert!(IborLegCashFlows::new(&redeemed, &*curve, continuous).is_err());
}

#[test]
fn incompatible_tenors_are_rejected() {
    let new = |base: Arc<IborIndex>, target: Arc<IborIndex>| {
        let correlation = correlation([0.0; 2], [0.0; 2]);
        TenorOptionletVolatility::new(optionlet_vol(), base, target, correlation)
    };
    assert!(new(euribor_3m(), euribor_3m()).is_ok());
    assert!(new(euribor_6m(), euribor_3m()).is_err());
    let euribor_4m = euribor(months(4), curve(&PROJ_3M_RATES, 0.0));
    assert!(new(euribor_4m, euribor_6m()).is_err());
}
