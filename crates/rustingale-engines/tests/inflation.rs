//! Port of QuantLib `test-suite/inflation.cpp`.
//!
//! C++ sets the global evaluation date; here indexes, helpers and engines
//! take it. Curves are immutable, so where C++ sets a seasonality on a
//! bootstrapped curve (which then rebootstraps) a new curve is built with
//! it.

use std::sync::Arc;

use rustingale_core::{Quote, Rate, Real, SimpleQuote};
use rustingale_engines::{
    DiscountingSwapEngine, YearOnYearInflationSwapHelper, ZeroCouponInflationSwapHelper,
};
use rustingale_indexes::{
    AUCPI, Cpi, CpiInterpolationType, EUHICP, EUHICPXT, Index, InflationIndex, UKHICP, UKRPI,
    USCPI, YYEUHICP, YYUKRPI, YoYInflationIndex, ZeroInflationIndex,
};
use rustingale_instruments::{
    Instrument, PricingEngine, SwapResults, SwapType, YearOnYearInflationSwap,
    YearOnYearInflationSwapTerms, ZeroCouponInflationSwap, ZeroCouponInflationSwapTerms,
};
use rustingale_math::interpolations::{Extrapolator, Linear};
use rustingale_termstructures::bootstrap::{
    BootstrapHelper, BootstrappableCurve, GlobalBootstrap, IterativeBootstrap, PillarChoice,
};
use rustingale_termstructures::yields::{FlatForward, YieldTermStructure};
use rustingale_termstructures::{
    InflationTermStructure, InterpolatedYoYInflationCurve, InterpolatedZeroInflationCurve,
    MultiplicativePriceSeasonality, PiecewiseYoYInflationCurve, PiecewiseZeroInflationCurve,
    Seasonality, TermStructure, YoYInflationTermStructure, ZeroInflationTermStructure,
    inflation_period,
};
use rustingale_time::calendars::NullCalendar;
use rustingale_time::calendars::target::Target;
use rustingale_time::calendars::united_kingdom::UnitedKingdom;
use rustingale_time::calendars::united_states::{UnitedStates, UnitedStatesMarket};
use rustingale_time::daycounters::{Actual360, Thirty360, Thirty360Convention};
use rustingale_time::{
    BusinessDayConvention, Calendar, Date, DayCounter, Frequency, MakeSchedule, Month, Period,
    Schedule, TimeUnit,
};

use BusinessDayConvention::{ModifiedFollowing, Unadjusted};
use CpiInterpolationType::{Flat, Linear as CpiLinear};

fn date(d: i32, m: Month, y: i32) -> Date {
    Date::new(d, m, y).unwrap()
}

fn months(n: i32) -> Period {
    Period::new(n, TimeUnit::Months)
}

fn years(n: i32) -> Period {
    Period::new(n, TimeUnit::Years)
}

fn quote(value: Real) -> Arc<dyn Quote> {
    Arc::new(SimpleQuote::new(value))
}

fn uk() -> Calendar {
    Calendar::new(UnitedKingdom::default())
}

fn bond_basis() -> DayCounter {
    DayCounter::new(Thirty360::new(Thirty360Convention::BondBasis))
}

fn assert_close(what: &str, calculated: Real, expected: Real, tolerance: Real) {
    let error = (calculated - expected).abs();
    assert!(
        error <= tolerance,
        "{what}: expected {expected}, calculated {calculated}, error {error:e}, tolerance {tolerance:e}"
    );
}

/// UK RPI fixings from January 2005, monthly.
const FIX_DATA: [Real; 32] = [
    189.9, 189.9, 189.6, 190.5, 191.6, 192.0, 192.2, 192.2, 192.6, 193.1, 193.3, 193.6, 194.1,
    193.4, 194.2, 195.0, 196.5, 197.7, 198.5, 198.5, 199.2, 200.1, 200.4, 201.1, 202.7, 201.6,
    203.1, 204.4, 205.4, 206.2, 207.3, 206.1,
];

/// The monthly schedule from January 2005 to `to`.
fn rpi_schedule(to: Date) -> Schedule {
    MakeSchedule::new()
        .from(date(1, Month::January, 2005))
        .to(to)
        .with_frequency(Frequency::Monthly)
        .unwrap()
        .build()
        .unwrap()
}

/// UK RPI with fixings to July 2007.
fn ukrpi_with_fixings() -> Arc<ZeroInflationIndex> {
    let rpi = Arc::new(UKRPI::default().into_zero_inflation());
    for (d, &f) in rpi_schedule(date(1, Month::July, 2007))
        .dates()
        .iter()
        .zip(&FIX_DATA[..31])
    {
        rpi.add_fixing(*d, f, false).unwrap();
    }
    rpi
}

/// 13 August 2007, adjusted by the UK calendar.
fn evaluation_date() -> Date {
    uk().adjust(
        date(13, Month::August, 2007),
        BusinessDayConvention::Following,
    )
}

fn nominal_term_structure() -> Arc<dyn YieldTermStructure> {
    Arc::new(
        FlatForward::continuous(
            date(13, Month::August, 2007),
            0.05,
            DayCounter::new(Actual360::new()),
        )
        .unwrap(),
    )
}

/// Zero-coupon swap quotes, in percent.
const ZC_DATA: [(i32, Month, i32, Real); 14] = [
    (13, Month::August, 2008, 2.93),
    (13, Month::August, 2009, 2.95),
    (13, Month::August, 2010, 2.965),
    (15, Month::August, 2011, 2.98),
    (13, Month::August, 2012, 3.0),
    (13, Month::August, 2014, 3.06),
    (13, Month::August, 2017, 3.175),
    (13, Month::August, 2019, 3.243),
    (15, Month::August, 2022, 3.293),
    (14, Month::August, 2027, 3.338),
    (13, Month::August, 2032, 3.348),
    (15, Month::August, 2037, 3.348),
    (13, Month::August, 2047, 3.308),
    (13, Month::August, 2057, 3.228),
];

/// Year-on-year swap quotes, in percent.
const YY_DATA: [(i32, Month, i32, Real); 15] = [
    (13, Month::August, 2008, 2.95),
    (13, Month::August, 2009, 2.95),
    (13, Month::August, 2010, 2.93),
    (15, Month::August, 2011, 2.955),
    (13, Month::August, 2012, 2.945),
    (13, Month::August, 2013, 2.985),
    (13, Month::August, 2014, 3.01),
    (13, Month::August, 2015, 3.035),
    (13, Month::August, 2016, 3.055),
    (13, Month::August, 2017, 3.075),
    (13, Month::August, 2019, 3.105),
    (15, Month::August, 2022, 3.135),
    (13, Month::August, 2027, 3.155),
    (13, Month::August, 2032, 3.145),
    (13, Month::August, 2037, 3.145),
];

fn zc_helpers(
    rpi: &Arc<ZeroInflationIndex>,
    eval: Date,
) -> Vec<Arc<dyn BootstrapHelper<dyn ZeroInflationTermStructure>>> {
    ZC_DATA
        .iter()
        .map(|&(d, m, y, rate)| {
            Arc::new(
                ZeroCouponInflationSwapHelper::new(
                    quote(rate / 100.0),
                    months(3),
                    None,
                    date(d, m, y),
                    uk(),
                    ModifiedFollowing,
                    bond_basis(),
                    Arc::clone(rpi),
                    Flat,
                    PillarChoice::LastRelevantDate,
                    None,
                    eval,
                )
                .unwrap(),
            ) as Arc<dyn BootstrapHelper<dyn ZeroInflationTermStructure>>
        })
        .collect()
}

fn zero_curve(
    rpi: &Arc<ZeroInflationIndex>,
    eval: Date,
    seasonality: Option<Arc<dyn Seasonality>>,
) -> PiecewiseZeroInflationCurve<Linear> {
    PiecewiseZeroInflationCurve::new(
        eval,
        rpi.last_fixing_date().unwrap(),
        Frequency::Monthly,
        bond_basis(),
        zc_helpers(rpi, eval),
        seasonality,
        Linear,
    )
    .unwrap()
}

/// C++'s seasonality factors.
const SEASONALITY_FACTORS: [Rate; 12] = [
    1.003245, 1.000000, 0.999715, 1.000495, 1.000929, 0.998687, 0.995949, 0.994682, 0.995949,
    1.000519, 1.003705, 1.004186,
];

fn zc_swap(
    index: &Arc<ZeroInflationIndex>,
    eval: Date,
    maturity: Date,
    rate: Rate,
) -> ZeroCouponInflationSwap {
    ZeroCouponInflationSwap::new(ZeroCouponInflationSwapTerms::new(
        SwapType::Payer,
        1_000_000.0,
        eval,
        maturity,
        uk(),
        ModifiedFollowing,
        bond_basis(),
        rate,
        Arc::clone(index),
        months(3),
        Flat,
    ))
    .unwrap()
}

/// C++ `testZeroIndex`: the indexes' conventions, fixings constant within
/// a period, and the last fixing dates.
#[test]
fn test_zero_index() {
    for (name, index) in [
        ("EU HICP", EUHICP::default().into_zero_inflation()),
        ("UK RPI", UKRPI::default().into_zero_inflation()),
        ("UK HICP", UKHICP::default().into_zero_inflation()),
    ] {
        assert_eq!(index.name(), name);
        assert_eq!(index.frequency(), Frequency::Monthly);
        assert!(!index.revised());
        assert_eq!(index.availability_lag(), months(1));
    }

    let eval = evaluation_date();
    let to = date(1, Month::August, 2007);
    let schedule = rpi_schedule(to);
    let iir = UKRPI::default().into_zero_inflation();
    for (d, &f) in schedule.dates().iter().zip(&FIX_DATA) {
        iir.add_fixing(*d, f, false).unwrap();
    }
    assert_eq!(iir.last_fixing_date().unwrap(), to);

    let lagged = eval.checked_sub_period(iir.availability_lag()).unwrap();
    let today_minus_lag = inflation_period(lagged, iir.frequency()).unwrap().0;
    let limit = inflation_period(today_minus_lag, iir.frequency())
        .unwrap()
        .0;
    // the last fixing is not yet available, and there is no curve to forecast
    for (i, &d) in schedule.dates()[..schedule.len() - 1].iter().enumerate() {
        let (first, last) = inflation_period(d, iir.frequency()).unwrap();
        let mut day = first;
        while day <= last {
            if day < limit {
                assert_close(
                    &format!("fixing on {day}"),
                    iir.fixing(day, eval, false).unwrap(),
                    FIX_DATA[i],
                    1e-8,
                );
            }
            day += 1;
        }
    }

    let aucpi = AUCPI::new(Frequency::Quarterly, false, None);
    aucpi
        .add_fixing(date(15, Month::December, 2007), 100.0, false)
        .unwrap();
    assert_eq!(
        aucpi.last_fixing_date().unwrap(),
        date(1, Month::October, 2007)
    );
}

/// C++ `testZeroTermStructure`: the bootstrapped curve reprices its swaps,
/// the fixed leg's BPS matches a bumped swap's, the index forecasts on the
/// curve, and a seasonal curve reprices too; nodes and values against
/// QuantLib's.
#[test]
#[expect(clippy::too_many_lines, reason = "C++'s test case, check by check")]
fn test_zero_term_structure() {
    // QuantLib's nodes, and the swaps' NPV, fixed leg, inflation leg,
    // fixed-leg BPS and fair rate
    const NODES: [Rate; 15] = [
        0.023886299823394554,
        0.023886299823394554,
        0.027053349155880441,
        0.028074788196579849,
        0.028685603004151024,
        0.029088053766436046,
        0.029969134797050569,
        0.031330566249897808,
        0.032090792189333112,
        0.032677404915565166,
        0.033190152546160499,
        0.033325235242255655,
        0.03335750894152522,
        0.032981876323656609,
        0.032198952341498645,
    ];
    const SWAPS: [[Real; 4]; 14] = [
        [
            27847.805960840087,
            -27847.805960840509,
            95.043706350979249,
            0.029300000000000548,
        ],
        [
            54090.141552713379,
            -54090.14155271378,
            186.03064204877856,
            0.029500000000000304,
        ],
        [
            78677.379914603167,
            -78677.379914604113,
            273.17025584484247,
            0.029650000000000176,
        ],
        [
            101866.70792544792,
            -101866.70792544774,
            357.11609266649282,
            0.029800000000000049,
        ],
        [
            123578.48447266368,
            -123578.48447266335,
            436.71791452364721,
            0.030000000000000027,
        ],
        [
            164681.12548142951,
            -164681.12548143044,
            588.20732830027896,
            0.030600000000000183,
        ],
        [
            220888.54012231273,
            -220888.54012231235,
            797.91251061377056,
            0.031749999999999945,
        ],
        [
            253873.48005295408,
            -253873.48005295551,
            927.90309703030903,
            0.032430000000000181,
        ],
        [
            292430.18173480406,
            -292430.18173480645,
            1104.1053299563937,
            0.032930000000000126,
        ],
        [
            336524.46341821185,
            -336524.46341821068,
            1354.1331471662945,
            0.033379999999999965,
        ],
        [
            359498.81755570893,
            -359498.81755570916,
            1551.9010587594119,
            0.033479999999999954,
        ],
        [
            367875.75323039253,
            -367875.75323038991,
            1703.8743510496724,
            0.033479999999999732,
        ],
        [
            351727.55393396906,
            -351727.5539339676,
            1874.3396568763669,
            0.033079999999999998,
        ],
        [
            308362.79211877828,
            -308362.79211877688,
            1881.3918340241503,
            0.032280000000000086,
        ],
    ];
    const SEASONAL_NODES: [Rate; 15] = [
        0.017776279858966144,
        0.017776279858966144,
        0.02426292878012886,
        0.026266558760609855,
        0.027347984497073669,
        0.028026626039672556,
        0.029217612587473955,
        0.030807573468030945,
        0.0316558535550285,
        0.032330219390686581,
        0.032930352846036161,
        0.033117711824846782,
        0.033184757682396857,
        0.032852537898784971,
        0.032095645175335884,
    ];
    let eval = evaluation_date();
    let rpi = ukrpi_with_fixings();

    let helper = ZeroCouponInflationSwapHelper::new(
        quote(0.0293),
        months(3),
        None,
        date(13, Month::August, 2008),
        uk(),
        ModifiedFollowing,
        bond_basis(),
        Arc::clone(&rpi),
        Flat,
        PillarChoice::LastRelevantDate,
        None,
        eval,
    )
    .unwrap();
    let first = helper.swap().inflation_cash_flow().unwrap();
    assert_eq!(first.fixing_date().unwrap(), date(13, Month::May, 2008));

    let curve = Arc::new(zero_curve(&rpi, eval, None));
    assert_eq!(curve.nodes().len(), NODES.len());
    for (i, ((d, z), q)) in curve.nodes().into_iter().zip(NODES).enumerate() {
        assert_close(&format!("node {i} ({d})"), z, q, 1e-12);
    }

    let engine = DiscountingSwapEngine::new(nominal_term_structure(), eval);
    let hz: Arc<dyn ZeroInflationTermStructure> = curve.clone();
    let ii = Arc::new(rpi.clone_with_ts(Some(Arc::clone(&hz))));
    let basis_point = 1.0e-4;
    for (&(d, m, y, rate), quantlib) in ZC_DATA.iter().zip(SWAPS) {
        let maturity = date(d, m, y);
        let swap = zc_swap(&ii, eval, maturity, rate / 100.0);
        let results = engine.calculate(&swap).unwrap();
        assert!(
            results.value.abs() < 1e-7,
            "{maturity}: NPV {}",
            results.value
        );
        let bumped = zc_swap(&ii, eval, maturity, rate / 100.0 + basis_point);
        let bumped_results = engine.calculate(&bumped).unwrap();
        let expected = bumped_results.leg_npv[0] - results.leg_npv[0];
        let bps = swap.fixed_leg_bps(&results).unwrap();
        assert_close(&format!("{maturity}: fixed-leg BPS"), bps, expected, 1e-7);

        let fair = swap.fair_rate(eval).unwrap();
        for (what, c, q) in [
            (
                "fixed leg",
                ZeroCouponInflationSwap::fixed_leg_npv(&results).unwrap(),
                quantlib[0],
            ),
            (
                "inflation leg",
                ZeroCouponInflationSwap::inflation_leg_npv(&results).unwrap(),
                quantlib[1],
            ),
            ("BPS", bps, quantlib[2]),
            ("fair rate", fair, quantlib[3]),
        ] {
            assert_close(
                &format!("{maturity}: {what} vs QuantLib"),
                c,
                q,
                1e-10 * q.abs().max(1.0),
            );
        }
    }

    // the index forecasts on the curve (UK RPI is not interpolated)
    let schedule = MakeSchedule::new()
        .from(hz.reference_date())
        .to(hz.max_date().checked_sub_period(months(1)).unwrap())
        .with_tenor(months(1))
        .with_calendar(uk())
        .with_convention(ModifiedFollowing)
        .build()
        .unwrap();
    let base_date = hz.base_date();
    let base_fixing = ii.fixing(base_date, eval, false).unwrap();
    for &d in schedule.dates() {
        let z = hz.zero_rate(d, false).unwrap();
        let t = hz
            .day_counter()
            .year_fraction(base_date, inflation_period(d, ii.frequency()).unwrap().0);
        let expected = if t <= 0.0 {
            ii.fixing(d, eval, false).unwrap()
        } else {
            base_fixing * (1.0 + z).powf(t)
        };
        assert_close(
            &format!("forecast on {d}"),
            ii.fixing(d, eval, true).unwrap(),
            expected,
            1e-7,
        );
    }

    // a seasonal curve still reprices the swaps
    let next_base_date = inflation_period(hz.base_date(), ii.frequency()).unwrap().1;
    let seasonality: Arc<dyn Seasonality> = Arc::new(
        MultiplicativePriceSeasonality::new(
            date(31, Month::January, next_base_date.year()),
            Frequency::Monthly,
            SEASONALITY_FACTORS.to_vec(),
        )
        .unwrap(),
    );
    let seasonal: Arc<dyn ZeroInflationTermStructure> =
        Arc::new(zero_curve(&rpi, eval, Some(seasonality)));
    let seasonal_index = Arc::new(rpi.clone_with_ts(Some(Arc::clone(&seasonal))));
    for &(d, m, y, rate) in &ZC_DATA {
        let swap = zc_swap(&seasonal_index, eval, date(d, m, y), rate / 100.0);
        let npv = engine.calculate(&swap).unwrap().value;
        assert!(npv.abs() < 1e-7, "seasonal {}: NPV {npv}", date(d, m, y));
    }
    let seasonal_curve = zero_curve(&rpi, eval, seasonal.seasonality().cloned());
    for (i, ((_, z), q)) in seasonal_curve
        .nodes()
        .into_iter()
        .zip(SEASONAL_NODES)
        .enumerate()
    {
        assert_close(&format!("seasonal node {i}"), z, q, 1e-12);
    }
}

/// C++ `testZeroTermStructureLazyBaseDate`, as far as it applies: C++
/// defers the base date until the curve is first used. Rust curves are
/// built eagerly, so the helpers are built before the quotes' fixings
/// exist, and the curve on the last fixing date afterwards matches one
/// built at the end.
#[test]
fn test_zero_term_structure_lazy_base_date() {
    let eval = evaluation_date();
    let rpi = Arc::new(UKRPI::default().into_zero_inflation());
    let helpers = zc_helpers(&rpi, eval);
    for (d, &f) in rpi_schedule(date(1, Month::July, 2007))
        .dates()
        .iter()
        .zip(&FIX_DATA[..31])
    {
        rpi.add_fixing(*d, f, false).unwrap();
    }
    let early = PiecewiseZeroInflationCurve::new(
        eval,
        rpi.last_fixing_date().unwrap(),
        Frequency::Monthly,
        bond_basis(),
        helpers,
        None,
        Linear,
    )
    .unwrap();
    let late = zero_curve(&rpi, eval, None);
    assert_eq!(early.base_date(), late.base_date());
    assert_eq!(early.nodes(), late.nodes());
}

/// C++'s `checkSeasonality`: unit factors change nothing, others scale the
/// fixings by `S(t)/S(t_b)`, and removing the seasonality restores them.
fn check_seasonality(
    curve: &InterpolatedZeroInflationCurve,
    index: &ZeroInflationIndex,
    eval: Date,
) {
    assert!(curve.seasonality().is_none());
    let tolerance = 1e-12;
    let true_base_date = inflation_period(curve.base_date(), index.frequency())
        .unwrap()
        .1;
    let seasonality_base_date = date(31, Month::January, true_base_date.year());
    let fixing_dates: Vec<Date> = (0..12)
        .map(|i| {
            date(14, Month::January, 2013)
                .checked_add_period(months(i))
                .unwrap()
        })
        .collect();
    let fixings = |seasonality: Option<Arc<dyn Seasonality>>| -> Vec<Real> {
        let mut c = curve.clone();
        c.set_seasonality(seasonality).unwrap();
        let ts: Arc<dyn ZeroInflationTermStructure> = Arc::new(c);
        let ii = index.clone_with_ts(Some(ts));
        fixing_dates
            .iter()
            .map(|&d| ii.fixing(d, eval, true).unwrap())
            .collect()
    };
    let seasonality = |factors: Vec<Rate>| -> Option<Arc<dyn Seasonality>> {
        Some(Arc::new(
            MultiplicativePriceSeasonality::new(seasonality_base_date, Frequency::Monthly, factors)
                .unwrap(),
        ))
    };

    let none = fixings(None);
    let unit = fixings(seasonality(vec![1.0; 12]));
    for (i, (u, n)) in unit.iter().zip(&none).enumerate() {
        assert_close(&format!("unit seasonality {i}"), *u, *n, tolerance);
    }
    let base_seasonality =
        SEASONALITY_FACTORS[usize::try_from(curve.base_date().month().number() - 1).unwrap()];
    let adjusted = fixings(seasonality(SEASONALITY_FACTORS.to_vec()));
    for (i, (a, n)) in adjusted.iter().zip(&none).enumerate() {
        let expected = n * SEASONALITY_FACTORS[i] / base_seasonality;
        assert_close(&format!("seasonality {i}"), *a, expected, tolerance);
    }
    let unset = fixings(None);
    assert_eq!(unset, none);
}

/// C++ `testSeasonalityCorrection`.
#[test]
fn test_seasonality_correction() {
    let eval = evaluation_date();
    let rpi = ukrpi_with_fixings();
    let nodes = [
        2007, 2008, 2009, 2010, 2011, 2012, 2014, 2017, 2019, 2022, 2027, 2032, 2037, 2047, 2057,
    ]
    .map(|y| date(1, Month::June, y))
    .to_vec();
    let rates = vec![
        0.0293, 0.0293, 0.0295, 0.02965, 0.0298, 0.03, 0.0306, 0.03175, 0.03243, 0.03293, 0.03338,
        0.03348, 0.03348, 0.03308, 0.03228,
    ];
    let curve = InterpolatedZeroInflationCurve::new(
        eval,
        nodes,
        rates,
        Frequency::Monthly,
        bond_basis(),
        None,
    )
    .unwrap();
    check_seasonality(&curve, &rpi, eval);
}

/// C++ `testZeroIndexFutureFixing`: without a curve, stored fixings are
/// returned until they would have to be forecast.
#[test]
fn test_zero_index_future_fixing() {
    let euhicp = EUHICP::default();
    let eval = date(10, Month::April, 2024);
    euhicp
        .add_fixing(date(1, Month::December, 2023), 100.0, false)
        .unwrap();
    euhicp
        .add_fixing(date(1, Month::January, 2024), 100.1, false)
        .unwrap();
    euhicp
        .add_fixing(date(1, Month::February, 2024), 100.2, false)
        .unwrap();
    assert_close(
        "February",
        euhicp
            .fixing(date(1, Month::February, 2024), eval, false)
            .unwrap(),
        100.2,
        1e-12,
    );
    let no_curve = |d| {
        let error = euhicp.fixing(d, eval, false).unwrap_err().to_string();
        assert!(
            error.contains("null zero-inflation term structure"),
            "{error}"
        );
    };
    no_curve(date(1, Month::March, 2024));
    euhicp
        .add_fixing(date(1, Month::March, 2024), 100.3, false)
        .unwrap();
    assert_close(
        "March",
        euhicp
            .fixing(date(1, Month::March, 2024), eval, false)
            .unwrap(),
        100.3,
        1e-12,
    );
    no_curve(date(1, Month::April, 2024));
    euhicp
        .add_fixing(date(1, Month::April, 2024), 100.4, false)
        .unwrap();
    no_curve(date(1, Month::April, 2024));
}

/// C++ `testInterpolatedZeroTermStructure`: the nodes are the input dates.
#[test]
fn test_interpolated_zero_term_structure() {
    let today = date(27, Month::January, 2022);
    let plus = |p: Period| today.checked_add_period(p).unwrap();
    let dates = vec![
        date(1, Month::December, 2021),
        today + 7,
        today + 14,
        plus(months(1)),
        plus(months(2)),
        plus(months(3)),
        plus(months(6)),
        plus(years(1)),
        plus(years(2)),
        plus(years(5)),
        plus(years(10)),
    ];
    let rates = vec![
        0.01, 0.01, 0.011, 0.012, 0.013, 0.015, 0.018, 0.02, 0.025, 0.03, 0.03,
    ];
    let curve = InterpolatedZeroInflationCurve::new(
        today,
        dates.clone(),
        rates,
        Frequency::Monthly,
        DayCounter::new(Actual360::new()),
        None,
    )
    .unwrap();
    let nodes = curve.nodes();
    assert_eq!(nodes.len(), dates.len());
    for (i, (node, d)) in nodes.iter().zip(&dates).enumerate() {
        assert_eq!(node.0, *d, "node {i}");
    }
}

/// C++ `testQuotedYYIndex`.
#[test]
fn test_quoted_yy_index() {
    let yyukrpi = YYUKRPI::default();
    assert_eq!(yyukrpi.name(), "UK YY_RPI");
    assert_eq!(yyukrpi.frequency(), Frequency::Monthly);
    assert!(!yyukrpi.revised());
    assert!(!yyukrpi.interpolated());
    assert!(!yyukrpi.ratio());
    assert_eq!(yyukrpi.availability_lag(), months(1));
}

/// C++ `testQuotedYYIndexFutureFixing`.
#[test]
fn test_quoted_yy_index_future_fixing() {
    let quoted = YYEUHICP::default();
    let eval = date(10, Month::April, 2024);
    quoted
        .add_fixing(date(1, Month::December, 2023), 100.0, false)
        .unwrap();
    quoted
        .add_fixing(date(1, Month::January, 2024), 100.1, false)
        .unwrap();
    quoted
        .add_fixing(date(1, Month::February, 2024), 100.2, false)
        .unwrap();
    assert_eq!(
        quoted.last_fixing_date().unwrap(),
        date(1, Month::February, 2024)
    );
    quoted
        .fixing(date(15, Month::January, 2024), eval, false)
        .unwrap();
    quoted
        .fixing(date(15, Month::February, 2024), eval, false)
        .unwrap();
    quoted
        .add_fixing(date(1, Month::March, 2024), 100.3, false)
        .unwrap();
    assert_eq!(
        quoted.last_fixing_date().unwrap(),
        date(1, Month::March, 2024)
    );
    quoted
        .fixing(date(15, Month::February, 2024), eval, false)
        .unwrap();
    quoted
        .add_fixing(date(1, Month::April, 2024), 100.4, false)
        .unwrap();
    let error = quoted
        .fixing(date(1, Month::April, 2024), eval, false)
        .unwrap_err()
        .to_string();
    assert!(error.contains("term structure"), "{error}");
}

/// C++ `testRatioYYIndex`: a ratio index on UK RPI, its conventions and
/// its fixings from the underlying's.
#[test]
fn test_ratio_yy_index() {
    let ukrpi = Arc::new(UKRPI::default().into_zero_inflation());
    let yyukrpir = YoYInflationIndex::from_underlying(Arc::clone(&ukrpi), None);
    assert_eq!(yyukrpir.name(), "UK YYR_RPI");
    assert_eq!(yyukrpir.frequency(), Frequency::Monthly);
    assert!(!yyukrpir.revised());
    assert!(!yyukrpir.interpolated());
    assert!(yyukrpir.ratio());
    assert_eq!(yyukrpir.availability_lag(), months(1));

    let eval = evaluation_date();
    let schedule = MakeSchedule::new()
        .from(date(1, Month::January, 2005))
        .to(date(13, Month::August, 2007))
        .with_tenor(months(1))
        .with_calendar(uk())
        .with_convention(ModifiedFollowing)
        .build()
        .unwrap();
    for (d, &f) in schedule.dates().iter().zip(&FIX_DATA[..31]) {
        ukrpi.add_fixing(*d, f, false).unwrap();
    }
    let iir = YoYInflationIndex::from_underlying(Arc::clone(&ukrpi), None);
    let lagged = eval.checked_sub_period(iir.availability_lag()).unwrap();
    let limit = inflation_period(lagged, iir.frequency()).unwrap().1 + 1;
    let today_minus_lag = limit.checked_sub_period(months(2)).unwrap();
    for i in 13..schedule.len() {
        let (first, last) = inflation_period(schedule.dates()[i], iir.frequency()).unwrap();
        let mut d = first;
        while d <= last {
            if d < today_minus_lag {
                let expected = FIX_DATA[i] / FIX_DATA[i - 12] - 1.0;
                assert_close(
                    &format!("{d}"),
                    iir.fixing(d, eval, false).unwrap(),
                    expected,
                    1e-8,
                );
            }
            d += 1;
        }
    }
}

/// C++ `testRatioYYIndexFutureFixing`.
#[test]
fn test_ratio_yy_index_future_fixing() {
    let euhicp = Arc::new(EUHICP::default().into_zero_inflation());
    let ratio = YoYInflationIndex::from_underlying(Arc::clone(&euhicp), None);
    let eval = date(10, Month::April, 2024);
    for (d, m, y, f) in [
        (1, Month::December, 2022, 98.0),
        (1, Month::January, 2023, 98.1),
        (1, Month::February, 2023, 98.2),
        (1, Month::March, 2023, 98.3),
        (1, Month::December, 2023, 100.0),
        (1, Month::January, 2024, 100.1),
        (1, Month::February, 2024, 100.2),
    ] {
        euhicp.add_fixing(date(d, m, y), f, false).unwrap();
    }
    assert_eq!(
        ratio.last_fixing_date().unwrap(),
        date(1, Month::February, 2024)
    );
    ratio
        .fixing(date(15, Month::January, 2024), eval, false)
        .unwrap();
    ratio
        .fixing(date(15, Month::February, 2024), eval, false)
        .unwrap();
    euhicp
        .add_fixing(date(1, Month::March, 2024), 100.3, false)
        .unwrap();
    assert_eq!(
        ratio.last_fixing_date().unwrap(),
        date(1, Month::March, 2024)
    );
    ratio
        .fixing(date(15, Month::February, 2024), eval, false)
        .unwrap();
    euhicp
        .add_fixing(date(1, Month::April, 2024), 100.4, false)
        .unwrap();
    let error = ratio
        .fixing(date(1, Month::April, 2024), eval, false)
        .unwrap_err()
        .to_string();
    assert!(error.contains("term structure"), "{error}");
}

fn yoy_schedule(from: Date, to: Date) -> Schedule {
    MakeSchedule::new()
        .from(from)
        .to(to)
        .with_convention(Unadjusted)
        .with_calendar(uk())
        .with_tenor(years(1))
        .backwards()
        .build()
        .unwrap()
}

fn yoy_swap(
    nominal: Real,
    schedule: Schedule,
    rate: Rate,
    index: &Arc<YoYInflationIndex>,
) -> YearOnYearInflationSwap {
    YearOnYearInflationSwap::new(YearOnYearInflationSwapTerms {
        swap_type: SwapType::Payer,
        nominal,
        fixed_schedule: schedule.clone(),
        fixed_rate: rate,
        fixed_day_count: bond_basis(),
        yoy_schedule: schedule,
        yoy_index: Arc::clone(index),
        observation_lag: months(2),
        interpolation: Flat,
        spread: 0.0,
        yoy_day_count: bond_basis(),
        payment_calendar: uk(),
        payment_convention: ModifiedFollowing,
    })
    .unwrap()
}

fn yoy_helpers(
    iir: &Arc<YoYInflationIndex>,
    eval: Date,
) -> Vec<Arc<dyn BootstrapHelper<dyn YoYInflationTermStructure>>> {
    YY_DATA
        .iter()
        .map(|&(d, m, y, rate)| {
            Arc::new(
                YearOnYearInflationSwapHelper::new(
                    quote(rate / 100.0),
                    months(2),
                    None,
                    date(d, m, y),
                    uk(),
                    ModifiedFollowing,
                    bond_basis(),
                    Arc::clone(iir),
                    Flat,
                    nominal_term_structure(),
                    PillarChoice::LastRelevantDate,
                    None,
                    eval,
                )
                .unwrap(),
            ) as Arc<dyn BootstrapHelper<dyn YoYInflationTermStructure>>
        })
        .collect()
}

/// C++ `testYYTermStructure`: the bootstrapped curve reprices its swaps,
/// and aged swaps stay small; nodes and values against QuantLib's.
#[test]
#[expect(clippy::too_many_lines, reason = "C++'s test case, check by check")]
fn test_yy_term_structure() {
    // QuantLib's nodes, the fresh swaps' fixed leg, YoY leg and fair rate,
    // and the aged swaps' NPVs
    const NODES: [Rate; 16] = [
        0.029500000000000002,
        0.029499999999999998,
        0.029500000000000005,
        0.028868258331316315,
        0.03028913178318364,
        0.029091792290224461,
        0.032184645821010147,
        0.031898032018926888,
        0.032504532549715325,
        0.032574500651788449,
        0.033089852796293444,
        0.033109474504128746,
        0.033075140110443831,
        0.032256148933248192,
        0.029511952787878763,
        0.032854814190189624,
    ];
    const SWAPS: [[Real; 3]; 14] = [
        [
            -54689.847821787131,
            54689.847821786985,
            0.029499999999999922,
        ],
        [
            -79481.833471457765,
            79481.833471457488,
            0.029299999999999903,
        ],
        [
            -104407.25969493919,
            104407.25969493923,
            0.029550000000000014,
        ],
        [
            -126773.29270863312,
            126773.29270863323,
            0.029450000000000025,
        ],
        [
            -150510.53113201907,
            150510.53113201947,
            0.029850000000000078,
        ],
        [
            -172873.47789377777,
            172873.47789377772,
            0.030099999999999988,
        ],
        [
            -194535.18840329134,
            194535.18840329075,
            0.030349999999999912,
        ],
        [
            -215161.86769816207,
            215161.86769816154,
            0.030549999999999928,
        ],
        [
            -235081.91592815178,
            235081.91592815143,
            0.030749999999999958,
        ],
        [-272038.10624139378, 272038.1062413936, 0.03104999999999998],
        [-321008.57530624623, 321008.57530624641, 0.03135000000000001],
        [
            -386434.17980390857,
            386434.17980390892,
            0.031550000000000022,
        ],
        [
            -434293.88997499266,
            434293.88997499313,
            0.031450000000000033,
        ],
        [
            -472379.89470666199,
            472379.89470666245,
            0.031450000000000027,
        ],
    ];
    const AGED: [Real; 14] = [
        4.3655745685100555e-11,
        -126.74352177047695,
        -179.13828008233395,
        -231.93151078150549,
        -285.29624247737229,
        -339.04664155068167,
        -393.13201539279544,
        -447.78540919187071,
        -502.9250531711441,
        -558.42214324504312,
        -614.5233684144041,
        14089.61406977677,
        12762.811512761822,
        -635.51569911265688,
    ];
    let eval = evaluation_date();
    let rpi = ukrpi_with_fixings();
    let iir = Arc::new(YoYInflationIndex::from_underlying(Arc::clone(&rpi), None));
    let helpers = yoy_helpers(&iir, eval);

    let first = YearOnYearInflationSwapHelper::new(
        quote(0.0295),
        months(2),
        None,
        date(13, Month::August, 2008),
        uk(),
        ModifiedFollowing,
        bond_basis(),
        Arc::clone(&iir),
        Flat,
        nominal_term_structure(),
        PillarChoice::LastRelevantDate,
        None,
        eval,
    )
    .unwrap();
    let coupon = first.swap().yoy_leg()[0]
        .as_any()
        .downcast_ref::<rustingale_cashflows::YoYInflationCoupon>()
        .unwrap();
    assert_eq!(
        rustingale_cashflows::InflationCoupon::fixing_date(coupon).unwrap(),
        date(13, Month::June, 2008)
    );

    let curve = PiecewiseYoYInflationCurve::new(
        eval,
        rpi.last_fixing_date().unwrap(),
        YY_DATA[0].3 / 100.0,
        iir.frequency(),
        bond_basis(),
        helpers,
        None,
        Linear,
    )
    .unwrap();
    assert_eq!(curve.nodes().len(), NODES.len());
    for (i, ((d, r), q)) in curve.nodes().into_iter().zip(NODES).enumerate() {
        assert_close(&format!("node {i} ({d})"), r, q, 1e-12);
    }

    let nominal = nominal_term_structure();
    let engine = DiscountingSwapEngine::new(Arc::clone(&nominal), eval);
    let hy: Arc<dyn YoYInflationTermStructure> = Arc::new(curve);
    let index = Arc::new(YoYInflationIndex::from_underlying(
        Arc::clone(&rpi),
        Some(hy),
    ));
    let price = |swap: &YearOnYearInflationSwap| -> SwapResults { engine.calculate(swap).unwrap() };
    for (j, quantlib) in (1..YY_DATA.len()).zip(SWAPS) {
        let (d, m, y, rate) = YY_DATA[j];
        let swap = yoy_swap(
            1_000_000.0,
            yoy_schedule(nominal.reference_date(), date(d, m, y)),
            rate / 100.0,
            &index,
        );
        let results = price(&swap);
        assert!(
            results.value.abs() < 1e-6,
            "swap {j}: NPV {}",
            results.value
        );
        let fair = swap.fair_rate(&results).unwrap();
        for (what, c, q) in [
            (
                "fixed leg",
                YearOnYearInflationSwap::fixed_leg_npv(&results).unwrap(),
                quantlib[0],
            ),
            (
                "YoY leg",
                YearOnYearInflationSwap::yoy_leg_npv(&results).unwrap(),
                quantlib[1],
            ),
            ("fair rate", fair, quantlib[2]),
        ] {
            assert_close(
                &format!("swap {j}: {what} vs QuantLib"),
                c,
                q,
                1e-10 * q.abs().max(1.0),
            );
        }
    }

    let (d, m, y, rate) = YY_DATA[3];
    for (k, quantlib) in (0..14).zip(AGED) {
        let from = nominal
            .reference_date()
            .checked_sub_period(months(k))
            .unwrap();
        let to = date(d, m, y).checked_sub_period(months(k)).unwrap();
        let npv = price(&yoy_swap(
            1_000_000.0,
            yoy_schedule(from, to),
            rate / 100.0,
            &index,
        ))
        .value;
        assert!(npv.abs() < 20000.0, "aged {k} months: NPV {npv}");
        assert_close(&format!("aged {k} months vs QuantLib"), npv, quantlib, 1e-6);
    }
}

/// A YoY swap on a flat 3% curve, extrapolated (the next two C++ tests).
fn flat_yoy_swap(nominal: Real) -> (YearOnYearInflationSwap, Arc<dyn YieldTermStructure>) {
    let eval = evaluation_date();
    let rpi = ukrpi_with_fixings();
    let maturity = date(13, Month::August, 2012);
    let mut curve = InterpolatedYoYInflationCurve::new(
        eval,
        vec![eval, maturity],
        vec![0.03, 0.03],
        Frequency::Monthly,
        bond_basis(),
        None,
    )
    .unwrap();
    curve.enable_extrapolation();
    let hy: Arc<dyn YoYInflationTermStructure> = Arc::new(curve);
    let iir = Arc::new(YoYInflationIndex::from_underlying(rpi, Some(hy)));
    let nominal_ts = nominal_term_structure();
    let swap = yoy_swap(
        nominal,
        yoy_schedule(nominal_ts.reference_date(), maturity),
        0.03,
        &iir,
    );
    (swap, nominal_ts)
}

/// C++ `testZeroBpsYoYInflationSwapFairRateAndSpread`.
#[test]
fn test_zero_bps_yoy_inflation_swap_fair_rate_and_spread() {
    let eval = evaluation_date();
    let (swap, nominal) = flat_yoy_swap(0.0);
    assert!(!swap.is_expired(eval).unwrap());
    let results = DiscountingSwapEngine::new(nominal, eval)
        .calculate(&swap)
        .unwrap();
    assert_eq!(results.leg_bps[0], 0.0);
    assert_eq!(results.leg_bps[1], 0.0);
    assert!(
        swap.fair_rate(&results)
            .unwrap_err()
            .to_string()
            .contains("result not available")
    );
    assert!(
        swap.fair_spread(&results)
            .unwrap_err()
            .to_string()
            .contains("result not available")
    );
}

/// C++ `testExpiredYoYInflationSwapFairRateAndSpread`.
#[test]
fn test_expired_yoy_inflation_swap_fair_rate_and_spread() {
    let (swap, nominal) = flat_yoy_swap(1_000_000.0);
    let later = date(13, Month::August, 2012)
        .checked_add_period(years(1))
        .unwrap();
    assert!(swap.is_expired(later).unwrap());
    let results = DiscountingSwapEngine::new(nominal, later)
        .calculate(&swap)
        .unwrap();
    assert!(
        swap.fair_rate(&results)
            .unwrap_err()
            .to_string()
            .contains("result not available")
    );
    assert!(
        swap.fair_spread(&results)
            .unwrap_err()
            .to_string()
            .contains("result not available")
    );
}

/// C++ `testPeriod`: inflation periods for every month from 1950 to 2050.
#[test]
fn test_period() {
    for year in 1950..2051 {
        for i in 1..=12 {
            let month = Month::from_number(i).unwrap();
            let d = date(1, month, year);
            let end_of = |m: Month| Date::end_of_month(date(1, m, year));
            assert_eq!(
                inflation_period(d, Frequency::Monthly).unwrap(),
                (d, end_of(month))
            );
            let quarter = (i - 1) / 3;
            let q_start = Month::from_number(quarter * 3 + 1).unwrap();
            let q_end = Month::from_number(quarter * 3 + 3).unwrap();
            assert_eq!(
                inflation_period(d, Frequency::Quarterly).unwrap(),
                (date(1, q_start, year), end_of(q_end))
            );
            let (s_start, s_end) = if i < 7 {
                (Month::January, Month::June)
            } else {
                (Month::July, Month::December)
            };
            assert_eq!(
                inflation_period(d, Frequency::Semiannual).unwrap(),
                (date(1, s_start, year), end_of(s_end))
            );
            assert_eq!(
                inflation_period(d, Frequency::Annual).unwrap(),
                (
                    date(1, Month::January, year),
                    date(31, Month::December, year)
                )
            );
        }
    }
}

/// UK RPI with C++'s fixings from November 2020 to March 2021.
fn cpi_test_index() -> ZeroInflationIndex {
    let index = UKRPI::default().into_zero_inflation();
    for (d, m, y, f) in [
        (1, Month::November, 2020, 293.5),
        (1, Month::December, 2020, 295.4),
        (1, Month::January, 2021, 294.6),
        (1, Month::February, 2021, 296.0),
        (1, Month::March, 2021, 296.9),
    ] {
        index.add_fixing(date(d, m, y), f, false).unwrap();
    }
    index
}

const CPI_EVAL: (i32, Month, i32) = (10, Month::February, 2022);

fn cpi_eval() -> Date {
    date(CPI_EVAL.0, CPI_EVAL.1, CPI_EVAL.2)
}

/// C++ `testCpiFlatInterpolation`.
#[test]
fn test_cpi_flat_interpolation() {
    let index = cpi_test_index();
    let lagged = |d| Cpi::lagged_fixing(&index, d, cpi_eval(), months(3), Flat).unwrap();
    assert_close(
        "February",
        lagged(date(10, Month::February, 2021)),
        293.5,
        1e-8,
    );
    assert_close("May", lagged(date(12, Month::May, 2021)), 296.0, 1e-8);
    assert_close("June", lagged(date(25, Month::June, 2021)), 296.9, 1e-8);
}

/// C++ `testCpiLinearInterpolation`.
#[test]
fn test_cpi_linear_interpolation() {
    let index = cpi_test_index();
    let lagged = |d| Cpi::lagged_fixing(&index, d, cpi_eval(), months(3), CpiLinear);
    assert_close(
        "February",
        lagged(date(10, Month::February, 2021)).unwrap(),
        293.5 * (19.0 / 28.0) + 295.4 * (9.0 / 28.0),
        1e-8,
    );
    assert_close(
        "May",
        lagged(date(12, Month::May, 2021)).unwrap(),
        296.0 * (20.0 / 31.0) + 296.9 * (11.0 / 31.0),
        1e-8,
    );
    // this would need April's fixing
    assert!(lagged(date(25, Month::June, 2021)).is_err());
    // but this is a special case
    assert_close(
        "June 1st",
        lagged(date(1, Month::June, 2021)).unwrap(),
        296.9,
        1e-8,
    );
}

/// C++ `testCpiAsIndexInterpolation` (`AsIndex` is deprecated and observes
/// as flat; C++ needs a curve even for past fixings, Rust does not).
#[test]
fn test_cpi_as_index_interpolation() {
    let today = cpi_eval();
    let curve: Arc<dyn ZeroInflationTermStructure> = Arc::new(
        InterpolatedZeroInflationCurve::new(
            today,
            vec![
                today.checked_sub_period(months(3)).unwrap(),
                today.checked_add_period(years(5)).unwrap(),
            ],
            vec![0.02, 0.02],
            Frequency::Monthly,
            DayCounter::new(Actual360::new()),
            None,
        )
        .unwrap(),
    );
    let index = cpi_test_index().clone_with_ts(Some(curve));
    let lagged =
        |d| Cpi::lagged_fixing(&index, d, today, months(3), CpiInterpolationType::AsIndex).unwrap();
    assert_close(
        "February",
        lagged(date(10, Month::February, 2021)),
        293.5,
        1e-8,
    );
    assert_close("May", lagged(date(12, Month::May, 2021)), 296.0, 1e-8);
    assert_close("June", lagged(date(25, Month::June, 2021)), 296.9, 1e-8);
}

fn quoted_yoy_test_index() -> YYUKRPI {
    let index = YYUKRPI::default();
    for (d, m, y, f) in [
        (1, Month::November, 2020, 0.02935),
        (1, Month::December, 2020, 0.02954),
        (1, Month::January, 2021, 0.02946),
        (1, Month::February, 2021, 0.02960),
        (1, Month::March, 2021, 0.02969),
    ] {
        index.add_fixing(date(d, m, y), f, false).unwrap();
    }
    index
}

/// C++ `testCpiYoYQuotedFlatInterpolation`.
#[test]
fn test_cpi_yoy_quoted_flat_interpolation() {
    let index = quoted_yoy_test_index();
    let lagged = |d| Cpi::lagged_yoy_rate(&index, d, cpi_eval(), months(3), Flat).unwrap();
    assert_close(
        "February",
        lagged(date(10, Month::February, 2021)),
        0.02935,
        1e-8,
    );
    assert_close("June", lagged(date(25, Month::June, 2021)), 0.02969, 1e-8);
}

/// C++ `testCpiYoYQuotedLinearInterpolation`.
#[test]
fn test_cpi_yoy_quoted_linear_interpolation() {
    let index = quoted_yoy_test_index();
    let lagged = |d| Cpi::lagged_yoy_rate(&index, d, cpi_eval(), months(3), CpiLinear);
    assert_close(
        "February",
        lagged(date(10, Month::February, 2021)).unwrap(),
        0.02935 * (19.0 / 28.0) + 0.02954 * (9.0 / 28.0),
        1e-8,
    );
    assert_close(
        "May",
        lagged(date(12, Month::May, 2021)).unwrap(),
        0.02960 * (20.0 / 31.0) + 0.02969 * (11.0 / 31.0),
        1e-8,
    );
    let error = lagged(date(25, Month::June, 2021)).unwrap_err().to_string();
    assert!(error.contains("Missing UK YY_RPI fixing"), "{error}");
    assert_close(
        "June 1st",
        lagged(date(1, Month::June, 2021)).unwrap(),
        0.02969,
        1e-8,
    );
}

fn ratio_yoy_test_index() -> YoYInflationIndex {
    let underlying = Arc::new(UKRPI::default().into_zero_inflation());
    for (d, m, y, f) in [
        (1, Month::November, 2019, 291.0),
        (1, Month::December, 2019, 291.9),
        (1, Month::January, 2020, 290.6),
        (1, Month::February, 2020, 292.0),
        (1, Month::March, 2020, 292.6),
        (1, Month::November, 2020, 293.5),
        (1, Month::December, 2020, 295.4),
        (1, Month::January, 2021, 294.6),
        (1, Month::February, 2021, 296.0),
        (1, Month::March, 2021, 296.9),
    ] {
        underlying.add_fixing(date(d, m, y), f, false).unwrap();
    }
    YoYInflationIndex::from_underlying(underlying, None)
}

/// C++ `testCpiYoYRatioFlatInterpolation`.
#[test]
fn test_cpi_yoy_ratio_flat_interpolation() {
    let index = ratio_yoy_test_index();
    let lagged = |d| Cpi::lagged_yoy_rate(&index, d, cpi_eval(), months(3), Flat).unwrap();
    assert_close(
        "February",
        lagged(date(10, Month::February, 2021)),
        293.5 / 291.0 - 1.0,
        1e-8,
    );
    assert_close(
        "June",
        lagged(date(25, Month::June, 2021)),
        296.9 / 292.6 - 1.0,
        1e-8,
    );
}

/// C++ `testCpiYoYRatioLinearInterpolation`: interpolate, then take the
/// ratio.
#[test]
fn test_cpi_yoy_ratio_linear_interpolation() {
    let index = ratio_yoy_test_index();
    let lagged = |d| Cpi::lagged_yoy_rate(&index, d, cpi_eval(), months(3), CpiLinear);
    assert_close(
        "February",
        lagged(date(10, Month::February, 2021)).unwrap(),
        (293.5 * (19.0 / 28.0) + 295.4 * (9.0 / 28.0))
            / (291.0 * (20.0 / 29.0) + 291.9 * (9.0 / 29.0))
            - 1.0,
        1e-8,
    );
    assert_close(
        "May",
        lagged(date(12, Month::May, 2021)).unwrap(),
        (296.0 * (20.0 / 31.0) + 296.9 * (11.0 / 31.0))
            / (292.0 * (20.0 / 31.0) + 292.6 * (11.0 / 31.0))
            - 1.0,
        1e-8,
    );
    let error = lagged(date(25, Month::June, 2021)).unwrap_err().to_string();
    assert!(error.contains("Missing UK RPI fixing"), "{error}");
    assert_close(
        "June 1st",
        lagged(date(1, Month::June, 2021)).unwrap(),
        296.9 / 292.6 - 1.0,
        1e-8,
    );
}

/// C++ `testExtrapolationRegression`: both bootstrapped curves extrapolate
/// to ten years; the values against QuantLib's.
#[test]
fn test_extrapolation_regression() {
    let eval = evaluation_date();
    let rpi = ukrpi_with_fixings();
    let mut zero = zero_curve(&rpi, eval, None);
    zero.enable_extrapolation();
    assert_close(
        "zero rate",
        zero.zero_rate_time(10.0, false).unwrap(),
        0.031438264924651335,
        1e-12,
    );

    let yoy = Arc::new(YoYInflationIndex::from_underlying(Arc::clone(&rpi), None));
    let mut curve = PiecewiseYoYInflationCurve::new(
        eval,
        rpi.last_fixing_date().unwrap(),
        YY_DATA[0].3 / 100.0,
        yoy.frequency(),
        bond_basis(),
        yoy_helpers(&yoy, eval),
        None,
        Linear,
    )
    .unwrap();
    curve.enable_extrapolation();
    assert_close(
        "YoY rate",
        curve.yoy_rate_time(10.0, false).unwrap(),
        0.033091814967076971,
        1e-12,
    );
}

/// Which bootstrap the month-start regression tests run.
#[derive(Debug, Clone, Copy)]
enum Bootstrap {
    Iterative,
    Global,
}

/// Bootstraps a zero inflation curve with `bootstrap` on each evaluation
/// date from `from` to `to`, with helpers from `start(eval)` over `tenors`;
/// returns the dates on which it failed (C++'s month-start regression
/// tests).
#[expect(
    clippy::too_many_arguments,
    reason = "the regression tests' conventions"
)]
fn month_start_failures(
    make_index: impl Fn() -> ZeroInflationIndex,
    fixings: &[(i32, Month, i32, Real)],
    tenors: &[(Period, Rate)],
    calendar: &Calendar,
    observation_lag: Period,
    convention: BusinessDayConvention,
    interpolation: CpiInterpolationType,
    base_date: Date,
    start: impl Fn(Date) -> Date,
    (from, to): (Date, Date),
    bootstrap: Bootstrap,
) -> Vec<Date> {
    let mut failures = Vec::new();
    let mut eval = from;
    while eval <= to {
        let index = Arc::new(make_index());
        for &(d, m, y, f) in fixings {
            index.add_fixing(date(d, m, y), f, false).unwrap();
        }
        let start_date = start(eval);
        let helpers: Vec<Arc<dyn BootstrapHelper<dyn ZeroInflationTermStructure>>> = tenors
            .iter()
            .map(|&(tenor, rate)| {
                Arc::new(
                    ZeroCouponInflationSwapHelper::new(
                        quote(rate),
                        observation_lag,
                        Some(start_date),
                        start_date.checked_add_period(tenor).unwrap(),
                        calendar.clone(),
                        convention,
                        bond_basis(),
                        Arc::clone(&index),
                        interpolation,
                        PillarChoice::LastRelevantDate,
                        None,
                        eval,
                    )
                    .unwrap(),
                ) as Arc<dyn BootstrapHelper<dyn ZeroInflationTermStructure>>
            })
            .collect();
        let curve = match bootstrap {
            Bootstrap::Iterative => PiecewiseZeroInflationCurve::new(
                eval,
                base_date,
                Frequency::Monthly,
                bond_basis(),
                helpers,
                None,
                Linear,
            ),
            Bootstrap::Global => PiecewiseZeroInflationCurve::with_global_bootstrap(
                eval,
                base_date,
                Frequency::Monthly,
                bond_basis(),
                helpers,
                None,
                1.0e-14,
                Linear,
                &GlobalBootstrap::new(),
            ),
        };
        let ok = curve.and_then(|c| c.zero_rate(eval.checked_add_period(years(1))?, false));
        if ok.is_err() {
            failures.push(eval);
        }
        eval += 1;
    }
    failures
}

const US_CPI_FIXINGS: [(i32, Month, i32, Real); 15] = [
    (1, Month::January, 2025, 309.685),
    (1, Month::February, 2025, 310.326),
    (1, Month::March, 2025, 311.054),
    (1, Month::April, 2025, 311.538),
    (1, Month::May, 2025, 311.862),
    (1, Month::June, 2025, 312.104),
    (1, Month::July, 2025, 312.332),
    (1, Month::August, 2025, 312.558),
    (1, Month::September, 2025, 312.816),
    (1, Month::October, 2025, 313.025),
    (1, Month::November, 2025, 313.314),
    (1, Month::December, 2025, 313.580),
    (1, Month::January, 2026, 314.012),
    (1, Month::February, 2026, 314.382),
    (1, Month::March, 2026, 314.715),
];

fn us_cpi_tenors(with_13m: bool) -> Vec<(Period, Rate)> {
    let mut tenors = vec![
        (months(3), 0.0285),
        (months(4), 0.0268),
        (months(5), 0.0252),
        (months(6), 0.0241),
        (months(7), 0.0237),
        (months(8), 0.0232),
        (months(9), 0.0229),
        (months(10), 0.0225),
        (months(11), 0.0223),
        (years(1), 0.0221),
    ];
    if with_13m {
        tenors.push((months(13), 0.0220));
    }
    tenors.extend([
        (months(18), 0.0230),
        (years(2), 0.0238),
        (years(5), 0.0245),
        (years(10), 0.0252),
        (years(30), 0.0260),
    ]);
    tenors
}

fn february_2026() -> (Date, Date) {
    (
        date(1, Month::February, 2026),
        date(28, Month::February, 2026),
    )
}

/// US CPI with linear observation bootstrapped with `bootstrap` on every
/// day of February 2026.
fn us_cpi_linear_failures(bootstrap: Bootstrap) -> Vec<Date> {
    let calendar = Calendar::new(UnitedStates::new(UnitedStatesMarket::GovernmentBond));
    month_start_failures(
        || USCPI::default().into_zero_inflation(),
        &US_CPI_FIXINGS[..12],
        &us_cpi_tenors(false),
        &calendar,
        months(3),
        ModifiedFollowing,
        CpiLinear,
        date(1, Month::November, 2025),
        |eval| {
            calendar
                .advance(
                    eval,
                    2,
                    TimeUnit::Days,
                    BusinessDayConvention::Following,
                    false,
                )
                .unwrap()
        },
        february_2026(),
        bootstrap,
    )
}

/// C++ `testUsCpiLinearBootstrapAtMonthStart` (issue 2454).
#[test]
fn test_us_cpi_linear_bootstrap_at_month_start() {
    let failures = us_cpi_linear_failures(Bootstrap::Iterative);
    assert!(failures.is_empty(), "failed on {failures:?}");
}

/// C++ `testUsCpiLinearGlobalBootstrapAtMonthStart`: the global bootstrap
/// fits helpers sharing a pillar as separate errors.
#[test]
fn test_us_cpi_linear_global_bootstrap_at_month_start() {
    let failures = us_cpi_linear_failures(Bootstrap::Global);
    assert!(failures.is_empty(), "failed on {failures:?}");
}

/// C++ `testEuHicpFlatBootstrapAtMonthStart`, with both bootstraps.
#[test]
fn test_eu_hicp_flat_bootstrap_at_month_start() {
    let calendar = Calendar::new(Target::new());
    let fixings = [
        (1, Month::January, 2025, 126.42),
        (1, Month::February, 2025, 126.81),
        (1, Month::March, 2025, 127.19),
        (1, Month::April, 2025, 127.51),
        (1, Month::May, 2025, 127.62),
        (1, Month::June, 2025, 127.85),
        (1, Month::July, 2025, 127.23),
        (1, Month::August, 2025, 127.58),
        (1, Month::September, 2025, 128.07),
        (1, Month::October, 2025, 128.41),
        (1, Month::November, 2025, 128.62),
        (1, Month::December, 2025, 128.89),
    ];
    let tenors = [
        (years(1), 0.0182),
        (years(2), 0.0178),
        (years(3), 0.0185),
        (years(4), 0.0188),
        (years(5), 0.0190),
        (years(7), 0.0195),
        (years(10), 0.0201),
        (years(15), 0.0210),
        (years(20), 0.0218),
        (years(30), 0.0229),
    ];
    for bootstrap in [Bootstrap::Iterative, Bootstrap::Global] {
        let failures = month_start_failures(
            || EUHICPXT::default().into_zero_inflation(),
            &fixings,
            &tenors,
            &calendar,
            months(3),
            ModifiedFollowing,
            Flat,
            date(1, Month::December, 2025),
            |eval| {
                calendar
                    .advance(
                        eval,
                        2,
                        TimeUnit::Days,
                        BusinessDayConvention::Following,
                        false,
                    )
                    .unwrap()
            },
            february_2026(),
            bootstrap,
        );
        assert!(failures.is_empty(), "{bootstrap:?}: failed on {failures:?}");
    }
}

/// C++ `testUkRpiFlatBootstrapAtMonthStart`, with both bootstraps.
#[test]
fn test_uk_rpi_flat_bootstrap_at_month_start() {
    let fixings = [
        (1, Month::January, 2025, 378.2),
        (1, Month::February, 2025, 379.1),
        (1, Month::March, 2025, 380.3),
        (1, Month::April, 2025, 381.5),
        (1, Month::May, 2025, 382.0),
        (1, Month::June, 2025, 382.4),
        (1, Month::July, 2025, 381.8),
        (1, Month::August, 2025, 382.1),
        (1, Month::September, 2025, 383.0),
        (1, Month::October, 2025, 383.5),
        (1, Month::November, 2025, 383.9),
        (1, Month::December, 2025, 384.2),
    ];
    let tenors = [
        (years(1), 0.0335),
        (years(2), 0.0328),
        (years(3), 0.0322),
        (years(5), 0.0318),
        (years(7), 0.0316),
        (years(10), 0.0315),
        (years(15), 0.0320),
        (years(20), 0.0325),
        (years(30), 0.0330),
        (years(50), 0.0332),
    ];
    for bootstrap in [Bootstrap::Iterative, Bootstrap::Global] {
        let failures = month_start_failures(
            || UKRPI::default().into_zero_inflation(),
            &fixings,
            &tenors,
            &uk(),
            months(2),
            ModifiedFollowing,
            Flat,
            date(1, Month::December, 2025),
            |eval| eval,
            february_2026(),
            bootstrap,
        );
        assert!(failures.is_empty(), "{bootstrap:?}: failed on {failures:?}");
    }
}

/// C++ `testPillarCollisionWithDifferentMonthLengths`: T+0 helpers with a
/// 13-month tenor bootstrap on every day of February and March 2026.
#[test]
fn test_pillar_collision_with_different_month_lengths() {
    let failures = month_start_failures(
        || USCPI::default().into_zero_inflation(),
        &US_CPI_FIXINGS,
        &us_cpi_tenors(true),
        &Calendar::new(NullCalendar::new()),
        months(3),
        Unadjusted,
        CpiLinear,
        date(1, Month::November, 2025),
        |eval| eval,
        (date(1, Month::February, 2026), date(31, Month::March, 2026)),
        Bootstrap::Iterative,
    );
    assert!(failures.is_empty(), "failed on {failures:?}");
}

/// The ZC helpers on the C++ quotes shifted by `shift`.
fn shifted_zc_helpers(
    rpi: &Arc<ZeroInflationIndex>,
    eval: Date,
    shift: Rate,
) -> Vec<Arc<dyn BootstrapHelper<dyn ZeroInflationTermStructure>>> {
    ZC_DATA
        .iter()
        .map(|&(d, m, y, rate)| {
            Arc::new(
                ZeroCouponInflationSwapHelper::new(
                    quote(rate / 100.0 + shift),
                    months(3),
                    None,
                    date(d, m, y),
                    uk(),
                    ModifiedFollowing,
                    bond_basis(),
                    Arc::clone(rpi),
                    Flat,
                    PillarChoice::LastRelevantDate,
                    None,
                    eval,
                )
                .unwrap(),
            ) as Arc<dyn BootstrapHelper<dyn ZeroInflationTermStructure>>
        })
        .collect()
}

/// The piecewise zero-inflation curve's accessors, re-bootstrap and
/// seasonality (Rust-only).
#[test]
fn test_piecewise_zero_inflation_curve_accessors() {
    let eval = evaluation_date();
    let rpi = ukrpi_with_fixings();
    let mut curve = zero_curve(&rpi, eval, None);

    // the grid: the base date, then one pillar per helper
    let nodes = curve.nodes();
    assert_eq!(nodes.len(), ZC_DATA.len() + 1);
    assert_eq!(curve.dates(), nodes.iter().map(|n| n.0).collect::<Vec<_>>());
    assert_eq!(curve.rates(), nodes.iter().map(|n| n.1).collect::<Vec<_>>());
    assert_eq!(curve.data(), curve.rates());
    assert_eq!(curve.dates()[0], curve.base_date());
    let dc = bond_basis();
    for (&d, &t) in curve.dates().iter().zip(curve.times()) {
        assert_close("pillar time", t, dc.year_fraction(eval, d), 1e-15);
    }
    assert_eq!(BootstrappableCurve::dates(&curve), curve.dates());
    assert_eq!(BootstrappableCurve::times(&curve), curve.times());
    assert_eq!(BootstrappableCurve::data(&curve), curve.data());
    assert!(!curve.interpolator_is_global());
    assert_eq!(curve.interpolator_required_points(), 2);
    assert_eq!(curve.settlement_days(), None);
    assert!(curve.base_rate().is_err());

    assert!(!curve.allows_extrapolation());
    curve.enable_extrapolation();
    assert!(curve.allows_extrapolation());
    curve.disable_extrapolation();
    assert!(!curve.allows_extrapolation());

    // re-bootstrapping on shifted quotes gives the curve built on them
    let mut shifted = shifted_zc_helpers(&rpi, eval, 0.001);
    let expected = PiecewiseZeroInflationCurve::new(
        eval,
        rpi.last_fixing_date().unwrap(),
        Frequency::Monthly,
        bond_basis(),
        shifted_zc_helpers(&rpi, eval, 0.001),
        None,
        Linear,
    )
    .unwrap();
    curve
        .rebootstrap_with_initial(&mut shifted, &IterativeBootstrap::default())
        .unwrap();
    for ((d, r), (_, e)) in curve.nodes().into_iter().zip(expected.nodes()) {
        assert_close(&format!("re-bootstrapped node {d}"), r, e, 1e-12);
    }
    assert!((curve.rates()[5] - zero_curve(&rpi, eval, None).rates()[5]).abs() > 1e-4);

    // a seasonality set afterwards prices as one given at construction
    let factors = || -> Option<Arc<dyn Seasonality>> {
        Some(Arc::new(
            MultiplicativePriceSeasonality::new(
                date(31, Month::January, 2007),
                Frequency::Monthly,
                SEASONALITY_FACTORS.to_vec(),
            )
            .unwrap(),
        ))
    };
    let mut later = zero_curve(&rpi, eval, None);
    later
        .set_seasonality(factors(), &mut zc_helpers(&rpi, eval))
        .unwrap();
    assert!(later.seasonality().is_some());
    let at_construction = zero_curve(&rpi, eval, factors());
    let fixing = |c: PiecewiseZeroInflationCurve<Linear>| {
        let ts: Arc<dyn ZeroInflationTermStructure> = Arc::new(c);
        rpi.clone_with_ts(Some(ts))
            .fixing(date(14, Month::August, 2013), eval, true)
            .unwrap()
    };
    let (later, at_construction, plain) = (
        fixing(later),
        fixing(at_construction),
        fixing(zero_curve(&rpi, eval, None)),
    );
    assert_close("seasonal fixing", later, at_construction, 1e-12);
    assert!((later - plain).abs() > 1e-3);
}

/// The piecewise year-on-year curve's accessors (Rust-only).
#[test]
fn test_piecewise_yoy_inflation_curve_accessors() {
    let eval = evaluation_date();
    let rpi = ukrpi_with_fixings();
    let iir = Arc::new(YoYInflationIndex::from_underlying(Arc::clone(&rpi), None));
    let mut curve = PiecewiseYoYInflationCurve::new(
        eval,
        rpi.last_fixing_date().unwrap(),
        YY_DATA[0].3 / 100.0,
        iir.frequency(),
        bond_basis(),
        yoy_helpers(&iir, eval),
        None,
        Linear,
    )
    .unwrap();
    let nodes = curve.nodes();
    assert_eq!(nodes.len(), YY_DATA.len() + 1);
    assert_eq!(curve.dates(), nodes.iter().map(|n| n.0).collect::<Vec<_>>());
    assert_eq!(curve.rates(), nodes.iter().map(|n| n.1).collect::<Vec<_>>());
    assert_eq!(curve.data(), curve.rates());
    // the first node is the base rate
    assert_close("base rate", curve.base_rate().unwrap(), 0.0295, 1e-15);
    assert_eq!(curve.rates()[0], curve.base_rate().unwrap());
    let dc = bond_basis();
    for (&d, &t) in curve.dates().iter().zip(curve.times()) {
        assert_close("pillar time", t, dc.year_fraction(eval, d), 1e-15);
    }
    assert_eq!(BootstrappableCurve::dates(&curve), curve.dates());
    assert_eq!(BootstrappableCurve::times(&curve), curve.times());
    assert_eq!(BootstrappableCurve::data(&curve), curve.data());
    assert!(!curve.interpolator_is_global());
    assert_eq!(curve.interpolator_required_points(), 2);
    assert_eq!(curve.settlement_days(), None);
    assert!(curve.seasonality().is_none());

    assert!(!curve.allows_extrapolation());
    curve.enable_extrapolation();
    assert!(curve.allows_extrapolation());
    curve.disable_extrapolation();
    assert!(!curve.allows_extrapolation());

    let seasonality: Arc<dyn Seasonality> = Arc::new(
        MultiplicativePriceSeasonality::new(
            date(31, Month::January, 2007),
            Frequency::Monthly,
            SEASONALITY_FACTORS.to_vec(),
        )
        .unwrap(),
    );
    // yearly factors cancel in year-on-year rates: the re-bootstrap leaves
    // the nodes where they were
    let before = curve.nodes();
    curve
        .set_seasonality(Some(seasonality), &mut yoy_helpers(&iir, eval))
        .unwrap();
    assert!(curve.seasonality().is_some());
    for ((d, r), (_, e)) in curve.nodes().into_iter().zip(before) {
        assert_close(&format!("seasonal node {d}"), r, e, 1e-12);
    }

    // re-bootstrapping on shifted quotes gives the curve built on them
    let shifted = |iir: &Arc<YoYInflationIndex>| -> Vec<Arc<dyn BootstrapHelper<dyn YoYInflationTermStructure>>> {
        YY_DATA
            .iter()
            .map(|&(d, m, y, rate)| {
                Arc::new(
                    YearOnYearInflationSwapHelper::new(
                        quote(rate / 100.0 + 0.001),
                        months(2),
                        None,
                        date(d, m, y),
                        uk(),
                        ModifiedFollowing,
                        bond_basis(),
                        Arc::clone(iir),
                        Flat,
                        nominal_term_structure(),
                        PillarChoice::LastRelevantDate,
                        None,
                        eval,
                    )
                    .unwrap(),
                ) as Arc<dyn BootstrapHelper<dyn YoYInflationTermStructure>>
            })
            .collect()
    };
    let expected = PiecewiseYoYInflationCurve::new(
        eval,
        rpi.last_fixing_date().unwrap(),
        YY_DATA[0].3 / 100.0,
        iir.frequency(),
        bond_basis(),
        shifted(&iir),
        None,
        Linear,
    )
    .unwrap();
    let before = curve.rates()[5];
    curve
        .rebootstrap_with_initial(&mut shifted(&iir), &IterativeBootstrap::default())
        .unwrap();
    for ((d, r), (_, e)) in curve.nodes().into_iter().zip(expected.nodes()) {
        assert_close(&format!("re-bootstrapped node {d}"), r, e, 1e-12);
    }
    assert!((curve.rates()[5] - before).abs() > 1e-4);
}

/// The swaps' fixed legs and expiry, and the YoY swap's fair spread off
/// the market (Rust-only): a swap at its fair spread is worth nothing.
#[test]
fn test_inflation_swap_legs_fair_spread_and_expiry() {
    let eval = evaluation_date();
    let rpi = ukrpi_with_fixings();
    let maturity = date(13, Month::August, 2012);
    let mut curve = InterpolatedYoYInflationCurve::new(
        eval,
        vec![eval, maturity],
        vec![0.03, 0.03],
        Frequency::Monthly,
        bond_basis(),
        None,
    )
    .unwrap();
    curve.enable_extrapolation();
    let hy: Arc<dyn YoYInflationTermStructure> = Arc::new(curve);
    let iir = Arc::new(YoYInflationIndex::from_underlying(
        Arc::clone(&rpi),
        Some(hy),
    ));
    let nominal = nominal_term_structure();
    let schedule = yoy_schedule(nominal.reference_date(), maturity);
    let swap = |spread: Rate| {
        YearOnYearInflationSwap::new(YearOnYearInflationSwapTerms {
            swap_type: SwapType::Payer,
            nominal: 1_000_000.0,
            fixed_schedule: schedule.clone(),
            fixed_rate: 0.035,
            fixed_day_count: bond_basis(),
            yoy_schedule: schedule.clone(),
            yoy_index: Arc::clone(&iir),
            observation_lag: months(2),
            interpolation: Flat,
            spread,
            yoy_day_count: bond_basis(),
            payment_calendar: uk(),
            payment_convention: ModifiedFollowing,
        })
        .unwrap()
    };
    let engine = DiscountingSwapEngine::new(Arc::clone(&nominal), eval);
    let off_market = swap(0.001);
    assert_eq!(off_market.fixed_leg().len(), schedule.len() - 1);
    let results = engine.calculate(&off_market).unwrap();
    assert!(results.value.abs() > 1000.0);
    let fair_spread = off_market.fair_spread(&results).unwrap();
    // both legs share their schedule and day counter, so the fair spread
    // is the fixed rate less the flat 3% YoY rate
    assert!(
        (fair_spread - 0.005).abs() < 1e-12,
        "fair spread {fair_spread}"
    );
    let at_fair = engine.calculate(&swap(fair_spread)).unwrap();
    assert!(
        at_fair.value.abs() < 1e-6,
        "NPV at the fair spread {}",
        at_fair.value
    );

    // the zero-coupon swap: one fixed flow, alive until it is paid
    let curve = Arc::new(zero_curve(&rpi, eval, None));
    let hz: Arc<dyn ZeroInflationTermStructure> = curve;
    let ii = Arc::new(rpi.clone_with_ts(Some(hz)));
    let zc = zc_swap(&ii, eval, maturity, 0.03);
    assert_eq!(zc.fixed_leg().len(), 1);
    let paid = zc.fixed_leg()[0].date();
    assert!(!zc.is_expired(eval).unwrap());
    assert!(!zc.is_expired(paid - 1).unwrap());
    assert!(zc.is_expired(paid).unwrap());
}

/// The pillar of an interpolated helper's last relevant date (Rust-only):
/// the node with the larger interpolation weight at maturity, as in C++.
/// In a 31-day month, the 16th is still nearer the left node (15/31) and
/// the 17th nearer the right one.
#[test]
fn test_interpolated_helper_pillar_at_mid_month() {
    let eval = evaluation_date();
    let rpi = ukrpi_with_fixings();
    let pillar = |maturity: Date| {
        ZeroCouponInflationSwapHelper::new(
            quote(0.03),
            months(3),
            None,
            maturity,
            uk(),
            ModifiedFollowing,
            bond_basis(),
            Arc::clone(&rpi),
            CpiLinear,
            PillarChoice::LastRelevantDate,
            None,
            eval,
        )
        .unwrap()
        .pillar_date()
    };
    assert_eq!(
        pillar(date(16, Month::January, 2012)),
        date(1, Month::October, 2011)
    );
    assert_eq!(
        pillar(date(17, Month::January, 2012)),
        date(1, Month::November, 2011)
    );
}

/// Piecewise curves on a global interpolator (Rust-only): the bootstrap
/// iterates until every helper reprices, as C++'s does for interpolators
/// whose nodes all move together.
#[test]
fn test_piecewise_inflation_curves_on_cubic() {
    use rustingale_math::interpolations::Cubic;
    let eval = evaluation_date();
    let rpi = ukrpi_with_fixings();
    let helpers = zc_helpers(&rpi, eval);
    let zero = PiecewiseZeroInflationCurve::new(
        eval,
        rpi.last_fixing_date().unwrap(),
        Frequency::Monthly,
        bond_basis(),
        helpers.clone(),
        None,
        Cubic::default(),
    )
    .unwrap();
    assert!(zero.interpolator_is_global());
    for (i, h) in helpers.iter().enumerate() {
        let error = h.quote_error(&zero).unwrap();
        assert!(error.abs() < 1e-12, "zero helper {i}: {error:e}");
    }

    let iir = Arc::new(YoYInflationIndex::from_underlying(Arc::clone(&rpi), None));
    let helpers = yoy_helpers(&iir, eval);
    let yoy = PiecewiseYoYInflationCurve::new(
        eval,
        rpi.last_fixing_date().unwrap(),
        YY_DATA[0].3 / 100.0,
        iir.frequency(),
        bond_basis(),
        helpers.clone(),
        None,
        Cubic::default(),
    )
    .unwrap();
    assert!(yoy.interpolator_is_global());
    for (i, h) in helpers.iter().enumerate() {
        let error = h.quote_error(&yoy).unwrap();
        assert!(error.abs() < 1e-12, "YoY helper {i}: {error:e}");
    }
}
