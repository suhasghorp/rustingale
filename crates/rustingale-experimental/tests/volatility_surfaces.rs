//! Volatility curves, surfaces and no-arbitrage SABR smiles against
//! QuantLib, which has no test of its own for them
//! (`ql/experimental/volatility/`). Expected values come from
//! `tools/quantlib-defects/volatility_surfaces.cpp`.

use std::sync::Arc;

use rustingale_core::{Compounding, Quote, Rate, Real, Result, SimpleQuote, Time, Volatility};
use rustingale_experimental::{
    AbcdAtmVolCurve, BlackAtmVolCurve, BlackVolSurface, EquityFxVolSurface, InterestRateVolSurface,
    NoArbSabrFit, NoArbSabrInterpolatedSmileSection, NoArbSabrSwaptionVolatilityCube,
    SabrVolSurface, VolatilityCube,
};
use rustingale_indexes::ibor::Euribor;
use rustingale_indexes::swap::EuriborSwapIsdaFixA;
use rustingale_indexes::{IborIndex, InterestRateIndex, SwapIndex};
use rustingale_math::interpolations::Extrapolator;
use rustingale_termstructures::volatility::swaption::{SwaptionAtmStrikeProvider, XabrCubeConfig};
use rustingale_termstructures::volatility::{
    BlackConstantVol, BlackVolTermStructure, ConstantSwaptionVolatility, FlatSmileSection,
    SmileSection, SwaptionVolatilityStructure, VolatilityTermStructure,
};
use rustingale_termstructures::yields::FlatForward;
use rustingale_termstructures::{TermStructure, VolatilityType, YieldTermStructure};
use rustingale_time::calendars::target::Target;
use rustingale_time::daycounters::Actual365Fixed;
use rustingale_time::{
    BusinessDayConvention, Calendar, Date, DayCounter, Frequency, Month, Period, TimeUnit,
};

const FOLLOWING: BusinessDayConvention = BusinessDayConvention::Following;

fn date(d: i32, m: Month, y: i32) -> Date {
    Date::new(d, m, y).unwrap()
}

fn today() -> Date {
    date(15, Month::May, 2023)
}

fn months(n: i32) -> Period {
    Period::new(n, TimeUnit::Months)
}

fn years(n: i32) -> Period {
    Period::new(n, TimeUnit::Years)
}

fn act365() -> DayCounter {
    DayCounter::new(Actual365Fixed::new())
}

fn target() -> Calendar {
    Calendar::new(Target::new())
}

fn check(calculated: Real, expected: Real, tolerance: Real, what: &str) {
    assert!(
        (calculated - expected).abs() < tolerance,
        "{what}: calculated {calculated}, expected {expected}"
    );
}

fn abcd_curve(included: Option<&[bool]>) -> AbcdAtmVolCurve {
    AbcdAtmVolCurve::new(
        today(),
        target(),
        vec![
            months(6),
            years(1),
            years(2),
            years(3),
            years(5),
            years(7),
            years(10),
        ],
        &[0.20, 0.225, 0.23, 0.22, 0.2, 0.18, 0.165],
        included,
        FOLLOWING,
        act365(),
    )
    .unwrap()
}

#[test]
fn abcd_curve_matches_quantlib() {
    let curve = abcd_curve(None);
    check(curve.a(), 0.0306087271897228, 1e-6, "a");
    check(curve.b(), 0.286528984992372, 1e-6, "b");
    check(curve.c(), 0.902160231462986, 1e-6, "c");
    check(curve.d(), 0.121050390257233, 1e-6, "d");
    check(curve.rms_error().unwrap(), 0.00143826400949312, 1e-9, "rms");
    check(curve.max_error().unwrap(), 0.00250041887333113, 1e-7, "max");
    for (&k, expected) in curve.k().iter().zip([
        0.996855783064424,
        1.00698627551113,
        0.995302904034502,
        0.994547813303537,
        1.01266037557683,
        0.995984876305043,
        0.997540040900678,
    ]) {
        check(k, expected, 1e-7, "k");
    }
    for (t, vol, variance) in [
        (0.504109589041096, 0.2, 0.0201643835616438),
        (0.75, 0.21473949343887, 0.0345847875317869),
        (1.5, 0.231519335040499, 0.0804018037463925),
        (4.0, 0.209502422234591, 0.175565059688644),
        (9.0, 0.169117617905862, 0.257406918175378),
    ] {
        check(curve.atm_vol_time(t, false).unwrap(), vol, 1e-7, "vol");
        check(
            curve.atm_variance_time(t, false).unwrap(),
            variance,
            1e-7,
            "variance",
        );
    }
    check(
        curve.atm_vol_tenor(months(18), false).unwrap(),
        0.23154095946819,
        1e-7,
        "18M",
    );
    assert_eq!(curve.option_tenors().len(), curve.option_dates().len());
    assert_eq!(curve.max_date(), *curve.option_dates().last().unwrap());
}

#[test]
fn abcd_curve_goes_beyond_the_fitted_volatilities() {
    // QuantLib has no volatility before the first fitted tenor or after the
    // last, even when asked to extrapolate
    let curve = abcd_curve(None);
    let first = curve.option_times()[0];
    let at = |t| curve.atm_vol_time(t, true).unwrap();
    check(at(first - 1e-7), at(first), 1e-7, "before the first");
    check(at(11.0), at(10.011), 5e-3, "after the last");
    assert!(at(0.01) > 0.1 && at(0.01) < at(first));
    assert!(curve.atm_vol_time(11.0, false).is_err());
    assert!(curve.atm_vol_time(-0.1, true).is_err());

    let partial = abcd_curve(Some(&[true, true, false, true, true, true, false]));
    check(partial.a(), 0.0227281038893929, 1e-6, "a");
    check(partial.c(), 0.944655148824794, 1e-6, "c");
    check(
        partial.rms_error().unwrap(),
        0.00155900136945056,
        1e-8,
        "rms",
    );
    check(
        partial.atm_vol_tenor(years(2), false).unwrap(),
        0.231436458694835,
        1e-7,
        "2Y",
    );
    assert_eq!(
        partial.fitted_option_tenors(),
        [months(6), years(1), years(3), years(5), years(7)]
    );
    // within the curve's range, but beyond the fit
    assert!(partial.atm_vol_tenor(years(10), false).unwrap() > 0.15);
}

#[test]
fn abcd_curve_checks_its_input() {
    let curve = |tenors: Vec<Period>, vols: &[Real], included: Option<&[bool]>| {
        AbcdAtmVolCurve::new(
            today(),
            target(),
            tenors,
            vols,
            included,
            FOLLOWING,
            act365(),
        )
    };
    assert!(curve(vec![], &[], None).is_err());
    assert!(curve(vec![years(1)], &[0.2, 0.2], None).is_err());
    assert!(curve(vec![months(0), years(1)], &[0.2, 0.2], None).is_err());
    assert!(curve(vec![years(2), years(1)], &[0.2, 0.2], None).is_err());
    assert!(curve(vec![years(1), years(2)], &[0.2, 0.2], Some(&[true])).is_err());
    assert!(curve(vec![years(1), years(2)], &[0.2, 0.2], Some(&[false, false])).is_err());
}

fn forwarding() -> Arc<dyn YieldTermStructure> {
    Arc::new(
        FlatForward::new(
            today(),
            0.03,
            act365(),
            Compounding::Continuous,
            Frequency::Annual,
        )
        .unwrap(),
    )
}

fn euribor(tenor: Period) -> Arc<IborIndex> {
    Arc::new(
        Euribor::with_forwarding(tenor, Some(forwarding()))
            .unwrap()
            .into_ibor(),
    )
}

const RATE_SPREADS: [Real; 7] = [-0.015, -0.01, -0.005, 0.0, 0.005, 0.01, 0.02];

fn sabr_surface(index_tenor: Period) -> SabrVolSurface {
    SabrVolSurface::new(
        euribor(index_tenor),
        Arc::new(abcd_curve(None)),
        &[years(1), years(3), years(7)],
        RATE_SPREADS.to_vec(),
        vec![
            vec![0.09, 0.05, 0.02, 0.0, -0.005, -0.004, 0.003],
            vec![0.07, 0.04, 0.015, 0.0, -0.008, -0.01, -0.006],
            vec![0.05, 0.03, 0.012, 0.0, -0.007, -0.011, -0.012],
        ],
    )
    .unwrap()
}

#[test]
fn sabr_surface_matches_quantlib() {
    let surface = sabr_surface(months(6));
    for (tenor, option_date, atm, vols, atm_vol, first_spread) in [
        (
            years(1),
            date(15, Month::May, 2024),
            0.0298151434185683,
            [
                0.381431035546626,
                0.272648093193948,
                0.226012511260778,
                0.220000545724324,
                0.245182116003693,
            ],
            0.226443640553703,
            0.09,
        ),
        (
            years(2),
            date(15, Month::May, 2025),
            0.0298139150672486,
            [
                0.365265738375937,
                0.272315204591802,
                0.230662694759286,
                0.222024640642088,
                0.241571712739466,
            ],
            0.231091952424265,
            0.0799862825788752,
        ),
        (
            months(30),
            date(13, Month::November, 2025),
            0.0298114585667748,
            [
                0.35121789030877,
                0.265752256224765,
                0.226133629081543,
                0.216566282407285,
                0.23406180480355,
            ],
            0.226566590291937,
            0.0749931412894376,
        ),
    ] {
        assert_eq!(surface.option_date_from_tenor(tenor).unwrap(), option_date);
        let section = surface.smile_section(option_date, false).unwrap();
        assert_eq!(section.exercise_date(), Some(option_date));
        check(section.atm_level().unwrap(), atm, 1e-14, "forward");
        for (strike, vol) in [0.01, 0.02, 0.03, 0.04, 0.06].into_iter().zip(vols) {
            check(section.volatility(strike).unwrap(), vol, 2e-6, "smile");
        }
        let calculated = surface.atm_vol(option_date, false).unwrap();
        check(calculated, atm_vol, 1e-6, "at the money");
        let time = surface.time_from_reference(option_date);
        check(
            surface.atm_variance_time(time, false).unwrap(),
            calculated * calculated * time,
            1e-12,
            "at-the-money variance",
        );
        let spreads = surface.volatility_spreads(option_date).unwrap();
        check(spreads[0], first_spread, 1e-14, "spread");
    }
}

#[test]
fn sabr_smiles_are_those_of_the_option_date() {
    let surface = sabr_surface(months(6));
    // QuantLib takes the 17th, counted on the calendar
    let section = surface.smile_section_tenor(months(30), false).unwrap();
    assert_eq!(
        section.exercise_date(),
        Some(date(13, Month::November, 2025))
    );
    // QuantLib takes the day before: 365 times 3/365 is less than 3
    let option_date = date(18, Month::May, 2023);
    let section = surface.smile_section(option_date, false).unwrap();
    assert_eq!(section.exercise_date(), Some(option_date));
    // no fixing on a Saturday
    assert!(
        surface
            .smile_section(date(20, Month::May, 2023), false)
            .is_err()
    );
    assert!(surface.smile_section_tenor(years(12), false).is_err());
}

#[test]
fn sabr_surface_checks_its_input() {
    let surface = |tenors: &[Period], strikes: &[Real], vols: &[&[Real]]| {
        SabrVolSurface::new(
            euribor(months(6)),
            Arc::new(abcd_curve(None)),
            tenors,
            strikes.to_vec(),
            vols.iter().map(|row| row.to_vec()).collect(),
        )
    };
    let flat: &[Real] = &[0.0, 0.0];
    assert!(surface(&[years(1)], &[-0.01, 0.01], &[flat]).is_ok());
    assert!(surface(&[], &[-0.01, 0.01], &[]).is_err());
    assert!(surface(&[years(1)], &[0.01], &[&[0.0]]).is_err());
    assert!(surface(&[years(1)], &[0.01, -0.01], &[flat]).is_err());
    assert!(surface(&[years(1)], &[-0.01, 0.01], &[&[0.0]]).is_err());
    assert!(surface(&[years(1)], &[-0.01, 0.01], &[flat, flat]).is_err());
}

#[test]
fn volatility_cube_holds_surfaces_by_index_tenor() {
    let surface = |n| Arc::new(sabr_surface(months(n))) as Arc<dyn InterestRateVolSurface>;
    let curve = Arc::new(abcd_curve(None)) as Arc<dyn BlackAtmVolCurve>;
    let cube = VolatilityCube::new(vec![surface(3), surface(6)], vec![curve]).unwrap();
    assert_eq!(cube.min_index_tenor(), months(3));
    assert_eq!(cube.max_index_tenor(), months(6));
    assert_eq!((cube.surfaces().len(), cube.curves().len()), (2, 1));
    assert_eq!(cube.surfaces()[1].index().tenor(), months(6));
    assert!(VolatilityCube::new(vec![surface(6)], vec![]).is_err());
    assert!(VolatilityCube::new(vec![surface(6), surface(3)], vec![]).is_err());
}

/// Equity surface without smile, whose variance grows as the vol times time.
struct FlatEquitySurface(BlackConstantVol);

impl Extrapolator for FlatEquitySurface {
    fn enable_extrapolation(&mut self) {
        self.0.enable_extrapolation();
    }
    fn disable_extrapolation(&mut self) {
        self.0.disable_extrapolation();
    }
    fn allows_extrapolation(&self) -> bool {
        self.0.allows_extrapolation()
    }
}

impl TermStructure for FlatEquitySurface {
    fn day_counter(&self) -> &DayCounter {
        self.0.day_counter()
    }
    fn reference_date(&self) -> Date {
        self.0.reference_date()
    }
    fn max_date(&self) -> Date {
        self.0.max_date()
    }
    fn calendar(&self) -> &Calendar {
        self.0.calendar()
    }
}

impl VolatilityTermStructure for FlatEquitySurface {
    fn business_day_convention(&self) -> BusinessDayConvention {
        FOLLOWING
    }
    fn min_strike(&self) -> Rate {
        0.0
    }
    fn max_strike(&self) -> Rate {
        Real::MAX
    }
}

impl BlackVolSurface for FlatEquitySurface {
    fn smile_section_impl(&self, t: Time) -> Result<Arc<dyn SmileSection>> {
        // 20% for a year, then 30%
        let vol: Volatility = if t <= 1.0 {
            self.0.black_vol_time(t, 1.0, true)?
        } else {
            ((0.04 + 0.09 * (t - 1.0)) / t).sqrt()
        };
        Ok(Arc::new(FlatSmileSection::from_time(
            t,
            vol,
            act365(),
            Some(100.0),
            VolatilityType::ShiftedLognormal,
            0.0,
        )?))
    }
}

impl EquityFxVolSurface for FlatEquitySurface {}

#[test]
fn equity_surface_gives_forward_volatilities() {
    let surface = FlatEquitySurface(BlackConstantVol::new(today(), target(), 0.2, act365()));
    let vol = |start, end| surface.atm_forward_vol_time(start, end, true);
    check(vol(0.25, 0.75).unwrap(), 0.2, 1e-14, "first year");
    check(vol(1.0, 3.0).unwrap(), 0.3, 1e-14, "later");
    check(
        surface
            .atm_forward_variance(today() + years(1), today() + years(2), true)
            .unwrap(),
        0.09 * 366.0 / 365.0,
        3e-4,
        "variance between dates",
    );
    check(
        surface
            .atm_forward_vol(today(), today() + months(3), true)
            .unwrap(),
        0.2,
        1e-14,
        "vol between dates",
    );
    assert!(vol(1.0, 1.0).is_err());
    assert!(
        surface
            .atm_forward_vol(today() + years(1), today(), true)
            .is_err()
    );
}

const VOLS: [Volatility; 7] = [0.42, 0.36, 0.32, 0.30, 0.29, 0.288, 0.295];

#[test]
fn no_arbitrage_sabr_smile_matches_quantlib() {
    let strikes = RATE_SPREADS.map(|s| 0.03 + s);
    let fit = NoArbSabrFit::new([0.05, 0.5, 0.4, 0.0]).with_fixed([false, true, false, false]);
    let exercise = today() + years(5);
    let section =
        NoArbSabrInterpolatedSmileSection::new(exercise, today(), 0.03, &strikes, &VOLS, &fit)
            .unwrap();
    check(section.alpha(), 0.0439025720404623, 1e-7, "alpha");
    check(section.beta(), 0.5, 1e-15, "beta");
    check(section.nu(), 0.652852905030185, 2e-6, "nu");
    check(section.rho(), -0.297876030959898, 2e-6, "rho");
    // in QuantLib the smile is that of the last of the fits tried, instead of
    // the best: 5.999% at the money, and an error of 0.276. These are its
    // `NoArbSabrSmileSection` with the parameters above
    for (strike, vol) in [(0.03, 0.300039330603), (0.04, 0.286167007373)] {
        check(section.volatility(strike).unwrap(), vol, 1e-6, "volatility");
    }
    assert!(section.rms_error().unwrap() < 0.004);
    assert!(section.max_error().unwrap() < 0.007);
    check(section.min_strike(), 0.015, 1e-15, "first strike");
    check(section.max_strike(), 0.05, 1e-15, "last strike");

    let spreads = NoArbSabrInterpolatedSmileSection::from_spreads(
        exercise,
        today(),
        0.03,
        0.30,
        &RATE_SPREADS,
        &VOLS.map(|v| v - 0.30),
        &fit,
    )
    .unwrap();
    check(spreads.alpha(), section.alpha(), 1e-7, "alpha from spreads");
    assert!(
        NoArbSabrInterpolatedSmileSection::new(today(), today(), 0.03, &strikes, &VOLS, &fit)
            .is_err()
    );
}

/// Rates of the swaps of two indexes: one for tenors up to a year, one for
/// the others.
struct SwapRates {
    short: SwapIndex,
    long: SwapIndex,
}

impl SwapRates {
    fn index(&self, swap_tenor: Period) -> SwapIndex {
        if swap_tenor > self.short.tenor() {
            self.long.clone_with_tenor(swap_tenor)
        } else {
            self.short.clone_with_tenor(swap_tenor)
        }
    }
}

impl SwaptionAtmStrikeProvider for SwapRates {
    fn atm_strike(&self, option_date: Date, swap_tenor: Period) -> Result<Rate> {
        self.index(swap_tenor).forecast_fixing(option_date)
    }

    fn swap_length(&self, option_date: Date, swap_tenor: Period) -> Result<Time> {
        let index = self.index(swap_tenor);
        let start = index.value_date(option_date)?;
        let days = index.maturity_date(start)? - start;
        Ok((Real::from(days) / 365.25 * 12.0).round() / 12.0)
    }

    fn short_swap_tenor(&self) -> Period {
        self.short.tenor()
    }
}

#[test]
fn no_arbitrage_sabr_cube_matches_quantlib() {
    let index = |tenor| {
        EuriborSwapIsdaFixA::with_curves(tenor, Some(forwarding()), Some(forwarding()))
            .unwrap()
            .into_swap_index()
    };
    let quotes = |values: &[Real]| -> Vec<Arc<dyn Quote>> {
        values
            .iter()
            .map(|&v| Arc::new(SimpleQuote::new(v)) as Arc<dyn Quote>)
            .collect()
    };
    let atm = ConstantSwaptionVolatility::new(
        today(),
        target(),
        FOLLOWING,
        0.3,
        act365(),
        VolatilityType::ShiftedLognormal,
        0.0,
    );
    let mut cube = NoArbSabrSwaptionVolatilityCube::with_config(
        Arc::new(atm),
        &[years(1), years(5)],
        &[years(2), years(10)],
        &RATE_SPREADS,
        [1.0, 0.9, 0.8, 0.7]
            .iter()
            .map(|scale| quotes(&VOLS.map(|v| (v - 0.30) * scale)))
            .collect(),
        Arc::new(SwapRates {
            short: index(years(1)),
            long: index(years(5)),
        }),
        true,
        vec![quotes(&[0.05, 0.5, 0.4, 0.0]); 4],
        vec![false, true, false, false],
        false,
        XabrCubeConfig {
            max_error_tolerance: Some(0.01),
            ..XabrCubeConfig::default()
        },
    )
    .unwrap();
    cube.enable_extrapolation();
    let parameters = cube.sparse_sabr_parameters().unwrap();
    // the fits stop early in the noise of the numerical prices: with a tenth of
    // the tolerance, QuantLib's own nu moves by 0.005 and its error by a tenth
    for (row, fitted) in [
        [
            0.0503682333273955,
            0.567412792726765,
            -0.0658465552074394,
            0.00107787026886647,
        ],
        [
            0.0445273287483043,
            0.547124222869153,
            -0.104733705517686,
            0.00148469391221677,
        ],
    ]
    .into_iter()
    .enumerate()
    {
        for (column, expected) in [2, 4, 5, 7].into_iter().zip(fitted) {
            check(parameters[(row, column)], expected, 6e-3, "parameter");
        }
    }
    for (strike, vols) in [
        (
            0.02,
            [0.36431443009485, 0.367082579521935, 0.345312830057581],
        ),
        (
            0.03,
            [0.300820353343719, 0.308228404050482, 0.300678618469574],
        ),
        (
            0.045,
            [0.29052062112619, 0.295404055417888, 0.293057340784243],
        ),
    ] {
        for ((option, swap), expected) in [(1, 2), (3, 5), (5, 10)].into_iter().zip(vols) {
            let vol = cube
                .volatility_tenor(years(option), years(swap), strike, true)
                .unwrap();
            check(vol, expected, 1e-3, "cube");
        }
    }
}
