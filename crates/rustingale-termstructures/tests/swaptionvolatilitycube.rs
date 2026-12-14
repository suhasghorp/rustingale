//! Integration tests for swaption volatility cubes (interpolated, SABR, ZABR, spreaded)
//! matching all 17 tests in `reference/QuantLib/test-suite/swaptionvolatilitycube.cpp`.

use rustingale_core::{
    Compounding, Quote, Rate, Real, Result, Rounding, SimpleQuote, Spread, Time, Volatility,
    close_enough,
};
use rustingale_indexes::swap::{EuriborSwapIsdaFixA, EuriborSwapIsdaFixB};
use rustingale_indexes::swap_index::SwapIndex;
use rustingale_indexes::{Index, InterestRateIndex};
use rustingale_math::interpolations::{ZabrShortMaturityLognormal, ZabrShortMaturityNormal};
use rustingale_math::matrix::Matrix;
use rustingale_termstructures::volatility::smiles::{SabrSmileSection, ZabrSmileSection};
use rustingale_termstructures::volatility::swaption::{
    InterpolatedSwaptionVolatilityCube, SabrSwaptionVolatilityCube, SpreadedSwaptionVolatility,
    SwaptionAtmStrikeProvider, SwaptionVolatilityCube, SwaptionVolatilityMatrix,
    SwaptionVolatilityStructure, XabrCubeConfig, XabrSwaptionVolatilityCube, ZabrCubeModel,
    ZabrSwaptionVolatilityCube,
};
use rustingale_termstructures::volatility::{SmileSection, VolatilityType};
use rustingale_termstructures::yields::{FlatForward, YieldTermStructure, ZeroCurve};
use rustingale_time::calendars::Target;
use rustingale_time::daycounters::Actual365Fixed;
use rustingale_time::{
    BusinessDayConvention, Calendar, Date, DayCounter, Frequency, Period, TimeUnit,
};
use std::sync::{Arc, RwLock};

#[derive(Debug)]
struct MutableQuote(RwLock<Real>);

impl MutableQuote {
    fn new(v: Real) -> Self {
        Self(RwLock::new(v))
    }

    fn set_value(&self, v: Real) {
        *self.0.write().unwrap() = v;
    }
}

impl Quote for MutableQuote {
    fn value(&self) -> Result<Real> {
        Ok(*self.0.read().unwrap())
    }

    fn is_valid(&self) -> bool {
        true
    }
}

/// Bridges two `SwapIndex` templates (long and short swap tenors) to
/// `SwaptionAtmStrikeProvider`, mirroring `SwaptionVolatilityCube::atmStrike`.
struct SwapIndexPairProvider {
    swap_index_base: SwapIndex,
    short_swap_index_base: SwapIndex,
}

impl SwapIndexPairProvider {
    fn pick(&self, swap_tenor: Period) -> SwapIndex {
        if swap_tenor > self.short_swap_index_base.tenor() {
            self.swap_index_base.clone_with_tenor(swap_tenor)
        } else {
            self.short_swap_index_base.clone_with_tenor(swap_tenor)
        }
    }
}

impl SwaptionAtmStrikeProvider for SwapIndexPairProvider {
    fn atm_strike(&self, option_date: Date, swap_tenor: Period) -> Result<Rate> {
        self.pick(swap_tenor).forecast_fixing(option_date)
    }

    fn swap_length(&self, option_date: Date, swap_tenor: Period) -> Result<Time> {
        let idx = self.pick(swap_tenor);
        let start = idx.value_date(option_date)?;
        let end = idx.maturity_date(start)?;
        let months = Rounding::closest(0).round(Real::from(end - start) / 365.25 * 12.0);
        Ok(months / 12.0)
    }

    fn short_swap_tenor(&self) -> Period {
        self.short_swap_index_base.tenor()
    }

    fn adjust_option_date(&self, option_date: Date, swap_tenor: Period) -> Date {
        self.pick(swap_tenor)
            .fixing_calendar()
            .adjust(option_date, BusinessDayConvention::Following)
    }
}

struct SwaptionMarketConventions {
    calendar: Calendar,
    option_bdc: BusinessDayConvention,
    day_counter: DayCounter,
}

impl SwaptionMarketConventions {
    fn new() -> Self {
        Self {
            calendar: Calendar::new(Target::new()),
            option_bdc: BusinessDayConvention::ModifiedFollowing,
            day_counter: DayCounter::new(Actual365Fixed::new()),
        }
    }
}

struct AtmData {
    options: Vec<Period>,
    swaps: Vec<Period>,
    vols: Matrix,
}

impl AtmData {
    fn new() -> Self {
        let options = vec![
            Period::new(1, TimeUnit::Months),
            Period::new(6, TimeUnit::Months),
            Period::new(1, TimeUnit::Years),
            Period::new(5, TimeUnit::Years),
            Period::new(10, TimeUnit::Years),
            Period::new(30, TimeUnit::Years),
        ];
        let swaps = vec![
            Period::new(1, TimeUnit::Years),
            Period::new(5, TimeUnit::Years),
            Period::new(10, TimeUnit::Years),
            Period::new(30, TimeUnit::Years),
        ];
        let rows: [&[Real]; 6] = [
            &[0.1300, 0.1560, 0.1390, 0.1220],
            &[0.1440, 0.1580, 0.1460, 0.1260],
            &[0.1600, 0.1590, 0.1470, 0.1290],
            &[0.1640, 0.1470, 0.1370, 0.1220],
            &[0.1400, 0.1300, 0.1250, 0.1100],
            &[0.1130, 0.1090, 0.1070, 0.0930],
        ];
        Self {
            options,
            swaps,
            vols: Matrix::from_rows(&rows).unwrap(),
        }
    }

    fn quotes(&self) -> Vec<Vec<Arc<dyn Quote>>> {
        (0..self.options.len())
            .map(|i| {
                (0..self.swaps.len())
                    .map(|j| Arc::new(SimpleQuote::new(self.vols[(i, j)])) as Arc<dyn Quote>)
                    .collect()
            })
            .collect()
    }
}

struct CubeMarketData {
    options: Vec<Period>,
    swaps: Vec<Period>,
    strike_spreads: Vec<Spread>,
    vol_spreads: Matrix,
}

impl CubeMarketData {
    fn new() -> Self {
        let options = vec![
            Period::new(1, TimeUnit::Years),
            Period::new(10, TimeUnit::Years),
            Period::new(30, TimeUnit::Years),
        ];
        let swaps = vec![
            Period::new(2, TimeUnit::Years),
            Period::new(10, TimeUnit::Years),
            Period::new(30, TimeUnit::Years),
        ];
        let strike_spreads = vec![-0.020, -0.005, 0.000, 0.005, 0.020];
        let rows: [&[Real]; 9] = [
            &[0.0599, 0.0049, 0.0000, -0.0001, 0.0127],
            &[0.0729, 0.0086, 0.0000, -0.0024, 0.0098],
            &[0.0738, 0.0102, 0.0000, -0.0039, 0.0065],
            &[0.0465, 0.0063, 0.0000, -0.0032, -0.0010],
            &[0.0558, 0.0084, 0.0000, -0.0050, -0.0057],
            &[0.0576, 0.0083, 0.0000, -0.0043, -0.0014],
            &[0.0437, 0.0059, 0.0000, -0.0030, -0.0006],
            &[0.0533, 0.0078, 0.0000, -0.0045, -0.0046],
            &[0.0545, 0.0079, 0.0000, -0.0042, -0.0020],
        ];
        Self {
            options,
            swaps,
            strike_spreads,
            vol_spreads: Matrix::from_rows(&rows).unwrap(),
        }
    }

    fn quotes(&self) -> Vec<Vec<Arc<dyn Quote>>> {
        (0..self.vol_spreads.rows())
            .map(|i| {
                (0..self.vol_spreads.columns())
                    .map(|j| Arc::new(SimpleQuote::new(self.vol_spreads[(i, j)])) as Arc<dyn Quote>)
                    .collect()
            })
            .collect()
    }
}

struct CommonVars {
    eval_date: Date,
    conventions: SwaptionMarketConventions,
    atm: AtmData,
    atm_vol_matrix: Arc<dyn SwaptionVolatilityStructure>,
    normal_vol_matrix: Arc<dyn SwaptionVolatilityStructure>,
    cube: CubeMarketData,
    term_structure: Arc<dyn YieldTermStructure>,
    atm_provider: Arc<dyn SwaptionAtmStrikeProvider>,
    vega_weighted_smile_fit: bool,
}

impl CommonVars {
    fn new() -> Self {
        Self::at_eval_date(Date::todays_date())
    }

    fn at_eval_date(raw_date: Date) -> Self {
        let conventions = SwaptionMarketConventions::new();
        let eval_date = conventions
            .calendar
            .adjust(raw_date, BusinessDayConvention::Following);
        let atm = AtmData::new();
        let atm_vol_matrix: Arc<dyn SwaptionVolatilityStructure> = Arc::new(
            SwaptionVolatilityMatrix::from_eval_date_with_quotes(
                eval_date,
                conventions.calendar.clone(),
                conventions.option_bdc,
                &atm.options,
                &atm.swaps,
                atm.quotes(),
                conventions.day_counter.clone(),
                false,
                VolatilityType::ShiftedLognormal,
                None,
            )
            .unwrap(),
        );
        let normal_vol_matrix: Arc<dyn SwaptionVolatilityStructure> = Arc::new(
            SwaptionVolatilityMatrix::from_eval_date_with_quotes(
                eval_date,
                conventions.calendar.clone(),
                conventions.option_bdc,
                &atm.options,
                &atm.swaps,
                atm.quotes(),
                conventions.day_counter.clone(),
                false,
                VolatilityType::Normal,
                None,
            )
            .unwrap(),
        );

        let cube = CubeMarketData::new();
        let term_structure: Arc<dyn YieldTermStructure> = Arc::new(
            FlatForward::from_settlement_days(
                eval_date,
                0,
                conventions.calendar.clone(),
                0.05,
                DayCounter::new(Actual365Fixed::new()),
                Compounding::Continuous,
                Frequency::Annual,
            )
            .unwrap(),
        );
        let swap_index_base = EuriborSwapIsdaFixA::with_forwarding(
            Period::new(2, TimeUnit::Years),
            Some(Arc::clone(&term_structure)),
        )
        .unwrap()
        .into_swap_index();
        let short_swap_index_base = EuriborSwapIsdaFixA::with_forwarding(
            Period::new(1, TimeUnit::Years),
            Some(Arc::clone(&term_structure)),
        )
        .unwrap()
        .into_swap_index();
        let atm_provider: Arc<dyn SwaptionAtmStrikeProvider> = Arc::new(SwapIndexPairProvider {
            swap_index_base,
            short_swap_index_base,
        });

        Self {
            eval_date,
            conventions,
            atm,
            atm_vol_matrix,
            normal_vol_matrix,
            cube,
            term_structure,
            atm_provider,
            vega_weighted_smile_fit: false,
        }
    }

    fn make_sabr_guess(&self, a: Real, b: Real, n: Real, r: Real) -> Vec<Vec<Arc<dyn Quote>>> {
        let count = self.cube.options.len() * self.cube.swaps.len();
        (0..count)
            .map(|_| {
                vec![
                    Arc::new(SimpleQuote::new(a)) as Arc<dyn Quote>,
                    Arc::new(SimpleQuote::new(b)) as Arc<dyn Quote>,
                    Arc::new(SimpleQuote::new(n)) as Arc<dyn Quote>,
                    Arc::new(SimpleQuote::new(r)) as Arc<dyn Quote>,
                ]
            })
            .collect()
    }

    fn make_zabr_guess(
        &self,
        a: Real,
        b: Real,
        n: Real,
        r: Real,
        g: Real,
    ) -> Vec<Vec<Arc<dyn Quote>>> {
        let count = self.cube.options.len() * self.cube.swaps.len();
        (0..count)
            .map(|_| {
                vec![
                    Arc::new(SimpleQuote::new(a)) as Arc<dyn Quote>,
                    Arc::new(SimpleQuote::new(b)) as Arc<dyn Quote>,
                    Arc::new(SimpleQuote::new(n)) as Arc<dyn Quote>,
                    Arc::new(SimpleQuote::new(r)) as Arc<dyn Quote>,
                    Arc::new(SimpleQuote::new(g)) as Arc<dyn Quote>,
                ]
            })
            .collect()
    }

    fn make_atm_vol_test(&self, vol_cube: &dyn SwaptionVolatilityCube, tolerance: Real) {
        for &option in &self.atm.options {
            for &swap in &self.atm.swaps {
                let strike = vol_cube.atm_strike_tenor(option, swap).unwrap();
                let exp_vol = self
                    .atm_vol_matrix
                    .volatility_tenor(option, swap, strike, true)
                    .unwrap();
                let act_vol = vol_cube
                    .volatility_tenor(option, swap, strike, true)
                    .unwrap();
                let error = (exp_vol - act_vol).abs();
                assert!(
                    error <= tolerance,
                    "recovery of atm vols failed for {option}/{swap}: exp={exp_vol}, act={act_vol}, err={error}, tol={tolerance}"
                );
            }
        }
    }

    fn make_vol_spreads_test(&self, vol_cube: &dyn SwaptionVolatilityCube, tolerance: Real) {
        for i in 0..self.cube.options.len() {
            for j in 0..self.cube.swaps.len() {
                for k in 0..self.cube.strike_spreads.len() {
                    let atm_strike = vol_cube
                        .atm_strike_tenor(self.cube.options[i], self.cube.swaps[j])
                        .unwrap();
                    let atm_vol = self
                        .atm_vol_matrix
                        .volatility_tenor(
                            self.cube.options[i],
                            self.cube.swaps[j],
                            atm_strike,
                            true,
                        )
                        .unwrap();
                    let vol = vol_cube
                        .volatility_tenor(
                            self.cube.options[i],
                            self.cube.swaps[j],
                            atm_strike + self.cube.strike_spreads[k],
                            true,
                        )
                        .unwrap();
                    let spread = vol - atm_vol;
                    let exp_vol_spread = self.cube.vol_spreads[(i * self.cube.swaps.len() + j, k)];
                    let error = (exp_vol_spread - spread).abs();
                    assert!(
                        error <= tolerance,
                        "recovery of smile vol spreads failed for {}/{}/{}: spread={spread}, exp={exp_vol_spread}, err={error}, tol={tolerance}",
                        self.cube.options[i],
                        self.cube.swaps[j],
                        self.cube.strike_spreads[k]
                    );
                }
            }
        }
    }
}

fn find_row(matrix: &Matrix, option_time: Time, swap_length: Time) -> usize {
    for row in 0..matrix.rows() {
        if close_enough(matrix[(row, 0)], swap_length)
            && close_enough(matrix[(row, 1)], option_time)
        {
            return row;
        }
    }
    panic!("parameter row not found for ({option_time}, {swap_length})");
}

#[test]
fn test_sabr_normal_volatility() {
    let vars = CommonVars::new();
    let params_guess = vars.make_sabr_guess(0.2, 0.5, 0.4, 0.0);
    let vol_cube = SabrSwaptionVolatilityCube::new(
        Arc::clone(&vars.normal_vol_matrix),
        &vars.cube.options,
        &vars.cube.swaps,
        &vars.cube.strike_spreads,
        vars.cube.quotes(),
        Arc::clone(&vars.atm_provider),
        vars.vega_weighted_smile_fit,
        params_guess,
        vec![false; 4],
        true,
    )
    .unwrap();
    vars.make_atm_vol_test(&vol_cube, 7.0e-4);
}

fn build_two_pass_normal_cube(
    vars: &CommonVars,
) -> (
    Arc<dyn SwaptionVolatilityStructure>,
    SabrSwaptionVolatilityCube,
) {
    let today = vars.eval_date;
    let advance = |years: i32| {
        vars.conventions
            .calendar
            .advance_period(
                today,
                Period::new(years, TimeUnit::Years),
                BusinessDayConvention::Following,
                false,
            )
            .unwrap()
    };
    let dates = vec![today, advance(1), advance(5), advance(15), advance(70)];
    let zero_rates = vec![0.01, 0.015, 0.025, 0.035, 0.045];
    let ts: Arc<dyn YieldTermStructure> = Arc::new(
        ZeroCurve::with_interpolator(
            dates,
            zero_rates,
            DayCounter::new(Actual365Fixed::new()),
            vars.conventions.calendar.clone(),
            &rustingale_math::interpolations::Linear,
            Compounding::Continuous,
            rustingale_time::Frequency::Annual,
        )
        .unwrap(),
    );
    let swap_index = EuriborSwapIsdaFixA::with_forwarding(
        Period::new(2, TimeUnit::Years),
        Some(Arc::clone(&ts)),
    )
    .unwrap()
    .into_swap_index();
    let short_swap_index = EuriborSwapIsdaFixA::with_forwarding(
        Period::new(1, TimeUnit::Years),
        Some(Arc::clone(&ts)),
    )
    .unwrap()
    .into_swap_index();
    let provider: Arc<dyn SwaptionAtmStrikeProvider> = Arc::new(SwapIndexPairProvider {
        swap_index_base: swap_index,
        short_swap_index_base: short_swap_index,
    });
    let normal_vols = &vars.atm.vols * 0.05;
    let normal_atm: Arc<dyn SwaptionVolatilityStructure> = Arc::new(
        SwaptionVolatilityMatrix::from_eval_date(
            today,
            vars.conventions.calendar.clone(),
            vars.conventions.option_bdc,
            &vars.atm.options,
            &vars.atm.swaps,
            &normal_vols,
            vars.conventions.day_counter.clone(),
            false,
            VolatilityType::Normal,
            None,
        )
        .unwrap(),
    );
    let sections = vars.cube.options.len() * vars.cube.swaps.len();
    let vol_spreads: Vec<Vec<Arc<dyn Quote>>> = (0..sections)
        .map(|s| {
            (0..vars.cube.strike_spreads.len())
                .map(|k| {
                    Arc::new(SimpleQuote::new(0.03 * vars.cube.vol_spreads[(s, k)]))
                        as Arc<dyn Quote>
                })
                .collect()
        })
        .collect();
    let params_guess = vars.make_sabr_guess(0.05, 0.5, 0.4, 0.0);
    let vol_cube = SabrSwaptionVolatilityCube::new(
        Arc::clone(&normal_atm),
        &vars.cube.options,
        &vars.cube.swaps,
        &vars.cube.strike_spreads,
        vol_spreads,
        provider,
        false,
        params_guess,
        vec![false, true, false, false],
        true,
    )
    .unwrap();
    (normal_atm, vol_cube)
}

#[test]
fn test_sabr_normal_two_pass_uses_strike_spread_moneyness() {
    let vars = CommonVars::new();
    let (normal_atm, vol_cube) = build_two_pass_normal_cube(&vars);

    let target_option = Period::new(5, TimeUnit::Years);
    let target_swap = Period::new(5, TimeUnit::Years);
    let target_time =
        normal_atm.time_from_reference(normal_atm.option_date_from_tenor(target_option).unwrap());
    let target_length = normal_atm.swap_length(target_swap).unwrap();
    let target_forward = vol_cube
        .atm_strike_tenor(target_option, target_swap)
        .unwrap();
    let target_strike_spread = 0.02;
    let target_strike = target_forward + target_strike_spread;

    let sparse_parameters = vol_cube.sparse_sabr_parameters().unwrap();
    let option_nodes = [
        normal_atm.time_from_reference(
            normal_atm
                .option_date_from_tenor(Period::new(1, TimeUnit::Years))
                .unwrap(),
        ),
        normal_atm.time_from_reference(
            normal_atm
                .option_date_from_tenor(Period::new(10, TimeUnit::Years))
                .unwrap(),
        ),
    ];
    let swap_nodes = [
        normal_atm
            .swap_length(Period::new(2, TimeUnit::Years))
            .unwrap(),
        normal_atm
            .swap_length(Period::new(10, TimeUnit::Years))
            .unwrap(),
    ];

    let interpolated_spread = |ratio_moneyness: bool| -> Real {
        let mut corner_spreads = [[0.0; 2]; 2];
        for i in 0..2 {
            for j in 0..2 {
                let row = find_row(&sparse_parameters, option_nodes[i], swap_nodes[j]);
                let source_forward = sparse_parameters[(row, 6)];
                let parameters = [
                    sparse_parameters[(row, 2)],
                    sparse_parameters[(row, 3)],
                    sparse_parameters[(row, 4)],
                    sparse_parameters[(row, 5)],
                ];
                let smile = SabrSmileSection::from_time(
                    option_nodes[i],
                    source_forward,
                    &parameters,
                    0.0,
                    VolatilityType::Normal,
                )
                .unwrap();
                let source_strike = if ratio_moneyness {
                    source_forward * target_strike / target_forward
                } else {
                    source_forward + target_strike_spread
                };
                let source_atm = normal_atm
                    .volatility_time_length(option_nodes[i], swap_nodes[j], source_forward, true)
                    .unwrap();
                corner_spreads[i][j] = smile.volatility(source_strike).unwrap() - source_atm;
            }
        }
        let opt_w = (target_time - option_nodes[0]) / (option_nodes[1] - option_nodes[0]);
        let swap_w = (target_length - swap_nodes[0]) / (swap_nodes[1] - swap_nodes[0]);
        (1.0 - opt_w) * ((1.0 - swap_w) * corner_spreads[0][0] + swap_w * corner_spreads[0][1])
            + opt_w * ((1.0 - swap_w) * corner_spreads[1][0] + swap_w * corner_spreads[1][1])
    };

    let dense_market_vols = vol_cube.vol_cube_atm_calibrated().unwrap();
    let target_row = find_row(&dense_market_vols, target_time, target_length);
    let target_atm = normal_atm
        .volatility_time_length(target_time, target_length, target_forward, true)
        .unwrap();
    let actual = dense_market_vols[(target_row, 6)];
    let expected = target_atm + interpolated_spread(false);
    let old_ratio_result = target_atm + interpolated_spread(true);

    assert!((actual - expected).abs() < 1.0e-12);
    assert!((actual - old_ratio_result).abs() > 1.0e-8);
}

fn verify_unanchored_and_tolerance(
    vars: &CommonVars,
    atm_vols: &Arc<dyn SwaptionVolatilityStructure>,
    vol_spreads: Vec<Vec<Arc<dyn Quote>>>,
    params_guess: Vec<Vec<Arc<dyn Quote>>>,
    anchored_params: &Matrix,
) {
    let two_pass_cube = SabrSwaptionVolatilityCube::new(
        Arc::clone(atm_vols),
        &vars.cube.options,
        &vars.cube.swaps,
        &vars.cube.strike_spreads,
        vol_spreads.clone(),
        Arc::clone(&vars.atm_provider),
        false,
        params_guess.clone(),
        vec![false, true, false, false],
        true,
    )
    .unwrap();
    let mut has_unanchored_atm_node = false;
    for &option in &vars.cube.options {
        for &swap in &vars.cube.swaps {
            let strike = two_pass_cube.atm_strike_tenor(option, swap).unwrap();
            let expected = atm_vols
                .volatility_tenor(option, swap, strike, true)
                .unwrap();
            let calculated = two_pass_cube
                .volatility_tenor(option, swap, strike, true)
                .unwrap();
            if (calculated - expected).abs() > 1.0e-8 {
                has_unanchored_atm_node = true;
            }
        }
    }
    assert!(has_unanchored_atm_node);

    let unanchored_single_pass_cube = SabrSwaptionVolatilityCube::with_config(
        Arc::clone(atm_vols),
        &vars.cube.options,
        &vars.cube.swaps,
        &vars.cube.strike_spreads,
        vol_spreads.clone(),
        Arc::clone(&vars.atm_provider),
        false,
        params_guess.clone(),
        vec![false, true, false, false],
        false,
        XabrCubeConfig::default().with_single_pass_calibration(true),
    )
    .unwrap();
    let mut single_pass_has_unanchored = false;
    for &option in &vars.cube.options {
        for &swap in &vars.cube.swaps {
            let strike = unanchored_single_pass_cube
                .atm_strike_tenor(option, swap)
                .unwrap();
            let expected = atm_vols
                .volatility_tenor(option, swap, strike, true)
                .unwrap();
            let calculated = unanchored_single_pass_cube
                .volatility_tenor(option, swap, strike, true)
                .unwrap();
            if (calculated - expected).abs() > 1.0e-8 {
                single_pass_has_unanchored = true;
            }
        }
    }
    assert!(single_pass_has_unanchored);

    if atm_vols.volatility_type() == VolatilityType::ShiftedLognormal {
        let cal_params = unanchored_single_pass_cube.dense_sabr_parameters().unwrap();
        let mut largest_cal_err = 0.0_f64;
        let mut largest_anchored_err = 0.0_f64;
        for row in 0..anchored_params.rows() {
            largest_cal_err = largest_cal_err.max(cal_params[(row, 7)]);
            largest_anchored_err = largest_anchored_err.max(anchored_params[(row, 7)]);
        }
        assert!(largest_anchored_err > largest_cal_err);
        let tolerance = f64::midpoint(largest_cal_err, largest_anchored_err);
        let tolerance_cube = SabrSwaptionVolatilityCube::with_config(
            Arc::clone(atm_vols),
            &vars.cube.options,
            &vars.cube.swaps,
            &vars.cube.strike_spreads,
            vol_spreads,
            Arc::clone(&vars.atm_provider),
            false,
            params_guess,
            vec![false, true, false, false],
            true,
            XabrCubeConfig::default()
                .with_max_error_tolerance(tolerance)
                .with_error_accept(0.0020)
                .with_single_pass_calibration(true),
        )
        .unwrap();
        tolerance_cube.dense_sabr_parameters().unwrap();
    }
}

fn check_asymmetric_atm_recovery(
    vars: &CommonVars,
    atm_vols: &Arc<dyn SwaptionVolatilityStructure>,
    smile_spreads: &[Volatility],
    alpha_guess: Real,
) {
    let sections = vars.cube.options.len() * vars.cube.swaps.len();
    let vol_spreads: Vec<Vec<Arc<dyn Quote>>> = (0..sections)
        .map(|_| {
            smile_spreads
                .iter()
                .map(|&s| Arc::new(SimpleQuote::new(s)) as Arc<dyn Quote>)
                .collect()
        })
        .collect();
    let params_guess = vars.make_sabr_guess(alpha_guess, 0.5, 0.4, 0.0);

    let vol_cube = SabrSwaptionVolatilityCube::with_config(
        Arc::clone(atm_vols),
        &vars.cube.options,
        &vars.cube.swaps,
        &vars.cube.strike_spreads,
        vol_spreads.clone(),
        Arc::clone(&vars.atm_provider),
        false,
        params_guess.clone(),
        vec![false, true, false, false],
        true,
        XabrCubeConfig::default().with_single_pass_calibration(true),
    )
    .unwrap();

    for &option in &vars.cube.options {
        for &swap in &vars.cube.swaps {
            let strike = vol_cube.atm_strike_tenor(option, swap).unwrap();
            let expected = atm_vols
                .volatility_tenor(option, swap, strike, true)
                .unwrap();
            let calculated = vol_cube
                .volatility_tenor(option, swap, strike, true)
                .unwrap();
            assert!(
                (calculated - expected).abs() < 1.0e-10,
                "ATM mismatch {calculated} vs {expected}"
            );
            let smile = vol_cube
                .typed_smile_section_tenor(option, swap, false)
                .unwrap();
            assert!((smile.beta() - 0.5).abs() < 1.0e-12);
        }
    }

    let parameters = vol_cube.dense_sabr_parameters().unwrap();
    let market_vols = vol_cube.vol_cube_atm_calibrated().unwrap();
    let mut has_ratio_moneyness_adjustment = false;
    for row in 0..parameters.rows() {
        let option_time = parameters[(row, 1)];
        let swap_length = parameters[(row, 0)];
        let forward = parameters[(row, 6)];
        let sabr_parameters = [
            parameters[(row, 2)],
            parameters[(row, 3)],
            parameters[(row, 4)],
            parameters[(row, 5)],
        ];
        let smile = SabrSmileSection::from_time(
            option_time,
            forward,
            &sabr_parameters,
            atm_vols
                .shift_time_length(option_time, swap_length, true)
                .unwrap(),
            atm_vols.volatility_type(),
        )
        .unwrap();

        let mut squared_error = 0.0;
        let mut max_error = 0.0_f64;
        for (i, &spread) in vars.cube.strike_spreads.iter().enumerate() {
            let error = smile.volatility(forward + spread).unwrap() - market_vols[(row, i + 2)];
            squared_error += error * error;
            max_error = max_error.max(error.abs());
        }
        let n = vars.cube.strike_spreads.len();
        let rms_error = (squared_error / ((n - 1) as Real)).sqrt();
        assert!((parameters[(row, 7)] - rms_error).abs() < 1.0e-12);
        assert!((parameters[(row, 8)] - max_error).abs() < 1.0e-12);

        let atm_vol = atm_vols
            .volatility_time_length(option_time, swap_length, forward, true)
            .unwrap();
        if atm_vols.volatility_type() == VolatilityType::Normal {
            for (i, &s) in smile_spreads.iter().enumerate() {
                assert!((market_vols[(row, i + 2)] - atm_vol - s).abs() < 1.0e-12);
            }
        } else {
            for (i, &s) in smile_spreads.iter().enumerate() {
                if (market_vols[(row, i + 2)] - atm_vol - s).abs() > 1.0e-10 {
                    has_ratio_moneyness_adjustment = true;
                }
            }
        }
    }
    if atm_vols.volatility_type() == VolatilityType::ShiftedLognormal {
        assert!(has_ratio_moneyness_adjustment);
    }

    verify_unanchored_and_tolerance(vars, atm_vols, vol_spreads, params_guess, &parameters);
}

#[test]
fn test_sabr_atm_calibration_with_asymmetric_smile() {
    let vars = CommonVars::new();

    let mut shifts = Matrix::zeros(vars.atm.options.len(), vars.atm.swaps.len());
    for i in 0..shifts.rows() {
        for j in 0..shifts.columns() {
            shifts[(i, j)] = 0.001 * ((i + 2 * j) as Real);
        }
    }
    let shifted_lognormal_atm: Arc<dyn SwaptionVolatilityStructure> = Arc::new(
        SwaptionVolatilityMatrix::from_eval_date(
            vars.eval_date,
            vars.conventions.calendar.clone(),
            vars.conventions.option_bdc,
            &vars.atm.options,
            &vars.atm.swaps,
            &vars.atm.vols,
            vars.conventions.day_counter.clone(),
            false,
            VolatilityType::ShiftedLognormal,
            Some(&shifts),
        )
        .unwrap(),
    );
    check_asymmetric_atm_recovery(
        &vars,
        &shifted_lognormal_atm,
        &[0.045, 0.015, 0.0, 0.010, 0.030],
        0.05,
    );

    let normal_atm_vols: Vec<Vec<Arc<dyn Quote>>> = (0..vars.atm.options.len())
        .map(|i| {
            (0..vars.atm.swaps.len())
                .map(|j| Arc::new(SimpleQuote::new(0.05 * vars.atm.vols[(i, j)])) as Arc<dyn Quote>)
                .collect()
        })
        .collect();
    let normal_atm: Arc<dyn SwaptionVolatilityStructure> = Arc::new(
        SwaptionVolatilityMatrix::from_eval_date_with_quotes(
            vars.eval_date,
            vars.conventions.calendar.clone(),
            vars.conventions.option_bdc,
            &vars.atm.options,
            &vars.atm.swaps,
            normal_atm_vols,
            vars.conventions.day_counter.clone(),
            false,
            VolatilityType::Normal,
            None,
        )
        .unwrap(),
    );
    check_asymmetric_atm_recovery(
        &vars,
        &normal_atm,
        &[0.00135, 0.00045, 0.0, 0.00030, 0.00090],
        0.05,
    );
}

#[test]
fn test_atm_vols() {
    let vars = CommonVars::new();
    let vol_cube = InterpolatedSwaptionVolatilityCube::new(
        Arc::clone(&vars.atm_vol_matrix),
        &vars.cube.options,
        &vars.cube.swaps,
        &vars.cube.strike_spreads,
        vars.cube.quotes(),
        Arc::clone(&vars.atm_provider),
        vars.vega_weighted_smile_fit,
    )
    .unwrap();
    vars.make_atm_vol_test(&vol_cube, 1.0e-16);
}

#[test]
fn test_smile() {
    let vars = CommonVars::new();
    let vol_cube = InterpolatedSwaptionVolatilityCube::new(
        Arc::clone(&vars.atm_vol_matrix),
        &vars.cube.options,
        &vars.cube.swaps,
        &vars.cube.strike_spreads,
        vars.cube.quotes(),
        Arc::clone(&vars.atm_provider),
        vars.vega_weighted_smile_fit,
    )
    .unwrap();
    vars.make_vol_spreads_test(&vol_cube, 1.0e-16);
}

#[test]
fn test_sabr_vols() {
    let vars = CommonVars::new();
    let params_guess = vars.make_sabr_guess(0.2, 0.5, 0.4, 0.0);
    let vol_cube = SabrSwaptionVolatilityCube::new(
        Arc::clone(&vars.atm_vol_matrix),
        &vars.cube.options,
        &vars.cube.swaps,
        &vars.cube.strike_spreads,
        vars.cube.quotes(),
        Arc::clone(&vars.atm_provider),
        vars.vega_weighted_smile_fit,
        params_guess,
        vec![false; 4],
        true,
    )
    .unwrap();
    vars.make_atm_vol_test(&vol_cube, 3.0e-4);
    vars.make_vol_spreads_test(&vol_cube, 12.0e-4);
}

#[test]
fn test_spreaded_cube() {
    let vars = CommonVars::new();
    let params_guess = vars.make_sabr_guess(0.2, 0.5, 0.4, 0.0);
    let vol_cube: Arc<dyn SwaptionVolatilityStructure> = Arc::new(
        SabrSwaptionVolatilityCube::new(
            Arc::clone(&vars.atm_vol_matrix),
            &vars.cube.options,
            &vars.cube.swaps,
            &vars.cube.strike_spreads,
            vars.cube.quotes(),
            Arc::clone(&vars.atm_provider),
            vars.vega_weighted_smile_fit,
            params_guess,
            vec![false; 4],
            true,
        )
        .unwrap(),
    );

    let spread = Arc::new(MutableQuote::new(0.0001));
    let spreaded_vol_cube = SpreadedSwaptionVolatility::new(
        Arc::clone(&vol_cube),
        Arc::clone(&spread) as Arc<dyn Quote>,
    );

    let strikes: Vec<Real> = (1..100).map(|k| Real::from(k) * 0.01).collect();
    for &opt in &vars.cube.options {
        for &swp in &vars.cube.swaps {
            let smile_base = vol_cube.smile_section_tenor(opt, swp, false).unwrap();
            let smile_spreaded = spreaded_vol_cube
                .smile_section_tenor(opt, swp, false)
                .unwrap();
            for &strike in &strikes {
                let diff = spreaded_vol_cube
                    .volatility_tenor(opt, swp, strike, false)
                    .unwrap()
                    - vol_cube.volatility_tenor(opt, swp, strike, false).unwrap();
                assert!((diff - spread.value().unwrap()).abs() <= 1.0e-15);
                let smile_diff = smile_spreaded.volatility(strike).unwrap()
                    - smile_base.volatility(strike).unwrap();
                assert!((smile_diff - spread.value().unwrap()).abs() <= 1.0e-15);
            }
        }
    }

    // Quote observability: updating the spread quote immediately updates volatilities.
    let before = spreaded_vol_cube
        .volatility_tenor(vars.cube.options[0], vars.cube.swaps[0], 0.05, false)
        .unwrap();
    spread.set_value(0.001);
    let after = spreaded_vol_cube
        .volatility_tenor(vars.cube.options[0], vars.cube.swaps[0], 0.05, false)
        .unwrap();
    assert!((after - before - 0.0009).abs() <= 1.0e-15);
}

fn check_cube_snapshot_and_bump(
    vars: &CommonVars,
    cube_mutable: &dyn SwaptionVolatilityCube,
    cube_fresh: &dyn SwaptionVolatilityCube,
    bumped: &MutableQuote,
    base_spread: Real,
    label: &str,
) {
    let dummy_strike = 0.03;
    for &opt in &vars.cube.options {
        for &swp in &vars.cube.swaps {
            for &sp in &vars.cube.strike_spreads {
                let v0 = cube_mutable
                    .volatility_tenor(opt, swp, dummy_strike + sp, false)
                    .unwrap();
                let v1 = cube_fresh
                    .volatility_tenor(opt, swp, dummy_strike + sp, false)
                    .unwrap();
                assert!(
                    (v0 - v1).abs() <= 1.0e-14,
                    "{label} snapshot diff: {v0} vs {v1}"
                );
            }
        }
    }
    let v_before = cube_mutable
        .volatility_tenor(
            vars.cube.options[0],
            vars.cube.swaps[0],
            dummy_strike + vars.cube.strike_spreads[0],
            false,
        )
        .unwrap();
    bumped.set_value(base_spread + 0.01);
    let v_after = cube_mutable
        .volatility_tenor(
            vars.cube.options[0],
            vars.cube.swaps[0],
            dummy_strike + vars.cube.strike_spreads[0],
            false,
        )
        .unwrap();
    assert!((v_after - v_before).abs() > 1.0e-4);
}

#[test]
fn test_observability() {
    let vars0 = CommonVars::new();
    let shifted_eval = vars0
        .conventions
        .calendar
        .advance_period(
            vars0.eval_date,
            Period::new(1, TimeUnit::Days),
            vars0.conventions.option_bdc,
            false,
        )
        .unwrap();
    let vars1 = CommonVars::at_eval_date(shifted_eval);

    let guess0 = vars0.make_sabr_guess(0.2, 0.5, 0.4, 0.0);
    let guess1 = vars1.make_sabr_guess(0.2, 0.5, 0.4, 0.0);

    let mut mutable_spreads1 = vars1.cube.quotes();
    let bumped_spread1 = Arc::new(MutableQuote::new(vars1.cube.vol_spreads[(0, 0)]));
    mutable_spreads1[0][0] = Arc::clone(&bumped_spread1) as Arc<dyn Quote>;

    let vol_cube1_0 = SabrSwaptionVolatilityCube::new(
        Arc::clone(&vars1.atm_vol_matrix),
        &vars1.cube.options,
        &vars1.cube.swaps,
        &vars1.cube.strike_spreads,
        mutable_spreads1,
        Arc::clone(&vars1.atm_provider),
        vars1.vega_weighted_smile_fit,
        guess0,
        vec![false; 4],
        true,
    )
    .unwrap();
    let vol_cube1_1 = SabrSwaptionVolatilityCube::new(
        Arc::clone(&vars1.atm_vol_matrix),
        &vars1.cube.options,
        &vars1.cube.swaps,
        &vars1.cube.strike_spreads,
        vars1.cube.quotes(),
        Arc::clone(&vars1.atm_provider),
        vars1.vega_weighted_smile_fit,
        guess1,
        vec![false; 4],
        true,
    )
    .unwrap();
    check_cube_snapshot_and_bump(
        &vars1,
        &vol_cube1_0,
        &vol_cube1_1,
        &bumped_spread1,
        vars1.cube.vol_spreads[(0, 0)],
        "SABR",
    );

    let mut mutable_interp_spreads = vars1.cube.quotes();
    let bumped_interp = Arc::new(MutableQuote::new(vars1.cube.vol_spreads[(0, 0)]));
    mutable_interp_spreads[0][0] = Arc::clone(&bumped_interp) as Arc<dyn Quote>;

    let vol_cube2_0 = InterpolatedSwaptionVolatilityCube::new(
        Arc::clone(&vars1.atm_vol_matrix),
        &vars1.cube.options,
        &vars1.cube.swaps,
        &vars1.cube.strike_spreads,
        mutable_interp_spreads,
        Arc::clone(&vars1.atm_provider),
        vars1.vega_weighted_smile_fit,
    )
    .unwrap();
    let vol_cube2_1 = InterpolatedSwaptionVolatilityCube::new(
        Arc::clone(&vars1.atm_vol_matrix),
        &vars1.cube.options,
        &vars1.cube.swaps,
        &vars1.cube.strike_spreads,
        vars1.cube.quotes(),
        Arc::clone(&vars1.atm_provider),
        vars1.vega_weighted_smile_fit,
    )
    .unwrap();
    check_cube_snapshot_and_bump(
        &vars1,
        &vol_cube2_0,
        &vol_cube2_1,
        &bumped_interp,
        vars1.cube.vol_spreads[(0, 0)],
        "Interpolated",
    );
}

#[test]
fn test_sabr_parameters() {
    let vars = CommonVars::new();
    let params_guess = vars.make_sabr_guess(0.2, 0.5, 0.4, 0.0);
    let vol_cube = SabrSwaptionVolatilityCube::new(
        Arc::clone(&vars.atm_vol_matrix),
        &vars.cube.options,
        &vars.cube.swaps,
        &vars.cube.strike_spreads,
        vars.cube.quotes(),
        Arc::clone(&vars.atm_provider),
        vars.vega_weighted_smile_fit,
        params_guess,
        vec![false; 4],
        true,
    )
    .unwrap();

    let tolerance = 1.0e-4;
    let opt10y = Period::new(10, TimeUnit::Years);
    let s1 = vol_cube
        .typed_smile_section_tenor(opt10y, Period::new(2, TimeUnit::Years), false)
        .unwrap();
    let s2 = vol_cube
        .typed_smile_section_tenor(opt10y, Period::new(4, TimeUnit::Years), false)
        .unwrap();
    let s3 = vol_cube
        .typed_smile_section_tenor(opt10y, Period::new(3, TimeUnit::Years), false)
        .unwrap();

    assert!((s3.alpha() - f64::midpoint(s1.alpha(), s2.alpha())).abs() <= tolerance);
    assert!((s3.beta() - f64::midpoint(s1.beta(), s2.beta())).abs() <= tolerance);
    assert!((s3.rho() - f64::midpoint(s1.rho(), s2.rho())).abs() <= tolerance);
    assert!((s3.nu() - f64::midpoint(s1.nu(), s2.nu())).abs() <= tolerance);

    let f1 = s1.atm_level().unwrap();
    let f2 = s2.atm_level().unwrap();
    let f3 = s3.atm_level().unwrap();
    assert!((f3 - f64::midpoint(f1, f2)).abs() <= tolerance);

    // Also exercise beta recalibration API.
    vol_cube
        .recalibration(0.6, Period::new(10, TimeUnit::Years))
        .unwrap();
    let recal_smile = vol_cube
        .typed_smile_section_tenor(opt10y, Period::new(10, TimeUnit::Years), false)
        .unwrap();
    assert!(recal_smile.alpha() > 0.0);
}

#[test]
fn test_zabr_vols() {
    let vars = CommonVars::new();
    let params_guess = vars.make_zabr_guess(0.2, 0.5, 0.4, 0.0, 1.0);
    let vol_cube = ZabrSwaptionVolatilityCube::new(
        Arc::clone(&vars.atm_vol_matrix),
        &vars.cube.options,
        &vars.cube.swaps,
        &vars.cube.strike_spreads,
        vars.cube.quotes(),
        Arc::clone(&vars.atm_provider),
        vars.vega_weighted_smile_fit,
        params_guess,
        vec![false, true, false, false, true],
        true,
    )
    .unwrap();

    vars.make_atm_vol_test(&vol_cube, 5.0e-4);
    vars.make_vol_spreads_test(&vol_cube, 15.0e-4);

    let vol_structure: &dyn SwaptionVolatilityStructure = &vol_cube;
    let smile_section = vol_structure
        .smile_section_tenor(
            Period::new(10, TimeUnit::Years),
            Period::new(2, TimeUnit::Years),
            false,
        )
        .unwrap();
    let atm_strike = vol_cube
        .atm_strike_tenor(
            Period::new(10, TimeUnit::Years),
            Period::new(2, TimeUnit::Years),
        )
        .unwrap();
    assert!(smile_section.volatility(atm_strike).unwrap() > 0.0);
    let vol = vol_cube
        .volatility_tenor(
            Period::new(10, TimeUnit::Years),
            Period::new(2, TimeUnit::Years),
            atm_strike,
            true,
        )
        .unwrap();
    assert!(vol > 0.0);
}

#[test]
fn test_zabr_smile_section() {
    let vars = CommonVars::new();
    let params_guess = vars.make_zabr_guess(0.2, 0.5, 0.4, 0.0, 1.0);
    let vol_cube = ZabrSwaptionVolatilityCube::new(
        Arc::clone(&vars.atm_vol_matrix),
        &vars.cube.options,
        &vars.cube.swaps,
        &vars.cube.strike_spreads,
        vars.cube.quotes(),
        Arc::clone(&vars.atm_provider),
        vars.vega_weighted_smile_fit,
        params_guess,
        vec![false, true, false, false, true],
        true,
    )
    .unwrap();

    let vol_structure: &dyn SwaptionVolatilityStructure = &vol_cube;
    let smile_section = vol_structure
        .smile_section_tenor(
            Period::new(5, TimeUnit::Years),
            Period::new(5, TimeUnit::Years),
            false,
        )
        .unwrap();
    let atm_strike = smile_section.atm_level().unwrap();
    assert!(atm_strike > 0.0);
    for strike in [atm_strike * 0.8, atm_strike, atm_strike * 1.2] {
        assert!(smile_section.volatility(strike).unwrap() > 0.0);
    }
}

#[test]
fn test_zabr_parameters() {
    let vars = CommonVars::new();
    let params_guess = vars.make_zabr_guess(0.2, 0.5, 0.4, 0.0, 1.0);
    let vol_cube = ZabrSwaptionVolatilityCube::new(
        Arc::clone(&vars.atm_vol_matrix),
        &vars.cube.options,
        &vars.cube.swaps,
        &vars.cube.strike_spreads,
        vars.cube.quotes(),
        Arc::clone(&vars.atm_provider),
        vars.vega_weighted_smile_fit,
        params_guess,
        vec![false, true, false, false, true],
        true,
    )
    .unwrap();

    let opt10y = Period::new(10, TimeUnit::Years);
    let zs1 = vol_cube
        .typed_smile_section_tenor(opt10y, Period::new(2, TimeUnit::Years), false)
        .unwrap();
    let zs2 = vol_cube
        .typed_smile_section_tenor(opt10y, Period::new(4, TimeUnit::Years), false)
        .unwrap();
    let zs3 = vol_cube
        .typed_smile_section_tenor(opt10y, Period::new(3, TimeUnit::Years), false)
        .unwrap();

    let forward1 = zs1.atm_level().unwrap();
    let forward2 = zs2.atm_level().unwrap();
    let forward3 = zs3.atm_level().unwrap();
    let tolerance = 1.0e-4;
    assert!((forward3 - f64::midpoint(forward1, forward2)).abs() <= tolerance);

    let vol1 = zs1.volatility(forward1).unwrap();
    let vol2 = zs2.volatility(forward2).unwrap();
    let vol3 = zs3.volatility(forward3).unwrap();
    assert!((vol3 - f64::midpoint(vol1, vol2)).abs() <= 5.0e-3);

    let p1 = vol_cube
        .parameters_tenor(opt10y, Period::new(2, TimeUnit::Years))
        .unwrap();
    let p2 = vol_cube
        .parameters_tenor(opt10y, Period::new(4, TimeUnit::Years))
        .unwrap();
    let p3 = vol_cube
        .parameters_tenor(opt10y, Period::new(3, TimeUnit::Years))
        .unwrap();

    assert!((p3[0] - f64::midpoint(p1[0], p2[0])).abs() <= tolerance);
    assert!((p3[2] - f64::midpoint(p1[2], p2[2])).abs() <= tolerance);
    assert!((p3[3] - f64::midpoint(p1[3], p2[3])).abs() <= tolerance);
}

#[test]
fn test_zabr_with_non_unit_gamma() {
    let vars = CommonVars::new();
    let params_guess = vars.make_zabr_guess(0.2, 0.5, 0.4, 0.0, 0.75);
    let vol_cube = ZabrSwaptionVolatilityCube::new(
        Arc::clone(&vars.atm_vol_matrix),
        &vars.cube.options,
        &vars.cube.swaps,
        &vars.cube.strike_spreads,
        vars.cube.quotes(),
        Arc::clone(&vars.atm_provider),
        vars.vega_weighted_smile_fit,
        params_guess,
        vec![false, true, false, false, true],
        true,
    )
    .unwrap();

    vars.make_atm_vol_test(&vol_cube, 8.0e-4);

    let smile_section = vol_cube
        .smile_section_tenor(
            Period::new(5, TimeUnit::Years),
            Period::new(5, TimeUnit::Years),
            false,
        )
        .unwrap();
    let atm_strike = smile_section.atm_level().unwrap();
    assert!(smile_section.volatility(atm_strike).unwrap() > 0.0);
    assert!(smile_section.volatility(atm_strike * 1.2).unwrap() > 0.0);
    assert!(smile_section.volatility(atm_strike * 0.8).unwrap() > 0.0);
}

#[test]
fn test_zabr_with_free_gamma() {
    let vars = CommonVars::new();
    let params_guess = vars.make_zabr_guess(0.2, 0.5, 0.4, 0.0, 1.0);
    let cube = ZabrSwaptionVolatilityCube::new(
        Arc::clone(&vars.atm_vol_matrix),
        &vars.cube.options,
        &vars.cube.swaps,
        &vars.cube.strike_spreads,
        vars.cube.quotes(),
        Arc::clone(&vars.atm_provider),
        vars.vega_weighted_smile_fit,
        params_guess,
        vec![false, true, false, false, false],
        true,
    )
    .unwrap();

    let zabr_section: ZabrSmileSection<ZabrShortMaturityLognormal> = cube
        .typed_smile_section_tenor(vars.cube.options[0], vars.cube.swaps[0], false)
        .unwrap();
    let p = cube
        .parameters_tenor(vars.cube.options[0], vars.cube.swaps[0])
        .unwrap();
    let calibrated_gamma = p[4];
    assert!(calibrated_gamma > 0.1);
    assert!(calibrated_gamma < 1.9);
    assert!((calibrated_gamma - 1.0).abs() > 1.0e-6);

    let atm_strike = zabr_section.atm_level().unwrap();
    assert!(zabr_section.volatility(atm_strike).unwrap() > 0.0);
}

#[test]
fn test_zabr_shifted_vol_throws() {
    let vars = CommonVars::new();
    let shifts = Matrix::from_elem(vars.atm.options.len(), vars.atm.swaps.len(), 0.02);
    let shifted_atm_vol: Arc<dyn SwaptionVolatilityStructure> = Arc::new(
        SwaptionVolatilityMatrix::from_eval_date(
            vars.eval_date,
            vars.conventions.calendar.clone(),
            vars.conventions.option_bdc,
            &vars.atm.options,
            &vars.atm.swaps,
            &vars.atm.vols,
            vars.conventions.day_counter.clone(),
            false,
            VolatilityType::ShiftedLognormal,
            Some(&shifts),
        )
        .unwrap(),
    );

    let params_guess = vars.make_zabr_guess(0.2, 0.5, 0.4, 0.0, 1.0);
    let vol_cube = ZabrSwaptionVolatilityCube::new(
        shifted_atm_vol,
        &vars.cube.options,
        &vars.cube.swaps,
        &vars.cube.strike_spreads,
        vars.cube.quotes(),
        Arc::clone(&vars.atm_provider),
        vars.vega_weighted_smile_fit,
        params_guess,
        vec![false, true, false, false, true],
        true,
    )
    .unwrap();

    let strike = vol_cube
        .atm_strike_tenor(vars.cube.options[0], vars.cube.swaps[0])
        .unwrap();
    let res = vol_cube.volatility_tenor(vars.cube.options[0], vars.cube.swaps[0], strike, true);
    assert!(
        res.is_err(),
        "ZABR cube must fail when ATM vol has non-zero shift"
    );
}

type ZabrNormalKernelCube = XabrSwaptionVolatilityCube<ZabrCubeModel<ZabrShortMaturityNormal>>;

struct DirectSwapProvider(SwapIndex);

impl SwaptionAtmStrikeProvider for DirectSwapProvider {
    fn atm_strike(&self, option_date: Date, swap_tenor: Period) -> Result<Rate> {
        self.0
            .clone_with_tenor(swap_tenor)
            .forecast_fixing(option_date)
    }

    fn swap_length(&self, _option_date: Date, swap_tenor: Period) -> Result<Time> {
        swap_tenor.years()
    }

    fn short_swap_tenor(&self) -> Period {
        self.0.tenor()
    }
}

#[test]
fn test_zabr_alternative_kernel() {
    let vars = CommonVars::new();
    let params_guess = vars.make_zabr_guess(0.2, 0.5, 0.4, 0.0, 1.0);

    let vol_cube = ZabrNormalKernelCube::new(
        Arc::clone(&vars.atm_vol_matrix),
        &vars.cube.options,
        &vars.cube.swaps,
        &vars.cube.strike_spreads,
        vars.cube.quotes(),
        Arc::clone(&vars.atm_provider),
        vars.vega_weighted_smile_fit,
        params_guess,
        vec![false, true, false, false, true],
        true,
    )
    .unwrap();

    let section = vol_cube
        .smile_section_tenor(
            Period::new(5, TimeUnit::Years),
            Period::new(5, TimeUnit::Years),
            false,
        )
        .unwrap();
    let atm_strike = section.atm_level().unwrap();
    assert!(atm_strike > 0.0);
    assert!(section.volatility(atm_strike).unwrap() > 0.0);
}

#[test]
fn test_zabr_observability() {
    let vars0 = CommonVars::new();
    let shifted_eval = vars0
        .conventions
        .calendar
        .advance_period(
            vars0.eval_date,
            Period::new(1, TimeUnit::Days),
            vars0.conventions.option_bdc,
            false,
        )
        .unwrap();
    let vars1 = CommonVars::at_eval_date(shifted_eval);

    let guess0 = vars0.make_zabr_guess(0.2, 0.5, 0.4, 0.0, 1.0);
    let guess1 = vars1.make_zabr_guess(0.2, 0.5, 0.4, 0.0, 1.0);

    let mut mutable_spreads1 = vars1.cube.quotes();
    let bumped_spread = Arc::new(MutableQuote::new(vars1.cube.vol_spreads[(0, 0)]));
    mutable_spreads1[0][0] = Arc::clone(&bumped_spread) as Arc<dyn Quote>;

    let vol_cube0 = ZabrSwaptionVolatilityCube::new(
        Arc::clone(&vars1.atm_vol_matrix),
        &vars1.cube.options,
        &vars1.cube.swaps,
        &vars1.cube.strike_spreads,
        mutable_spreads1,
        Arc::clone(&vars1.atm_provider),
        vars1.vega_weighted_smile_fit,
        guess0,
        vec![false, true, false, false, true],
        true,
    )
    .unwrap();
    let vol_cube1 = ZabrSwaptionVolatilityCube::new(
        Arc::clone(&vars1.atm_vol_matrix),
        &vars1.cube.options,
        &vars1.cube.swaps,
        &vars1.cube.strike_spreads,
        vars1.cube.quotes(),
        Arc::clone(&vars1.atm_provider),
        vars1.vega_weighted_smile_fit,
        guess1,
        vec![false, true, false, false, true],
        true,
    )
    .unwrap();

    check_cube_snapshot_and_bump(
        &vars1,
        &vol_cube0,
        &vol_cube1,
        &bumped_spread,
        vars1.cube.vol_spreads[(0, 0)],
        "ZABR",
    );

    // Also verify EuriborSwapIsdaFixB directly implements SwaptionAtmStrikeProvider cleanly.
    let fix_b = EuriborSwapIsdaFixB::with_forwarding(
        Period::new(5, TimeUnit::Years),
        Some(Arc::clone(&vars0.term_structure)),
    )
    .unwrap()
    .into_swap_index();
    let direct_provider: Arc<dyn SwaptionAtmStrikeProvider> = Arc::new(DirectSwapProvider(fix_b));
    assert_eq!(
        direct_provider.short_swap_tenor(),
        Period::new(5, TimeUnit::Years)
    );
    assert!(
        direct_provider
            .atm_strike(
                vars0
                    .atm_vol_matrix
                    .option_date_from_tenor(Period::new(1, TimeUnit::Years))
                    .unwrap(),
                Period::new(5, TimeUnit::Years),
            )
            .unwrap()
            > 0.0
    );
}
