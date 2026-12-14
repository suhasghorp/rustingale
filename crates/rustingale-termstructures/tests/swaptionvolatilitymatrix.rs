//! Integration tests for swaption volatility structures and matrices matching
//! `reference/QuantLib/test-suite/swaptionvolatilitymatrix.cpp`.

use rustingale_core::{
    Compounding, OptionType, QL_MAX_REAL, Quote, Rate, Real, Result, Rounding, SimpleQuote, Time,
    close,
};
use rustingale_indexes::swap::{EuriborSwapIsdaFixA, EuriborSwapIsdaFixB};
use rustingale_indexes::swap_index::SwapIndex;
use rustingale_indexes::{Index, InterestRateIndex};
use rustingale_math::matrix::Matrix;
use rustingale_termstructures::black_formula::{
    bachelier_black_formula, bachelier_black_formula_implied_vol, black_formula,
    black_formula_implied_std_dev,
};
use rustingale_termstructures::volatility::swaption::{
    ConstantSwaptionVolatility, InterpolatedSwaptionVolatilityCube, SabrSwaptionVolatilityCube,
    SpreadedSwaptionVolatility, SwaptionAtmStrikeProvider, SwaptionVolatilityCube,
    SwaptionVolatilityDiscrete, SwaptionVolatilityMatrix, SwaptionVolatilityStructure,
    ZabrSwaptionVolatilityCube,
};
use rustingale_termstructures::volatility::{VolatilityTermStructure, VolatilityType};
use rustingale_termstructures::yields::{FlatForward, YieldTermStructure};
use rustingale_time::calendars::Target;
use rustingale_time::daycounters::Actual365Fixed;
use rustingale_time::{
    BusinessDayConvention, Calendar, Date, DateGenerationRule, DayCounter, Frequency, Period,
    Schedule, TimeUnit,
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

struct SwapIndexProvider(SwapIndex);

impl SwaptionAtmStrikeProvider for SwapIndexProvider {
    fn atm_strike(&self, option_date: Date, swap_tenor: Period) -> Result<Rate> {
        let idx = self.0.clone_with_tenor(swap_tenor);
        idx.forecast_fixing(option_date)
    }

    fn swap_length(&self, option_date: Date, swap_tenor: Period) -> Result<Time> {
        let idx = self.0.clone_with_tenor(swap_tenor);
        let start = idx.value_date(option_date)?;
        let end = idx.maturity_date(start)?;
        let months = Rounding::closest(0).round(Real::from(end - start) / 365.25 * 12.0);
        Ok(months / 12.0)
    }

    fn short_swap_tenor(&self) -> Period {
        self.0.tenor()
    }

    fn adjust_option_date(&self, option_date: Date, _swap_tenor: Period) -> Date {
        self.0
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

struct AtmVolatilityData {
    options: Vec<Period>,
    swaps: Vec<Period>,
    vols: Matrix,
    vol_quotes: Vec<Vec<Arc<MutableQuote>>>,
}

impl AtmVolatilityData {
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
        let vols = Matrix::from_rows(&rows).unwrap();
        let vol_quotes = (0..options.len())
            .map(|i| {
                (0..swaps.len())
                    .map(|j| Arc::new(MutableQuote::new(vols[(i, j)])))
                    .collect()
            })
            .collect();
        Self {
            options,
            swaps,
            vols,
            vol_quotes,
        }
    }

    fn handles(&self) -> Vec<Vec<Arc<dyn Quote>>> {
        self.vol_quotes
            .iter()
            .map(|row| {
                row.iter()
                    .map(|q| Arc::clone(q) as Arc<dyn Quote>)
                    .collect()
            })
            .collect()
    }
}

struct CommonVars {
    eval_date: Date,
    conventions: SwaptionMarketConventions,
    atm: AtmVolatilityData,
    term_structure: Arc<dyn YieldTermStructure>,
}

impl CommonVars {
    fn new() -> Self {
        let conventions = SwaptionMarketConventions::new();
        let eval_date = conventions
            .calendar
            .adjust(Date::todays_date(), BusinessDayConvention::Following);
        let atm = AtmVolatilityData::new();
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
        Self {
            eval_date,
            conventions,
            atm,
            term_structure,
        }
    }

    fn swap_annuity(
        &self,
        swap_index: &SwapIndex,
        exercise_date: Date,
    ) -> Result<(Date, Date, Rate, Real)> {
        let start = swap_index.value_date(exercise_date)?;
        let end = swap_index.maturity_date(start)?;
        let fixed_sched = Schedule::new(
            start,
            end,
            swap_index.fixed_leg_tenor(),
            swap_index.fixing_calendar(),
            swap_index.fixed_leg_convention(),
            swap_index.fixed_leg_convention(),
            DateGenerationRule::Backward,
            false,
            None,
            None,
        )?;
        let pay_conv = swap_index.ibor_index().business_day_convention();
        let mut annuity = 0.0;
        for w in fixed_sched.dates().windows(2) {
            let pay_date = fixed_sched.calendar().adjust(w[1], pay_conv);
            if pay_date > self.term_structure.reference_date() {
                let tau = swap_index.day_counter().year_fraction(w[0], w[1]);
                annuity += tau * self.term_structure.discount(pay_date, false)?;
            }
        }
        let atm_rate = swap_index.fixing(exercise_date, self.eval_date, false)?;
        Ok((start, end, atm_rate, annuity))
    }

    fn make_observability_test(
        &self,
        description: &str,
        vol: &SwaptionVolatilityMatrix,
        rebuilt_for_shifted_date: &SwaptionVolatilityMatrix,
        mkt_data_floating: bool,
        reference_date_floating: bool,
    ) {
        let dummy_strike = 0.02;
        let query_date = self.eval_date + self.atm.options[0];
        let initial_vol = vol
            .volatility(query_date, self.atm.swaps[0], dummy_strike, false)
            .unwrap();

        let new_vol = rebuilt_for_shifted_date
            .volatility(query_date, self.atm.swaps[0], dummy_strike, false)
            .unwrap();
        if reference_date_floating {
            assert_ne!(
                initial_vol, new_vol,
                "{description}: volatility should change when reference date changes"
            );
        } else {
            assert_eq!(
                initial_vol, new_vol,
                "{description}: volatility should not change when reference date changes"
            );
        }

        if mkt_data_floating {
            let initial_quote = self.atm.vol_quotes[0][0].value().unwrap();
            self.atm.vol_quotes[0][0].set_value(10.0);
            let bumped_vol = vol
                .volatility(query_date, self.atm.swaps[0], dummy_strike, false)
                .unwrap();
            self.atm.vol_quotes[0][0].set_value(initial_quote);
            assert_ne!(
                initial_vol, bumped_vol,
                "{description}: volatility should change when market data changes"
            );
        }
    }

    fn make_coherence_test(&self, description: &str, vol: &dyn SwaptionVolatilityDiscrete) {
        for (i, &opt_tenor) in self.atm.options.iter().enumerate() {
            let option_date = vol.option_date_from_tenor(opt_tenor).unwrap();
            assert_eq!(
                option_date,
                vol.option_dates()[i],
                "optionDateFromTenor failure for {description}"
            );
            let option_time = vol.time_from_reference(option_date);
            assert!(
                close(option_time, vol.option_times()[i]),
                "timeFromReference failure for {description}"
            );
        }

        for j in 0..self.atm.swaps.len() {
            let swap_length = vol.swap_length(self.atm.swaps[j]).unwrap();
            let exp_length = self.atm.swaps[j].years().unwrap();
            assert!(
                close(swap_length, exp_length),
                "swapLength failure for {description}: {swap_length} vs {exp_length}"
            );

            let swap_index = EuriborSwapIsdaFixA::with_forwarding(
                self.atm.swaps[j],
                Some(Arc::clone(&self.term_structure)),
            )
            .unwrap()
            .into_swap_index();

            for i in 0..self.atm.options.len() {
                let tolerance = 1.0e-16;
                let exp_vol = self.atm.vols[(i, j)];

                let act_vol = vol
                    .volatility_tenor(self.atm.options[i], self.atm.swaps[j], 0.05, true)
                    .unwrap();
                assert!(
                    (exp_vol - act_vol).abs() <= tolerance,
                    "{description}: tenor lookup {act_vol} vs {exp_vol}"
                );

                let option_date = vol.option_date_from_tenor(self.atm.options[i]).unwrap();
                let act_vol = vol
                    .volatility(option_date, self.atm.swaps[j], 0.05, true)
                    .unwrap();
                assert!(
                    (exp_vol - act_vol).abs() <= tolerance,
                    "{description}: date lookup {act_vol} vs {exp_vol}"
                );

                let option_time = vol.time_from_reference(option_date);
                let act_vol = vol
                    .volatility_time_length(option_time, swap_length, 0.05, true)
                    .unwrap();
                assert!(
                    (exp_vol - act_vol).abs() <= tolerance,
                    "{description}: time lookup {act_vol} vs {exp_vol}"
                );

                // ATM swaption verification via annuity and Black formula.
                let exercise_date = option_date;
                assert_eq!(exercise_date, vol.option_dates()[i]);
                let (start, end, atm_rate, annuity) =
                    self.swap_annuity(&swap_index, exercise_date).unwrap();
                let swap_length_2 = vol.swap_length_dates(start, end).unwrap();
                assert!(
                    close(swap_length_2, swap_length),
                    "{description}: swapLength(start, end) failure: {swap_length_2} vs {swap_length}"
                );

                let model_vol = vol
                    .volatility(exercise_date, self.atm.swaps[j], atm_rate, true)
                    .unwrap();
                let npv = black_formula(
                    OptionType::Call,
                    atm_rate,
                    atm_rate,
                    model_vol * option_time.sqrt(),
                    annuity,
                    0.0,
                )
                .unwrap();
                let implied_std_dev = black_formula_implied_std_dev(
                    OptionType::Call,
                    atm_rate,
                    atm_rate,
                    npv,
                    annuity,
                    0.0,
                    Some(exp_vol * 0.98 * option_time.sqrt()),
                    1.0e-6,
                    100,
                )
                .unwrap();
                let recovered_vol = implied_std_dev / option_time.sqrt();
                assert!(
                    (exp_vol - recovered_vol).abs() <= 1.0e-6,
                    "{description}: Black swaption implied vol failed: {recovered_vol} vs {exp_vol}"
                );
            }
        }
    }
}

fn check_matrix_observability_case(
    vars: &CommonVars,
    description: &str,
    build: impl Fn(Date) -> SwaptionVolatilityMatrix,
    mkt_data_floating: bool,
    reference_date_floating: bool,
) {
    let shifted_eval = vars.eval_date - Period::new(1, TimeUnit::Years);
    let m0 = build(vars.eval_date);
    let m1 = build(if reference_date_floating {
        shifted_eval
    } else {
        vars.eval_date
    });
    vars.make_observability_test(
        description,
        &m0,
        &m1,
        mkt_data_floating,
        reference_date_floating,
    );
}

#[test]
fn test_swaption_vol_matrix_observability() {
    let vars = CommonVars::new();

    check_matrix_observability_case(
        &vars,
        "floating reference date, floating market data",
        |d| {
            SwaptionVolatilityMatrix::from_eval_date_with_quotes(
                d,
                vars.conventions.calendar.clone(),
                vars.conventions.option_bdc,
                &vars.atm.options,
                &vars.atm.swaps,
                vars.atm.handles(),
                vars.conventions.day_counter.clone(),
                false,
                VolatilityType::ShiftedLognormal,
                None,
            )
            .unwrap()
        },
        true,
        true,
    );
    check_matrix_observability_case(
        &vars,
        "fixed reference date, floating market data",
        |d| {
            SwaptionVolatilityMatrix::with_quotes(
                d,
                vars.conventions.calendar.clone(),
                vars.conventions.option_bdc,
                &vars.atm.options,
                &vars.atm.swaps,
                vars.atm.handles(),
                vars.conventions.day_counter.clone(),
                false,
                VolatilityType::ShiftedLognormal,
                None,
            )
            .unwrap()
        },
        true,
        false,
    );
    check_matrix_observability_case(
        &vars,
        "floating reference date, fixed market data",
        |d| {
            SwaptionVolatilityMatrix::from_eval_date(
                d,
                vars.conventions.calendar.clone(),
                vars.conventions.option_bdc,
                &vars.atm.options,
                &vars.atm.swaps,
                &vars.atm.vols,
                vars.conventions.day_counter.clone(),
                false,
                VolatilityType::ShiftedLognormal,
                None,
            )
            .unwrap()
        },
        false,
        true,
    );
    check_matrix_observability_case(
        &vars,
        "fixed reference date, fixed market data",
        |d| {
            SwaptionVolatilityMatrix::new(
                d,
                vars.conventions.calendar.clone(),
                vars.conventions.option_bdc,
                &vars.atm.options,
                &vars.atm.swaps,
                &vars.atm.vols,
                vars.conventions.day_counter.clone(),
                false,
                VolatilityType::ShiftedLognormal,
                None,
            )
            .unwrap()
        },
        false,
        false,
    );
}

#[test]
fn test_swaption_vol_matrix_coherence() {
    let vars = CommonVars::new();

    let v1 = SwaptionVolatilityMatrix::from_eval_date_with_quotes(
        vars.eval_date,
        vars.conventions.calendar.clone(),
        vars.conventions.option_bdc,
        &vars.atm.options,
        &vars.atm.swaps,
        vars.atm.handles(),
        vars.conventions.day_counter.clone(),
        false,
        VolatilityType::ShiftedLognormal,
        None,
    )
    .unwrap();
    vars.make_coherence_test("floating reference date, floating market data", &v1);

    let v2 = SwaptionVolatilityMatrix::with_quotes(
        vars.eval_date,
        vars.conventions.calendar.clone(),
        vars.conventions.option_bdc,
        &vars.atm.options,
        &vars.atm.swaps,
        vars.atm.handles(),
        vars.conventions.day_counter.clone(),
        false,
        VolatilityType::ShiftedLognormal,
        None,
    )
    .unwrap();
    vars.make_coherence_test("fixed reference date, floating market data", &v2);

    let v3 = SwaptionVolatilityMatrix::from_eval_date(
        vars.eval_date,
        vars.conventions.calendar.clone(),
        vars.conventions.option_bdc,
        &vars.atm.options,
        &vars.atm.swaps,
        &vars.atm.vols,
        vars.conventions.day_counter.clone(),
        false,
        VolatilityType::ShiftedLognormal,
        None,
    )
    .unwrap();
    vars.make_coherence_test("floating reference date, fixed market data", &v3);

    let v4 = SwaptionVolatilityMatrix::new(
        vars.eval_date,
        vars.conventions.calendar.clone(),
        vars.conventions.option_bdc,
        &vars.atm.options,
        &vars.atm.swaps,
        &vars.atm.vols,
        vars.conventions.day_counter.clone(),
        false,
        VolatilityType::ShiftedLognormal,
        None,
    )
    .unwrap();
    vars.make_coherence_test("fixed reference date, fixed market data", &v4);
}

fn check_constant_and_spreaded(vars: &CommonVars) {
    let const_vol = ConstantSwaptionVolatility::new(
        vars.eval_date,
        vars.conventions.calendar.clone(),
        vars.conventions.option_bdc,
        0.20,
        vars.conventions.day_counter.clone(),
        VolatilityType::ShiftedLognormal,
        0.01,
    );
    assert_eq!(const_vol.min_strike(), -QL_MAX_REAL);
    assert_eq!(const_vol.max_strike(), QL_MAX_REAL);
    assert!(close(
        const_vol
            .shift_tenor(
                Period::new(1, TimeUnit::Years),
                Period::new(5, TimeUnit::Years),
                false
            )
            .unwrap(),
        0.01
    ));
    let spread = Arc::new(SimpleQuote::new(0.015));
    let spreaded = SpreadedSwaptionVolatility::new(Arc::new(const_vol), spread);
    let v = spreaded
        .volatility_tenor(
            Period::new(1, TimeUnit::Years),
            Period::new(5, TimeUnit::Years),
            0.03,
            false,
        )
        .unwrap();
    assert!(close(v, 0.215));
}

#[test]
fn test_swaption_vol_matrix_bachelier_and_dates_and_helpers() {
    let vars = CommonVars::new();
    let normal_vols = &vars.atm.vols * 0.05;
    let dates: Vec<Date> = vars
        .atm
        .options
        .iter()
        .map(|&p| {
            vars.conventions
                .calendar
                .advance_period(vars.eval_date, p, vars.conventions.option_bdc, false)
                .unwrap()
        })
        .collect();
    let normal_matrix = SwaptionVolatilityMatrix::from_dates(
        vars.eval_date,
        vars.conventions.calendar.clone(),
        vars.conventions.option_bdc,
        &dates,
        &vars.atm.swaps,
        &normal_vols,
        vars.conventions.day_counter.clone(),
        true,
        VolatilityType::Normal,
        None,
    )
    .unwrap();

    // Verify EuriborSwapIsdaFixB + Bachelier pricing and implied normal vol recovery.
    let swap_index_b = EuriborSwapIsdaFixB::with_forwarding(
        vars.atm.swaps[1],
        Some(Arc::clone(&vars.term_structure)),
    )
    .unwrap()
    .into_swap_index();
    let provider = SwapIndexProvider(swap_index_b.clone());
    let opt_date = normal_matrix.option_dates()[2];
    let opt_time = normal_matrix.option_times()[2];
    let atm_rate = provider.atm_strike(opt_date, vars.atm.swaps[1]).unwrap();
    let (_, _, _, annuity) = vars.swap_annuity(&swap_index_b, opt_date).unwrap();
    let exp_nvol = normal_vols[(2, 1)];
    let npv = bachelier_black_formula(
        OptionType::Call,
        atm_rate,
        atm_rate,
        exp_nvol * opt_time.sqrt(),
        annuity,
    )
    .unwrap();
    let imp_nvol = bachelier_black_formula_implied_vol(
        OptionType::Call,
        atm_rate,
        atm_rate,
        opt_time,
        npv,
        annuity,
    )
    .unwrap();
    assert!((imp_nvol - exp_nvol).abs() <= 1.0e-10);

    let (opt_idx, swap_idx) = normal_matrix
        .locate(normal_matrix.option_dates()[1], vars.atm.swaps[1])
        .unwrap();
    assert_eq!((opt_idx, swap_idx), (1, 1));
    let extrap_vol = normal_matrix
        .volatility_tenor(
            Period::new(40, TimeUnit::Years),
            Period::new(40, TimeUnit::Years),
            atm_rate,
            true,
        )
        .unwrap();
    assert!(close(
        extrap_vol,
        normal_vols[(vars.atm.options.len() - 1, vars.atm.swaps.len() - 1)]
    ));

    check_constant_and_spreaded(&vars);
}

#[test]
fn test_swaption_vol_send_sync_bounds() {
    fn assert_send_sync<T: Send + Sync>() {}

    assert_send_sync::<ConstantSwaptionVolatility>();
    assert_send_sync::<SwaptionVolatilityMatrix>();
    assert_send_sync::<SpreadedSwaptionVolatility>();
    assert_send_sync::<InterpolatedSwaptionVolatilityCube>();
    assert_send_sync::<SabrSwaptionVolatilityCube>();
    assert_send_sync::<ZabrSwaptionVolatilityCube>();
    assert_send_sync::<Arc<dyn SwaptionVolatilityStructure>>();
    assert_send_sync::<Arc<dyn SwaptionVolatilityDiscrete>>();
    assert_send_sync::<Arc<dyn SwaptionVolatilityCube>>();
    assert_send_sync::<Arc<dyn SwaptionAtmStrikeProvider>>();
}
