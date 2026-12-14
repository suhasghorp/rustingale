//! Integration tests for `FittedBondDiscountCurve`, ported from
//! `reference/QuantLib/test-suite/fittedbonddiscountcurve.cpp`.

use rustingale_core::{
    Compounding, DiscountFactor, Quote, Real, Result, SimpleQuote, Size, Time, ql_require,
};
use rustingale_engines::{bond_schedule, fixed_rate_bond_helper};
use rustingale_instruments::{FixedRateBond, FixedRateBondTerms};
use rustingale_math::array::Array;
use rustingale_math::interpolations::Extrapolator;
use rustingale_math::optimization::{EndCriteriaType, PositiveConstraint};
use rustingale_math::solvers1d::NewtonSafe;
use rustingale_termstructures::TermStructure;
use rustingale_termstructures::yields::{
    BondCashFlowSchedule, BondFittingConfig, BondFittingMethod, BondHelper, BondPriceType,
    CubicBSplinesFitting, ExponentialSplinesFitting, FittedBondConfig, FittedBondDiscountCurve,
    FittedBondHelper, NaturalCubicFitting, NelsonSiegelFitting, SimplePolynomialFitting,
    SpreadFittingMethod, SvenssonFitting, YieldTermStructure,
};
use rustingale_time::calendars::{Canada, CanadaMarket, Target};
use rustingale_time::daycounters::{Actual365Fixed, ActualActual, ActualActualConvention};
use rustingale_time::{
    BusinessDayConvention, Calendar, Date, DateGenerationRule, DayCounter, Frequency, Month,
    Period, Schedule, TimeUnit,
};
use std::sync::Arc;

fn simple_quote(value: Real) -> Arc<dyn Quote> {
    Arc::new(SimpleQuote::new(value))
}

#[derive(Debug, Clone)]
struct FlatZeroFitting {
    config: BondFittingConfig,
}

impl FlatZeroFitting {
    fn new() -> Self {
        Self {
            config: BondFittingConfig::new().with_constrain_at_zero(true),
        }
    }

    fn with_positive_constraint() -> Self {
        Self {
            config: BondFittingConfig::new()
                .with_constrain_at_zero(true)
                .with_constraint(PositiveConstraint),
        }
    }
}

impl BondFittingMethod for FlatZeroFitting {
    fn size(&self) -> Size {
        1
    }

    fn discount_function(&self, x: &Array, t: Time) -> Result<DiscountFactor> {
        Ok((-x[0] * t).exp())
    }

    fn config(&self) -> &BondFittingConfig {
        &self.config
    }

    fn clone_box(&self) -> Box<dyn BondFittingMethod> {
        Box::new(self.clone())
    }
}

fn bond_continuous_yield(
    sched: &BondCashFlowSchedule,
    clean_price: Real,
    dc: &DayCounter,
) -> Result<Real> {
    let target_npv = (clean_price + sched.accrued_amount()) * sched.notional() / 100.0;
    let sett = sched.settlement_date();
    let flows: Vec<(Real, Time)> = sched
        .cashflows()
        .iter()
        .filter(|cf| cf.payment_date > sett)
        .map(|cf| {
            let ref_s = cf.ref_start.unwrap_or(sett);
            let ref_e = cf.ref_end.unwrap_or(cf.payment_date);
            (
                cf.amount,
                dc.year_fraction_with_ref(sett, cf.payment_date, Some(ref_s), Some(ref_e)),
            )
        })
        .collect();
    ql_require!(!flows.is_empty(), "no flows after settlement");

    let eval_pv = |y: Real| -> (Real, Real) {
        let mut p = 0.0;
        let mut dp = 0.0;
        for &(amt, t) in &flows {
            let b = (-y * t).exp();
            p += amt * b;
            dp += -t * amt * b;
        }
        (p - target_npv, dp)
    };

    let mut solver = NewtonSafe::new();
    solver.set_max_evaluations(100);
    solver.solve_with_step((|y| eval_pv(y).0, |y| eval_pv(y).1), 1e-10, 0.03, 0.005)
}

#[test]
fn test_evaluation() {
    let today = Date::from_ymd(2020, Month::January, 15).unwrap();
    let max_date = today
        .checked_add_period(Period::new(10, TimeUnit::Years))
        .unwrap();

    let fitting_method = ExponentialSplinesFitting::new();
    let parameters = Array::from(vec![
        -51293.44, -212240.36, 168668.51, 88792.74, 120712.13, -34332.83, -66479.66, 13605.17, 0.0,
    ]);

    let curve1 = FittedBondDiscountCurve::from_parameters(
        today,
        Box::new(fitting_method.clone()),
        parameters.clone(),
        max_date,
        DayCounter::new(Actual365Fixed::new()),
    )
    .unwrap();

    let curve2 = FittedBondDiscountCurve::from_settlement_days_and_parameters(
        today,
        0,
        Calendar::new(Target::new()),
        Box::new(fitting_method),
        parameters,
        max_date,
        DayCounter::new(Actual365Fixed::new()),
    )
    .unwrap();

    assert!(curve1.discount_time(3.0, false).is_ok());
    assert!(curve2.discount_time(3.0, false).is_ok());

    let err1 = curve1.discount_time(12.0, false).unwrap_err();
    assert!(
        err1.to_string().contains("past max curve time"),
        "unexpected error message: {err1}"
    );
    let err2 = curve2.discount_time(12.0, false).unwrap_err();
    assert!(
        err2.to_string().contains("past max curve time"),
        "unexpected error message: {err2}"
    );
}

#[test]
#[expect(clippy::too_many_lines)]
fn test_flat_extrapolation() {
    let asof = Date::from_ymd(2019, Month::July, 15).unwrap();
    let quotes = [101.2100, 100.6270, 99.9210, 101.6700];
    let canada = Calendar::new(Canada::new(CanadaMarket::Settlement));
    let bond_dc = DayCounter::new(ActualActual::new(ActualActualConvention::ISDA));
    let act365 = DayCounter::new(Actual365Fixed::new());

    let specs = [
        (
            Date::from_ymd(2013, Month::February, 1).unwrap(),
            Date::from_ymd(2020, Month::February, 3).unwrap(),
            Date::from_ymd(2013, Month::August, 3).unwrap(),
            0.046,
        ),
        (
            Date::from_ymd(2015, Month::June, 12).unwrap(),
            Date::from_ymd(2020, Month::June, 12).unwrap(),
            Date::from_ymd(2015, Month::December, 12).unwrap(),
            0.0295,
        ),
        (
            Date::from_ymd(2017, Month::November, 24).unwrap(),
            Date::from_ymd(2020, Month::November, 24).unwrap(),
            Date::from_ymd(2018, Month::May, 24).unwrap(),
            0.02689,
        ),
        (
            Date::from_ymd(2017, Month::February, 21).unwrap(),
            Date::from_ymd(2022, Month::February, 21).unwrap(),
            Date::from_ymd(2017, Month::August, 21).unwrap(),
            0.0338,
        ),
    ];

    let mut schedules = Vec::with_capacity(specs.len());
    let mut helpers: Vec<Arc<dyn FittedBondHelper>> = Vec::with_capacity(specs.len());
    for (i, &(eff, mat, first, cpn)) in specs.iter().enumerate() {
        let sched = Schedule::new(
            eff,
            mat,
            Period::new(6, TimeUnit::Months),
            canada.clone(),
            BusinessDayConvention::Following,
            BusinessDayConvention::Following,
            DateGenerationRule::Forward,
            false,
            Some(first),
            None,
        )
        .unwrap();
        let terms = FixedRateBondTerms::new(2, 100.0, sched, vec![cpn], bond_dc.clone());
        let bond = FixedRateBond::new(terms.clone()).unwrap();
        let helper: Arc<dyn FittedBondHelper> = Arc::new(
            fixed_rate_bond_helper(simple_quote(quotes[i]), terms, BondPriceType::Clean, asof)
                .unwrap(),
        );
        schedules.push(bond_schedule(bond.bond(), asof).unwrap());
        helpers.push(helper);
    }

    let method1 = NelsonSiegelFitting::new();
    let method2 = NelsonSiegelFitting::with_config(BondFittingConfig::new().with_cutoff_times(
        act365.year_fraction(asof, helpers.first().unwrap().schedule().maturity_date()),
        act365.year_fraction(asof, helpers.last().unwrap().schedule().maturity_date()),
    ));

    let guess = Array::from(vec![0.0317, 5.0, -3.6796, 24.1703]);

    let mut curve1 = FittedBondDiscountCurve::from_reference_date(
        asof,
        helpers.clone(),
        act365.clone(),
        Box::new(method1),
        FittedBondConfig::new()
            .with_accuracy(1e-10)
            .with_max_evaluations(10000)
            .with_guess(guess.clone()),
    )
    .unwrap();
    let mut curve2 = FittedBondDiscountCurve::from_reference_date(
        asof,
        helpers.clone(),
        act365.clone(),
        Box::new(method2),
        FittedBondConfig::new()
            .with_accuracy(1e-10)
            .with_max_evaluations(10000)
            .with_guess(guess),
    )
    .unwrap();

    curve1.enable_extrapolation();
    curve2.enable_extrapolation();

    let model_prices1: Vec<Real> = schedules
        .iter()
        .map(|s| s.clean_price(&curve1).unwrap())
        .collect();
    let model_prices2: Vec<Real> = schedules
        .iter()
        .map(|s| s.clean_price(&curve2).unwrap())
        .collect();

    assert_eq!(
        curve1.fit_results().error_code,
        EndCriteriaType::MaxIterations
    );

    let cost1 = curve1.fit_results().minimum_cost_value.unwrap().sqrt();
    let cost2 = curve2.fit_results().minimum_cost_value.unwrap().sqrt();
    assert!(
        (cost1 - cost2).abs() < 1e-3,
        "cost1={cost1}, cost2={cost2}, diff={}",
        (cost1 - cost2).abs()
    );

    for i in 0..helpers.len() {
        let t = curve1.time_from_reference(helpers[i].schedule().maturity_date());
        let model_yield2 = bond_continuous_yield(&schedules[i], model_prices2[i], &act365).unwrap();
        let curve_yield1 = curve1
            .zero_rate_time(t, Compounding::Continuous, Frequency::NoFrequency, true)
            .unwrap()
            .rate();
        let curve_yield2 = curve2
            .zero_rate_time(t, Compounding::Continuous, Frequency::NoFrequency, true)
            .unwrap()
            .rate();

        assert!(
            curve_yield1 >= 1.0,
            "Expecting huge yield; got {curve_yield1}"
        );
        let rel_pct = ((model_yield2 - curve_yield2) / model_yield2).abs() * 100.0;
        assert!(
            rel_pct <= 1.0,
            "model_yield2={model_yield2}, curve_yield2={curve_yield2}, rel_pct={rel_pct}%"
        );
    }

    curve1
        .reset_guess(Array::from(vec![0.02, 0.0, 0.0, 0.0]))
        .unwrap();
    assert_eq!(
        curve1.fit_results().error_code,
        EndCriteriaType::StationaryPoint
    );

    for i in 0..helpers.len() {
        let t = curve1.time_from_reference(helpers[i].schedule().maturity_date());
        let model_yield1 = bond_continuous_yield(&schedules[i], model_prices1[i], &act365).unwrap();
        let curve_yield1 = curve1
            .zero_rate_time(t, Compounding::Continuous, Frequency::NoFrequency, true)
            .unwrap()
            .rate();
        let rel_pct = ((model_yield1 - curve_yield1) / model_yield1).abs() * 100.0;
        assert!(
            rel_pct <= 6.0,
            "model_yield1={model_yield1}, curve_yield1={curve_yield1}, rel_pct={rel_pct}%"
        );
    }
}

fn zero_coupon_helpers(today: Date) -> Vec<Arc<dyn FittedBondHelper>> {
    let prices = [99.0, 98.0, 95.0, 90.0];
    let tenors = [1, 2, 5, 10];
    let cal = Calendar::new(Target::new());
    let sett = cal
        .advance(
            today,
            3,
            TimeUnit::Days,
            BusinessDayConvention::Following,
            false,
        )
        .unwrap();
    prices
        .into_iter()
        .zip(tenors)
        .map(|(p, yr)| {
            let mat = today
                .checked_add_period(Period::new(yr, TimeUnit::Years))
                .unwrap();
            let sched = BondCashFlowSchedule::zero_coupon(sett, mat, 100.0, 100.0).unwrap();
            Arc::new(BondHelper::new(simple_quote(p), sched, BondPriceType::Clean).unwrap())
                as Arc<dyn FittedBondHelper>
        })
        .collect()
}

#[test]
fn test_required_guess() {
    let today = Date::from_ymd(2020, Month::January, 15).unwrap();
    let helpers = zero_coupon_helpers(today);
    let fitting_method = NelsonSiegelFitting::with_config(
        BondFittingConfig::new().with_l2(Array::from(vec![0.25, 0.25, 0.25, 0.25])),
    );

    let err = FittedBondDiscountCurve::from_settlement_days(
        today,
        0,
        Calendar::new(Target::new()),
        helpers,
        DayCounter::new(Actual365Fixed::new()),
        Box::new(fitting_method),
        FittedBondConfig::new()
            .with_accuracy(1e-10)
            .with_max_evaluations(10000),
    )
    .unwrap_err();
    assert!(
        err.to_string().contains("L2 penalty requires a guess"),
        "unexpected error: {err}"
    );
}

#[test]
fn test_guess_size() {
    let today = Date::from_ymd(2020, Month::January, 15).unwrap();
    let helpers = zero_coupon_helpers(today);
    let fitting_method = NelsonSiegelFitting::new();
    let guess = Array::from(vec![0.01, 0.0, 0.0]);

    let err = FittedBondDiscountCurve::from_settlement_days(
        today,
        0,
        Calendar::new(Target::new()),
        helpers,
        DayCounter::new(Actual365Fixed::new()),
        Box::new(fitting_method),
        FittedBondConfig::new()
            .with_accuracy(1e-10)
            .with_max_evaluations(10000)
            .with_guess(guess),
    )
    .unwrap_err();
    assert!(
        err.to_string().contains("wrong size for guess"),
        "unexpected error: {err}"
    );
}

#[test]
fn test_constraint() {
    let today = Date::from_ymd(2020, Month::January, 15).unwrap();
    let cal = Calendar::new(Target::new());
    let sett = cal
        .advance(
            today,
            3,
            TimeUnit::Days,
            BusinessDayConvention::Following,
            false,
        )
        .unwrap();

    let h1: Arc<dyn FittedBondHelper> = Arc::new(
        BondHelper::new(
            simple_quote(101.0),
            BondCashFlowSchedule::zero_coupon(
                sett,
                today
                    .checked_add_period(Period::new(1, TimeUnit::Years))
                    .unwrap(),
                100.0,
                100.0,
            )
            .unwrap(),
            BondPriceType::Clean,
        )
        .unwrap(),
    );
    let h2: Arc<dyn FittedBondHelper> = Arc::new(
        BondHelper::new(
            simple_quote(102.0),
            BondCashFlowSchedule::zero_coupon(
                sett,
                today
                    .checked_add_period(Period::new(2, TimeUnit::Years))
                    .unwrap(),
                100.0,
                100.0,
            )
            .unwrap(),
            BondPriceType::Clean,
        )
        .unwrap(),
    );
    let helpers = vec![h1, h2];
    let guess = Array::from(vec![0.01]);

    let unconstrained_curve = FittedBondDiscountCurve::from_settlement_days(
        today,
        0,
        cal.clone(),
        helpers.clone(),
        DayCounter::new(Actual365Fixed::new()),
        Box::new(FlatZeroFitting::new()),
        FittedBondConfig::new()
            .with_accuracy(1e-10)
            .with_max_evaluations(10000)
            .with_guess(guess.clone()),
    )
    .unwrap();
    assert!(unconstrained_curve.fit_results().solution[0] < 0.0);

    let positive_curve = FittedBondDiscountCurve::from_settlement_days(
        today,
        0,
        cal,
        helpers,
        DayCounter::new(Actual365Fixed::new()),
        Box::new(FlatZeroFitting::with_positive_constraint()),
        FittedBondConfig::new()
            .with_accuracy(1e-10)
            .with_max_evaluations(10000)
            .with_guess(guess),
    )
    .unwrap();
    assert!(positive_curve.fit_results().solution[0] > 0.0);
}

#[test]
fn test_additional_fitting_methods_smoke() {
    let today = Date::from_ymd(2020, Month::January, 15).unwrap();
    let helpers = zero_coupon_helpers(today);
    let act365 = DayCounter::new(Actual365Fixed::new());
    let cfg = BondFittingConfig::new();

    // Svensson
    let svensson = FittedBondDiscountCurve::from_reference_date(
        today,
        helpers.clone(),
        act365.clone(),
        Box::new(SvenssonFitting::with_config(cfg.clone())),
        FittedBondConfig::new(),
    )
    .unwrap();
    assert!(svensson.discount_time(2.0, true).unwrap() > 0.0);

    // SimplePolynomial (degree 3)
    let poly = FittedBondDiscountCurve::from_reference_date(
        today,
        helpers.clone(),
        act365.clone(),
        Box::new(SimplePolynomialFitting::new(3, cfg.clone())),
        FittedBondConfig::new(),
    )
    .unwrap();
    assert!(poly.discount_time(2.0, true).unwrap() > 0.0);

    // CubicBSplines
    let knots = [-3.0, -2.0, -1.0, 0.0, 2.0, 5.0, 10.0, 12.0];
    let bspline = FittedBondDiscountCurve::from_reference_date(
        today,
        helpers.clone(),
        act365.clone(),
        Box::new(CubicBSplinesFitting::new(&knots, cfg.clone()).unwrap()),
        FittedBondConfig::new(),
    )
    .unwrap();
    assert!(bspline.discount_time(2.0, true).unwrap() > 0.0);

    // NaturalCubic
    let nat = FittedBondDiscountCurve::from_reference_date(
        today,
        helpers.clone(),
        act365.clone(),
        Box::new(NaturalCubicFitting::new(&[1.0, 2.0, 5.0, 10.0], cfg).unwrap()),
        FittedBondConfig::new(),
    )
    .unwrap();
    assert!(nat.discount_time(2.0, true).unwrap() > 0.0);

    // SpreadFittingMethod
    let base: Arc<dyn YieldTermStructure> = Arc::new(
        rustingale_termstructures::yields::FlatForward::continuous(today, 0.01, act365.clone())
            .unwrap(),
    );
    let spread =
        SpreadFittingMethod::new(Box::new(NelsonSiegelFitting::new()), base, 0.0, f64::MAX);
    let spread_curve = FittedBondDiscountCurve::from_reference_date(
        today,
        helpers,
        act365,
        Box::new(spread),
        FittedBondConfig::new(),
    )
    .unwrap();
    assert!(spread_curve.discount_time(2.0, true).unwrap() > 0.0);
}
