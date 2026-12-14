//! Path-dependent basket options against QuantLib, which has no test of its
//! own for them (`ql/experimental/mcbasket/`). Expected values come from
//! `tools/quantlib-defects/mcbasket.cpp`, built with the correction of
//! defect 149 where it matters.

use std::sync::Arc;

use rustingale_core::{Compounding, Rate, Real, Result, SimpleQuote, Size, Volatility};
use rustingale_engines::{McAccuracy, McTimeSteps, MultiAssetSimulation};
use rustingale_experimental::{
    AdaptedPathPayoff, AdaptedValuation, McAmericanPathEngine, McPathBasketEngine,
    PathMultiAssetOption,
};
use rustingale_instruments::{Instrument, PricingEngine};
use rustingale_math::randomnumbers::PseudoRandom;
use rustingale_math::{Array, Matrix};
use rustingale_methods::montecarlo::PolynomialType;
use rustingale_models::processes::GeneralizedBlackScholesProcess;
use rustingale_termstructures::volatility::BlackConstantVol;
use rustingale_termstructures::yields::FlatForward;
use rustingale_time::calendars::null_calendar::NullCalendar;
use rustingale_time::daycounters::Actual365Fixed;
use rustingale_time::{Calendar, Date, DayCounter, Frequency, Month, Period, TimeUnit};

fn today() -> Date {
    Date::new(15, Month::May, 2023).unwrap()
}

/// The `n` quarterly fixings, after one today if `from_today`.
fn fixings(n: i32, from_today: bool) -> Vec<Date> {
    (i32::from(!from_today)..=n)
        .map(|i| today() + Period::new(3 * i, TimeUnit::Months))
        .collect()
}

#[derive(Debug, Clone, Copy)]
enum Kind {
    /// Put on the average of the assets.
    Put,
    /// Put with one payment of the coupon at the third fixing.
    PutWithPayment,
    /// Conditional coupons, against the average of the assets.
    Note,
    /// Call on the average over the fixings, not exercisable early.
    Asian,
    /// The same, exercisable while the first asset is above the second,
    /// with coupons.
    ConditionalAsian,
}

#[derive(Debug)]
struct TestPayoff {
    kind: Kind,
    coupon: Real,
    strike: Real,
}

impl AdaptedPathPayoff for TestPayoff {
    fn basis_system_dimension(&self) -> Size {
        if matches!(self.kind, Kind::ConditionalAsian) {
            2
        } else {
            1
        }
    }

    fn evaluate_adapted(&self, data: &mut AdaptedValuation<'_>) -> Result<()> {
        let strike = self.strike;
        let mut sum = 0.0;
        for t in 0..data.fixings() {
            let assets = data.assets();
            let level = (0..assets).map(|j| data.price(t, j)).sum::<Real>() / assets as Real;
            sum += level;
            let average = sum / (t + 1) as Real;
            let state = Array::from_vec(vec![level / strike]);
            match self.kind {
                Kind::Put => data.set_exercise(t, (strike - level).max(0.0), state)?,
                Kind::PutWithPayment => {
                    data.set_payment(t, if t == 2 { self.coupon } else { 0.0 })?;
                    data.set_exercise(t, (strike - level).max(0.0), state)?;
                }
                Kind::Note => {
                    let discount = data.forward_curve(t).discount_time(1.0, false)?;
                    let share = if level > strike { 1.0 } else { 0.5 };
                    data.set_payment(t, self.coupon * discount * share)?;
                    data.set_exercise(t, level, state)?;
                }
                Kind::Asian => {
                    if t + 1 == data.fixings() {
                        data.set_payment(t, (average - strike).max(0.0))?;
                    }
                }
                Kind::ConditionalAsian => {
                    data.set_payment(t, self.coupon)?;
                    if data.price(t, 0) > data.price(t, 1) {
                        let state = Array::from_vec(vec![level / strike, average / strike]);
                        data.set_exercise(t, (average - strike).max(0.0), state)?;
                    }
                }
            }
        }
        Ok(())
    }
}

fn option(kind: Kind, coupon: Real, strike: Real, dates: Vec<Date>) -> PathMultiAssetOption {
    let payoff = TestPayoff {
        kind,
        coupon,
        strike,
    };
    PathMultiAssetOption::new(Arc::new(payoff), dates).unwrap()
}

fn simulation(antithetic: bool) -> MultiAssetSimulation<PseudoRandom> {
    let dc = DayCounter::new(Actual365Fixed::new());
    let process = |spot: Real, dividend: Rate, vol: Volatility| {
        let curve = |rate| {
            Arc::new(
                FlatForward::new(
                    today(),
                    rate,
                    dc.clone(),
                    Compounding::Continuous,
                    Frequency::Annual,
                )
                .unwrap(),
            )
        };
        Arc::new(GeneralizedBlackScholesProcess::new(
            Arc::new(SimpleQuote::new(spot)),
            curve(dividend),
            curve(0.05),
            Arc::new(BlackConstantVol::new(
                today(),
                Calendar::new(NullCalendar::new()),
                vol,
                dc.clone(),
            )),
        ))
    };
    let mut correlation = Matrix::identity(2);
    correlation[(0, 1)] = 0.4;
    correlation[(1, 0)] = 0.4;
    MultiAssetSimulation::new(
        vec![process(100.0, 0.02, 0.25), process(95.0, 0.0, 0.35)],
        &correlation,
        McAccuracy::Samples(5000),
    )
    .unwrap()
    .with_seed(42)
    .with_antithetic_variate(antithetic)
}

fn check(calculated: Real, expected: Real, what: &str) {
    assert!(
        (calculated - expected).abs() < 1e-9,
        "{what}: calculated {calculated}, expected {expected}"
    );
}

#[test]
fn path_basket_engine_matches_quantlib() {
    for (kind, coupon, strike, from_today, expected) in [
        (
            Kind::Note,
            6.0,
            100.0,
            false,
            [
                (23.9269891983984, 0.087737958025944),
                (23.9443261862002, 0.0157294887071337),
            ],
        ),
        (
            Kind::Asian,
            0.0,
            95.0,
            false,
            [
                (10.2542251980091, 0.202850235019964),
                (10.3080410017806, 0.102704217995615),
            ],
        ),
        (
            Kind::ConditionalAsian,
            2.0,
            95.0,
            true,
            [(13.4863925872037, 0.0), (13.4863925872037, 0.0)],
        ),
    ] {
        let option = option(kind, coupon, strike, fixings(6, from_today));
        for (antithetic, (value, error)) in [false, true].into_iter().zip(expected) {
            let results = McPathBasketEngine::new(simulation(antithetic), McTimeSteps::PerYear(4))
                .calculate(&option)
                .unwrap();
            check(results.value, value, &format!("{kind:?} value"));
            check(
                results.error_estimate.unwrap(),
                error,
                &format!("{kind:?} error"),
            );
        }
    }
}

#[test]
fn american_path_engine_matches_quantlib() {
    // with the exercise test of defect 149 corrected
    for (kind, coupon, strike, from_today, expected) in [
        (
            Kind::Put,
            0.0,
            100.0,
            false,
            [10.7559928280748, 10.6373882268042],
        ),
        // the fixing today changes nothing: it is not worth exercising
        (
            Kind::Put,
            0.0,
            100.0,
            true,
            [10.7559928280748, 10.6373882268042],
        ),
        (
            Kind::Note,
            6.0,
            100.0,
            false,
            [119.676902698944, 119.939722118263],
        ),
        (
            Kind::Note,
            6.0,
            90.0,
            false,
            [122.972224742346, 123.259164504635],
        ),
        (
            Kind::Asian,
            0.0,
            95.0,
            false,
            [10.1435331521315, 10.266076315832],
        ),
        (
            Kind::ConditionalAsian,
            2.0,
            95.0,
            false,
            [15.8857350158401, 15.9700954546346],
        ),
        (
            Kind::ConditionalAsian,
            2.0,
            95.0,
            true,
            [17.2034464826869, 17.2744733331931],
        ),
        // QuantLib gives 69.8999 and 69.6091
        (
            Kind::PutWithPayment,
            40.0,
            130.0,
            false,
            [70.1264694715072, 69.8009558764584],
        ),
    ] {
        let option = option(kind, coupon, strike, fixings(6, from_today));
        for (antithetic, value) in [false, true].into_iter().zip(expected) {
            let results = McAmericanPathEngine::new(simulation(antithetic), McTimeSteps::Total(12))
                .calculate(&option)
                .unwrap();
            check(results.value, value, &format!("{kind:?}"));
        }
    }
}

#[test]
fn early_exercise_is_worth_more_than_any_fixed_strategy() {
    let put = option(Kind::Put, 0.0, 100.0, fixings(6, false));
    let american = |polynomial_type| {
        McAmericanPathEngine::new(simulation(false), McTimeSteps::PerYear(4))
            .with_calibration_samples(4096)
            .with_polynomial_order(3)
            .with_basis_system(polynomial_type)
            .calculate(&put)
    };
    let monomial = american(PolynomialType::Monomial).unwrap().value;
    let laguerre = american(PolynomialType::Laguerre).unwrap().value;
    assert!((monomial - laguerre).abs() < 0.1, "{monomial}, {laguerre}");
    // the European put expiring at each fixing, which can be exercised only
    // there
    for n in 1..=6 {
        let european = option(Kind::Put, 0.0, 100.0, fixings(6, false)[n - 1..n].to_vec());
        let value = McAmericanPathEngine::new(simulation(false), McTimeSteps::PerYear(4))
            .calculate(&european)
            .unwrap()
            .value;
        assert!(value < monomial + 0.1, "fixing {n}: {value} > {monomial}");
    }
    assert!(american(PolynomialType::Legendre).is_err());
}

/// Pays at the first fixing what the first asset is worth at the last.
#[derive(Debug)]
struct Clairvoyant;

impl AdaptedPathPayoff for Clairvoyant {
    fn basis_system_dimension(&self) -> Size {
        1
    }

    fn evaluate_adapted(&self, data: &mut AdaptedValuation<'_>) -> Result<()> {
        let last = data.price(data.fixings() - 1, 0);
        data.set_payment(0, last)
    }
}

#[test]
fn payoffs_cannot_look_into_the_future() {
    let engine = McPathBasketEngine::new(simulation(false), McTimeSteps::PerYear(4));
    let option = PathMultiAssetOption::new(Arc::new(Clairvoyant), fixings(2, false)).unwrap();
    let error = engine.calculate(&option).unwrap_err().to_string();
    assert!(error.contains("looking into the future"), "{error}");
}

#[test]
fn an_option_expires_on_its_last_fixing() {
    let option = option(Kind::Put, 0.0, 100.0, vec![today()]);
    assert!(option.is_expired(today()).unwrap());
    let engine = McAmericanPathEngine::new(simulation(false), McTimeSteps::PerYear(4));
    check(engine.calculate(&option).unwrap().value, 0.0, "expired");
    assert!(PathMultiAssetOption::new(Arc::new(Clairvoyant), vec![]).is_err());
}
