//! Port of QuantLib `test-suite/squarerootclvmodel.cpp`.
//!
//! C++'s `testForwardSkew` is commented out there ("takes very long") and is
//! not ported.

use std::sync::Arc;

use rustingale_core::{OptionType, Rate, Real, SimpleQuote, Time};
use rustingale_experimental::SquareRootClvModel;
use rustingale_math::distributions::NonCentralCumulativeChiSquareDistribution;
use rustingale_math::integrals::{GaussLobattoIntegral, Integrator, non_central_chi_squared_pdf};
use rustingale_math::interpolations::LagrangeInterpolation;
use rustingale_models::processes::{GeneralizedBlackScholesProcess, SquareRootProcess};
use rustingale_termstructures::black_formula::black_formula;
use rustingale_termstructures::volatility::{
    BlackConstantVol, BlackVolTermStructure, SabrVolTermStructure,
};
use rustingale_termstructures::yields::FlatForward;
use rustingale_time::calendars::NullCalendar;
use rustingale_time::daycounters::{
    Actual360, Actual365Fixed, ActualActual, ActualActualConvention,
};
use rustingale_time::{Calendar, Date, DayCounter, Month, Period, TimeUnit};

fn process(
    today: Date,
    spot: Real,
    q: Rate,
    r: Rate,
    dc: &DayCounter,
    volatility: Arc<dyn BlackVolTermStructure>,
) -> Arc<GeneralizedBlackScholesProcess> {
    Arc::new(GeneralizedBlackScholesProcess::new(
        SimpleQuote::new(spot).into_arc(),
        Arc::new(FlatForward::continuous(today, q, dc.clone()).unwrap()),
        Arc::new(FlatForward::continuous(today, r, dc.clone()).unwrap()),
        volatility,
    ))
}

/// Degrees of freedom and non-centrality of the scaled `process` at `t`.
fn chi_squared(process: &SquareRootProcess, x0: Real, t: Time) -> (Real, Real) {
    let (kappa, theta) = (process.a(), process.b());
    let variance = process.sigma() * process.sigma();
    let decay = (-kappa * t).exp();
    (
        4.0 * theta * kappa / variance,
        4.0 * kappa * decay / (variance * (1.0 - decay)) * x0,
    )
}

/// Value of the out-of-the-money option at `strike`: the integral of the
/// payoff of `g` over the density between `from` and `to`.
fn integrate(
    option_type: OptionType,
    strike: Real,
    g: impl Fn(Real) -> Real,
    (df, ncp): (Real, Real),
    (from, to): (Real, Real),
    accuracy: Real,
) -> Real {
    GaussLobattoIntegral::with_defaults(1000, accuracy)
        .unwrap()
        .integrate(
            &|x| {
                let payoff = (option_type.sign() * (g(x) - strike)).max(0.0);
                payoff * non_central_chi_squared_pdf(df, ncp, x)
            },
            from,
            to,
        )
        .unwrap()
}

fn out_of_the_money(strike: Real, forward: Real) -> OptionType {
    if strike > forward {
        OptionType::Call
    } else {
        OptionType::Put
    }
}

#[test]
fn test_square_root_clv_vanilla_pricing() {
    let today = Date::new(5, Month::October, 2016).unwrap();
    let dc = DayCounter::new(ActualActual::new(ActualActualConvention::ISDA));
    let date = today + Period::new(3, TimeUnit::Months);
    let t = dc.year_fraction(today, date);
    let (r, q, volatility) = (0.08, 0.03, 0.3);
    let flat = BlackConstantVol::new(
        today,
        Calendar::new(NullCalendar::new()),
        volatility,
        dc.clone(),
    );
    let bs = process(today, 100.0, q, r, &dc, Arc::new(flat));
    let kernel = SquareRootProcess::new(0.06, 1.0, 0.2, 0.09);
    let model = SquareRootClvModel::new(bs, kernel.clone(), vec![date], 14)
        .unwrap()
        .with_probability_bounds(1.0e-14, 1.0 - 1.0e-14)
        .unwrap();
    let x = model.collocation_points_x(date).unwrap();
    let y = model.collocation_points_y(date).unwrap();
    let range = (x[0], x[13]);
    let polynomial =
        LagrangeInterpolation::new(x.as_slice().to_vec(), y.as_slice().to_vec()).unwrap();

    let forward = 100.0 * ((r - q) * t).exp();
    let discount = (-r * t).exp();
    for strike in [50.0, 75.0, 100.0, 125.0, 150.0, 200.0] {
        let option_type = out_of_the_money(strike, forward);
        let expected = black_formula(
            option_type,
            strike,
            forward,
            volatility * t.sqrt(),
            discount,
            0.0,
        )
        .unwrap();
        let calculated = discount
            * integrate(
                option_type,
                strike,
                |x| polynomial.value(x).unwrap(),
                chi_squared(&kernel, 0.09, t),
                range,
                1.0e-6,
            );
        assert!(
            (calculated - expected).abs() <= 5.0e-3,
            "{strike}: {calculated} against {expected}"
        );
    }
}

#[test]
fn test_square_root_clv_mapping_function() {
    let today = Date::new(16, Month::October, 2016).unwrap();
    let maturity = today + Period::new(1, TimeUnit::Years);
    let dc = DayCounter::new(Actual365Fixed::new());
    let (r, q) = (0.05, 0.02);
    let sabr = Arc::new(SabrVolTermStructure::new(
        0.2,
        0.95,
        0.8,
        -0.9,
        100.0,
        r,
        today,
        dc.clone(),
    ));
    let bs = process(today, 100.0, q, r, &dc, Arc::clone(&sabr) as _);
    let mut dates = vec![today + Period::new(3, TimeUnit::Months)];
    while dates[dates.len() - 1] < maturity {
        dates.push(dates[dates.len() - 1] + Period::new(1, TimeUnit::Weeks));
    }
    let kernel = SquareRootProcess::new(0.09, 1.0, 0.2, 0.09);
    let model = SquareRootClvModel::new(bs, kernel.clone(), dates, 14)
        .unwrap()
        .with_probability_bounds(1.0e-10, 1.0 - 1.0e-10)
        .unwrap();
    let g = model.mapping().unwrap();

    for days in [92, 182, 183, 184, 185, 186, 365] {
        let date = today + days;
        let t = dc.year_fraction(today, date);
        let forward = 100.0 * ((r - q) * t).exp();
        let discount = (-r * t).exp();
        let x = model.collocation_points_x(date).unwrap();
        for strike in [80.0, 100.0, 120.0] {
            let option_type = out_of_the_money(strike, forward);
            let std_dev = sabr.black_variance_time(t, strike, false).unwrap().sqrt();
            let expected =
                black_formula(option_type, strike, forward, std_dev, discount, 0.0).unwrap();
            let calculated = discount
                * integrate(
                    option_type,
                    strike,
                    |x| g.value(t, x).unwrap(),
                    chi_squared(&kernel, 0.09, t),
                    (x[0], x[13]),
                    1.0e-3,
                );
            assert!(
                expected <= 0.01 || ((calculated - expected) / calculated).abs() <= 0.075,
                "{days} days, {strike}: {calculated} against {expected}"
            );
        }
    }
}

/// The normal model's SABR market, on a square-root kernel.
fn sabr_model(dates: Vec<Date>, order: usize) -> SquareRootClvModel {
    let dc = DayCounter::new(Actual360::new());
    let sabr = SabrVolTermStructure::new(0.2, 0.5, 0.2, -0.9, 1.0, 0.03, june(), dc.clone());
    let bs = process(june(), 1.0, 0.0, 0.03, &dc, Arc::new(sabr));
    let kernel = SquareRootProcess::new(0.09, 1.0, 0.2, 0.09);
    SquareRootClvModel::new(bs, kernel, dates, order).unwrap()
}

fn june() -> Date {
    Date::new(22, Month::June, 2016).unwrap()
}

/// The points and the mapping of QuantLib 1.44 without bounds.
///
/// Its points at the first maturities are off by up to 0.01 (see
/// `GaussNonCentralChiSquaredPolynomial`), so the mapping at 0.05, 0.1 and 2
/// years is that of its distribution functions and interpolation on points
/// computed exactly.
#[test]
fn test_mapping_against_quantlib() {
    #[rustfmt::skip]
    let x = [6.2229593064349897, 12.634764797291428, 20.515271020761755, 30.008201715896735, 41.363983903449977, 55.040576944010802, 71.957032093247335, 94.519663649372305];
    #[rustfmt::skip]
    let y = [0.63288084631386199, 0.8306656553420545, 0.99437331926277772, 1.1397441294646558, 1.27370368251703, 1.401096830265955, 1.527164927229224, 1.6618871492711929];
    // unsorted, as C++ allows
    let dates = [720, 18, 360, 90, 180].map(|days| june() + days).to_vec();
    let model = sabr_model(dates, 8);
    let calculated_x = model.collocation_points_x(june() + 180).unwrap();
    let calculated_y = model.collocation_points_y(june() + 180).unwrap();
    for i in 0..8 {
        assert!((calculated_x[i] - x[i]).abs() < 1.0e-6, "{calculated_x:?}");
        assert!((calculated_y[i] - y[i]).abs() < 1.0e-7, "{calculated_y:?}");
        let q = model.cdf(june() + 180, calculated_y[i]).unwrap();
        assert!((model.inv_cdf(june() + 180, q).unwrap() - y[i]).abs() < 1.0e-6);
    }

    let g = model.mapping().unwrap();
    for (t, x, expected) in [
        (0.05, 10.0, 0.52870479826700489),
        (0.05, 30.0, 0.61914172023853453),
        (0.1, 10.0, 0.55873427833593181),
        (0.1, 30.0, 0.69440842643089418),
        (0.8, 10.0, 0.85139202045403706),
        (0.8, 30.0, 1.3104759531888241),
        (2.0, 10.0, 1.0989731349711784),
        (2.0, 30.0, 1.7673755257955877),
    ] {
        let calculated = g.value(t, x).unwrap();
        assert!(
            (calculated - expected).abs() < 1.0e-8,
            "g({t}, {x}): {calculated} against {expected}"
        );
    }
    for t in [0.0, 0.049, 2.01] {
        assert!(g.value(t, 10.0).is_err());
    }
}

/// C++'s points start below the lower bound: at 3.58 here, where the 0.1%
/// quantile is 4.34.
#[test]
fn bounded_points_span_the_quantiles() {
    let date = june() + 180;
    let free = sabr_model(vec![date], 8);
    let x = free.collocation_points_x(date).unwrap();
    let bounded = free.clone().with_probability_bounds(0.001, 0.999).unwrap();
    let b = bounded.collocation_points_x(date).unwrap();
    // the 0.1% quantile is below the first point; both from Boost
    assert!((b[0] - x[0]).abs() < 1.0e-10);
    assert!((b[7] - 57.066393920096843).abs() < 1.0e-8, "{b:?}");
    // evenly squeezed
    let ratio = (b[3] - b[0]) / (b[7] - b[0]);
    assert!((ratio - (x[3] - x[0]) / (x[7] - x[0])).abs() < 1.0e-12);

    let both = free.clone().with_probability_bounds(0.05, 0.95).unwrap();
    let b = both.collocation_points_x(date).unwrap();
    let (df, ncp) = chi_squared(&SquareRootProcess::new(0.09, 1.0, 0.2, 0.09), 0.09, 0.5);
    let distribution = NonCentralCumulativeChiSquareDistribution::new(df, ncp).unwrap();
    assert!((distribution.value(b[0]) - 0.05).abs() < 1.0e-10);
    assert!((distribution.value(b[7]) - 0.95).abs() < 1.0e-10);

    for (p_min, p_max) in [(0.0, 0.9), (0.1, 1.0), (0.6, 0.4)] {
        assert!(free.clone().with_probability_bounds(p_min, p_max).is_err());
    }
    assert!(free.collocation_points_x(june()).is_err());
    assert!(sabr_model(vec![], 8).mapping().is_err());
}
