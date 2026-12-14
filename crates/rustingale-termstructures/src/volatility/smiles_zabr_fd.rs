//! ZABR evaluations that solve a PDE: the `fdPrice` and `fullFdPrice` methods
//! of `ql/termstructures/volatility/zabr.{hpp,cpp}` and the parts of
//! `ql/termstructures/volatility/zabrsmilesection.hpp` that use them.

use std::sync::Arc;

use rustingale_core::{
    OptionType, QlError, Rate, Real, Result, Size, Volatility, close, ql_require,
};
use rustingale_math::distributions::InverseCumulativeNormal;
use rustingale_math::interpolations::{
    BicubicSpline, BoundaryCondition, CubicInterpolation, DerivativeApprox, ZabrEvaluation,
    ZabrModel,
};
use rustingale_math::{Array, Matrix};
use rustingale_methods::finitedifferences::{
    Concentrating1dMesher, Fdm1dMesher, FdmBackwardSolver, FdmBoundaryConditionSet, FdmMesher,
    FdmMesherComposite, FdmSchemeDesc, FdmZabrOp, Predefined1dMesher,
};

use super::smiles_fdm::{ConcentratingMesher1d, TripleBandOp1d};
use super::smiles_svi_zabr::{ZabrSmileEvaluation, ZabrSmileSection, implied_volatility};
use crate::black_formula::black_formula_implied_std_dev;

const DEFAULT_MONEYNESS: [Real; 21] = [
    0.0, 0.01, 0.05, 0.10, 0.25, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 1.0, 1.25, 1.5, 1.75, 2.0,
    5.0, 7.5, 10.0, 15.0, 20.0,
];

/// Implicit Euler steps that damp the kink of the payoff in both PDEs.
const DAMPING_STEPS: Size = 5;

/// ZABR evaluation through the equivalent local volatility
/// (`QuantLib::ZabrLocalVolatility`): one Dupire PDE in the strike gives the
/// calls of all strikes.
#[derive(Debug, Clone, Copy, Default)]
pub struct ZabrLocalVolatility;

/// ZABR evaluation by the full two-dimensional PDE (`QuantLib::ZabrFullFd`).
///
/// It makes no small-time approximation, and it is slow: each strike of the
/// section's grid needs its own PDE. A smaller refinement of the grid than
/// the one for [`ZabrLocalVolatility`] is usual.
#[derive(Debug, Clone, Copy, Default)]
pub struct ZabrFullFd;

impl ZabrEvaluation for ZabrLocalVolatility {
    /// Solves one PDE per strike. C++ builds a whole section per parameter
    /// set instead and interpolates its prices.
    fn evaluate_volatility(model: &ZabrModel, strike: Rate) -> Result<Volatility> {
        // The second strike only keeps the grid's far end where a section
        // with the default moneyness has it.
        let top = 20.0 * model.forward();
        let calls = if strike < top {
            local_volatility_calls(model, &[strike, top])?
        } else {
            local_volatility_calls(model, &[strike])?
        };
        Ok(black_volatility_of_call(model, strike, calls[0]))
    }
}

impl ZabrEvaluation for ZabrFullFd {
    /// Solves one PDE per strike. C++ builds a whole section per parameter
    /// set instead and interpolates its prices.
    fn evaluate_volatility(model: &ZabrModel, strike: Rate) -> Result<Volatility> {
        Ok(black_volatility_of_call(
            model,
            strike,
            full_pde_call(model, strike)?,
        ))
    }
}

impl ZabrSmileEvaluation for ZabrLocalVolatility {
    fn eval_option_price(
        section: &ZabrSmileSection<Self>,
        strike: Rate,
        option_type: OptionType,
        discount: Real,
    ) -> Result<Real> {
        interpolated_option_price(section, strike, option_type, discount)
    }

    fn eval_volatility(section: &ZabrSmileSection<Self>, strike: Rate) -> Result<Volatility> {
        implied_volatility(section, strike)
    }

    fn pde_call_prices(model: &ZabrModel, strikes: &[Rate]) -> Option<Result<Vec<Real>>> {
        Some(local_volatility_calls(model, strikes))
    }
}

impl ZabrSmileEvaluation for ZabrFullFd {
    fn eval_option_price(
        section: &ZabrSmileSection<Self>,
        strike: Rate,
        option_type: OptionType,
        discount: Real,
    ) -> Result<Real> {
        interpolated_option_price(section, strike, option_type, discount)
    }

    fn eval_volatility(section: &ZabrSmileSection<Self>, strike: Rate) -> Result<Volatility> {
        implied_volatility(section, strike)
    }

    fn pde_call_prices(model: &ZabrModel, strikes: &[Rate]) -> Option<Result<Vec<Real>>> {
        Some(strikes.iter().map(|&k| full_pde_call(model, k)).collect())
    }
}

fn interpolated_option_price<E: ZabrSmileEvaluation>(
    section: &ZabrSmileSection<E>,
    strike: Rate,
    option_type: OptionType,
    discount: Real,
) -> Result<Real> {
    let call = section
        .call_prices()
        .ok_or_else(|| QlError::InvalidOperation("no ZABR PDE prices to interpolate".into()))?
        .value(strike)?;
    Ok(discount
        * match option_type {
            OptionType::Call => call,
            OptionType::Put => call - (section.model().forward() - strike),
        })
}

/// Black volatility of an undiscounted call, zero if it has none.
fn black_volatility_of_call(model: &ZabrModel, strike: Rate, call: Real) -> Volatility {
    black_formula_implied_std_dev(
        OptionType::Call,
        strike,
        model.forward(),
        call,
        1.0,
        0.0,
        None,
        1.0e-6,
        100,
    )
    .map_or(0.0, |s| s / model.expiry_time().sqrt())
}

/// Undiscounted call prices interpolated between PDE prices and extrapolated
/// exponentially above the last strike.
#[derive(Debug, Clone)]
pub(super) struct ZabrCallPrices {
    max_strike: Real,
    spline: CubicInterpolation,
    exp_a: Real,
    exp_b: Real,
}

impl ZabrCallPrices {
    /// Prices for evaluation `E` at `moneyness` times the forward, with
    /// `refinement` strikes between each two; `None` if `E` uses no PDE.
    pub(super) fn new<E: ZabrSmileEvaluation>(
        model: &ZabrModel,
        moneyness: &[Real],
        refinement: Size,
    ) -> Result<Option<Self>> {
        let strikes = strike_grid(model.forward(), moneyness, refinement);
        let Some(prices) = E::pde_call_prices(model, &strikes) else {
            return Ok(None);
        };
        let Some(&max_strike) = strikes.last() else {
            return Err(QlError::InvalidArgument("empty ZABR strike grid".into()));
        };
        let all_strikes = std::iter::once(0.0).chain(strikes).collect();
        let all_prices = std::iter::once(model.forward()).chain(prices?).collect();
        let mut spline = natural_spline(all_strikes, all_prices)?;
        spline.enable_extrapolation();

        // Match the price and the slope at the last strike.
        let eps = 1.0e-5;
        let last = spline.value_with_extrapolation(max_strike, true)?;
        let slope = (spline.value_with_extrapolation(max_strike - eps, true)? - last) / eps;
        let exp_a = slope / last;
        Ok(Some(Self {
            max_strike,
            spline,
            exp_a,
            exp_b: last.ln() + exp_a * max_strike,
        }))
    }

    fn value(&self, strike: Rate) -> Result<Real> {
        if strike <= self.max_strike {
            self.spline.value_with_extrapolation(strike, true)
        } else {
            Ok((-self.exp_a * strike + self.exp_b).exp())
        }
    }
}

fn strike_grid(forward: Real, moneyness: &[Real], refinement: Size) -> Vec<Rate> {
    let moneyness = if moneyness.is_empty() {
        DEFAULT_MONEYNESS.as_slice()
    } else {
        moneyness
    };
    let mut strikes: Vec<Rate> = Vec::with_capacity(moneyness.len() * (refinement + 1));
    for strike in moneyness.iter().map(|m| m * forward).filter(|&k| k > 0.0) {
        if let Some(&previous) = strikes.last() {
            let step = (strike - previous) / (refinement + 1) as Real;
            strikes.extend((1..=refinement).map(|j| previous + j as Real * step));
        }
        strikes.push(strike);
    }
    strikes
}

fn natural_spline(x: Vec<Real>, y: Vec<Real>) -> Result<CubicInterpolation> {
    CubicInterpolation::new(
        x,
        y,
        DerivativeApprox::Spline,
        true,
        BoundaryCondition::SecondDerivative,
        0.0,
        BoundaryCondition::SecondDerivative,
        0.0,
    )
}

/// Calls at the increasing `strikes` from the Dupire PDE of the equivalent
/// local volatility (`ZabrModel::fdPrice`).
///
/// The grid always reaches past the forward; C++ fails if the strikes end
/// below two thirds of it.
fn local_volatility_calls(model: &ZabrModel, strikes: &[Rate]) -> Result<Vec<Real>> {
    let (Some(&first), Some(&last)) = (strikes.first(), strikes.last()) else {
        return Err(QlError::InvalidArgument("empty ZABR strike grid".into()));
    };
    let (forward, expiry) = (model.forward(), model.expiry_time());
    let start = (0.5 * first).min(0.00001);
    let end = (1.5 * last.max(forward)).max(0.10);
    let mesher = ConcentratingMesher1d::new(start, end, 500, Some((forward, 0.1)), true)?;

    let half_variance = mesher
        .locations
        .iter()
        .map(|&k| model.local_volatility(k).map(|v| 0.5 * v * v))
        .collect::<Result<Vec<Real>>>()?;
    let op = TripleBandOp1d::second_derivative(&mesher).mult(&half_variance);

    let steps = (expiry * 24.0).ceil() as Size;
    let dt = expiry / (steps + DAMPING_STEPS) as Real;
    let mut calls: Vec<Real> = mesher
        .locations
        .iter()
        .map(|&k| (forward - k).max(0.0))
        .collect();
    for _ in 0..DAMPING_STEPS {
        calls = op.solve_splitting(&calls, -dt, 1.0)?;
    }
    for _ in 0..steps {
        let explicit: Vec<Real> = calls
            .iter()
            .zip(op.apply(&calls)?)
            .map(|(c, change)| c + 0.5 * dt * change)
            .collect();
        calls = op.solve_splitting(&explicit, -0.5 * dt, 1.0)?;
    }

    let solution = natural_spline(mesher.locations, calls)?;
    strikes.iter().map(|&k| solution.value(k)).collect()
}

/// Call at `strike` from the PDE in the forward and the volatility
/// (`ZabrModel::fullFdPrice`).
fn full_pde_call(model: &ZabrModel, strike: Rate) -> Result<Real> {
    const SIZE: Size = 100;
    const DENSITY: Real = 0.1;
    let (forward, expiry, alpha) = (model.forward(), model.expiry_time(), model.alpha());
    ql_require!(strike > 0.0, "strike ({strike}) must be positive");
    ql_require!(forward > 0.0, "forward ({forward}) must be positive");

    // Both grids span 1.5 times the 99% quantiles of lognormal variables.
    let width = 1.5 * InverseCumulativeNormal::standard().value(0.99) * expiry.sqrt();
    let vol_width = width * model.standardized_nu();
    let forward_width = width * alpha * forward.powf(model.beta() - 1.0);
    let v_min = alpha * (-vol_width).exp();
    let v_max = (alpha * vol_width.exp()).min(2.0);
    let f_min = (forward * (-forward_width).exp()).min(0.5 * strike);
    let f_max = (forward * forward_width.exp())
        .min((1.5 * strike).max(2.0))
        .max(1.5 * strike);

    let f_mesher = forward_mesher(forward, strike, f_min, f_max, SIZE, DENSITY)?;
    let v_mesher =
        Concentrating1dMesher::single_point(v_min, v_max, SIZE, Some((alpha, DENSITY)), true)?;
    let (f, v) = (f_mesher.locations().to_vec(), v_mesher.locations().to_vec());
    let mesher: Arc<dyn FdmMesher> = Arc::new(FdmMesherComposite::from_2d(
        Arc::new(f_mesher),
        Arc::new(v_mesher),
    )?);

    let mut values: Array = mesher
        .locations(0)
        .iter()
        .map(|&f| (f - strike).max(0.0))
        .collect();
    let op = FdmZabrOp::new(
        &mesher,
        model.beta(),
        model.standardized_nu(),
        model.rho(),
        model.gamma(),
    )?;
    let steps = (24.0 * expiry + 1.0) as Size;
    FdmBackwardSolver::new(
        Box::new(op),
        FdmBoundaryConditionSet::default(),
        None,
        FdmSchemeDesc::hundsdorfer(),
    )
    .rollback(&mut values, expiry, 0.0, steps, DAMPING_STEPS)?;

    let mut surface = Matrix::zeros(v.len(), f.len());
    for (j, row) in values.as_slice().chunks(f.len()).enumerate() {
        for (i, &value) in row.iter().enumerate() {
            surface[(j, i)] = value;
        }
    }
    BicubicSpline::new(f, v, surface)?.value(forward, alpha)
}

/// Grid of `size` points in the forward, concentrated at the forward and at
/// the strike: two grids that meet halfway between them.
fn forward_mesher(
    forward: Real,
    strike: Rate,
    f_min: Real,
    f_max: Real,
    size: Size,
    density: Real,
) -> Result<Predefined1dMesher> {
    let (low, high) = (forward.min(strike), forward.max(strike));
    let middle = Real::midpoint(low, high);
    let share = (middle - f_min) / (f_max - f_min);
    // Both grids have the middle, so together they get one point more.
    let lower_size = ((share * size as Real).ceil() as Size).max(4);
    let lower =
        Concentrating1dMesher::single_point(f_min, middle, lower_size, Some((low, density)), true)?;
    let upper = Concentrating1dMesher::single_point(
        middle,
        f_max,
        size + 1 - lower_size,
        Some((high, density)),
        true,
    )?;
    debug_assert!(close(lower.locations()[lower_size - 1], middle));
    let points: Vec<Real> = lower
        .locations()
        .iter()
        .chain(&upper.locations()[1..])
        .copied()
        .collect();
    Predefined1dMesher::new(&points)
}
