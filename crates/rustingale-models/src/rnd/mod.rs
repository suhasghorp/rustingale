//! Risk-neutral terminal probability density calculators matching
//! `ql/methods/finitedifferences/utilities/{riskneutraldensitycalculator,bsmrndcalculator,gbsmrndcalculator,cevrndcalculator,squarerootprocessrndcalculator,hestonrndcalculator,smilesectionrndcalculator,localvolrndcalculator}.hpp`.

pub mod bsm;
pub mod cev;
pub mod heston;
pub mod local_vol;
pub mod smile_section;
pub mod square_root;

pub use bsm::{BsmRndCalculator, GbsmRndCalculator};
pub use cev::CevRndCalculator;
pub use heston::HestonRndCalculator;
pub use local_vol::{FdmLocalVolFwdOp, LocalVolRndCalculator};
pub use smile_section::SmileSectionRndCalculator;
pub use square_root::SquareRootProcessRndCalculator;

use rustingale_core::{Real, Result, Size, Time};
use rustingale_math::solvers1d::Brent;

/// Interface for risk-neutral terminal probability density, CDF, and inverse CDF
/// calculators (`QuantLib::RiskNeutralDensityCalculator`).
pub trait RiskNeutralDensityCalculator: Send + Sync {
    /// Probability density function at coordinate `x` and time `t`.
    fn pdf(&self, x: Real, t: Time) -> Result<Real>;

    /// Cumulative distribution function at coordinate `x` and time `t`.
    fn cdf(&self, x: Real, t: Time) -> Result<Real>;

    /// Inverse cumulative distribution function (quantile) at probability `q` and time `t`.
    fn invcdf(&self, q: Real, t: Time) -> Result<Real>;
}

/// Generic numerical inverse-CDF helper using Brent root finding on [`RiskNeutralDensityCalculator::cdf`]
/// (`QuantLib::RiskNeutralDensityCalculator::InvCDFHelper`).
#[derive(Debug, Clone, Copy)]
pub struct InvCdfHelper<'a, C: RiskNeutralDensityCalculator + ?Sized> {
    calculator: &'a C,
    guess: Real,
    accuracy: Real,
    max_evaluations: Size,
    step_size: Real,
}

impl<'a, C: RiskNeutralDensityCalculator + ?Sized> InvCdfHelper<'a, C> {
    /// Creates a new `InvCdfHelper` for `calculator` with initial `guess`, `accuracy`,
    /// `max_evaluations`, and bracket expansion `step_size`.
    #[must_use]
    pub const fn new(
        calculator: &'a C,
        guess: Real,
        accuracy: Real,
        max_evaluations: Size,
        step_size: Real,
    ) -> Self {
        Self {
            calculator,
            guess,
            accuracy,
            max_evaluations,
            step_size,
        }
    }

    /// Creates an `InvCdfHelper` with QuantLib's default step size `0.01`.
    #[must_use]
    pub const fn with_default_step(
        calculator: &'a C,
        guess: Real,
        accuracy: Real,
        max_evaluations: Size,
    ) -> Self {
        Self::new(calculator, guess, accuracy, max_evaluations, 0.01)
    }

    /// Solves $\mathrm{cdf}(x, t) = p$ for $x$.
    pub fn inverse_cdf(&self, p: Real, t: Time) -> Result<Real> {
        let mut solver = Brent::new();
        solver.set_max_evaluations(self.max_evaluations);
        solver.solve_with_step(
            |x| self.calculator.cdf(x, t).unwrap_or(Real::NAN) - p,
            self.accuracy,
            self.guess,
            self.step_size,
        )
    }
}
