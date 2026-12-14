//! Two-asset spread option engines on forwards
//! (`ql/pricingengines/basket/spreadblackscholesvanillaengine.{hpp,cpp}`,
//! `kirkengine`, `bjerksundstenslandspreadengine` and `pearsonspreadengine`).

use std::sync::Arc;

use rustingale_core::{
    OptionType, PlainVanillaPayoff, QlError, Real, Result, Size, StrikedPayoff, StrikedTypePayoff,
    ql_require,
};
use rustingale_instruments::{BasketOption, BasketType, OptionResults, PricingEngine};
use rustingale_math::distributions::{CumulativeNormalDistribution, NormalDistribution};
use rustingale_math::integrals::{GaussLobattoIntegral, Integrator};
use rustingale_models::processes::GeneralizedBlackScholesProcess;
use rustingale_time::ExerciseType;

use crate::black_calculator::BlackCalculator;
use crate::vanilla::expired_results;

/// The two processes and their correlation (C++
/// `SpreadBlackScholesVanillaEngine`'s members).
#[derive(Clone, Debug)]
pub(super) struct SpreadProcesses {
    pub(super) process1: Arc<GeneralizedBlackScholesProcess>,
    pub(super) process2: Arc<GeneralizedBlackScholesProcess>,
    pub(super) rho: Real,
}

/// What the spread formulas take (the arguments of C++
/// `SpreadBlackScholesVanillaEngine::calculate`).
#[derive(Clone, Copy, Debug)]
pub(super) struct SpreadInputs {
    pub(super) f1: Real,
    pub(super) f2: Real,
    pub(super) strike: Real,
    pub(super) option_type: OptionType,
    pub(super) variance1: Real,
    pub(super) variance2: Real,
    pub(super) df: Real,
}

impl SpreadProcesses {
    /// Prices `option` with `formula`, or gives the expired results.
    pub(super) fn price(
        &self,
        option: &BasketOption,
        formula: impl FnOnce(&SpreadInputs) -> Result<Real>,
    ) -> Result<OptionResults> {
        let risk_free = self.process1.risk_free_rate();
        let exercise = option.exercise();
        ql_require!(
            exercise.exercise_type() == ExerciseType::European,
            "not an European exercise"
        );
        let maturity = exercise.last_date()?;
        if maturity < risk_free.reference_date() {
            return Ok(expired_results());
        }
        let payoff = option.payoff();
        ql_require!(
            *payoff.basket_type() == BasketType::Spread,
            "spread payoff expected"
        );
        let StrikedPayoff::PlainVanilla(base) = payoff.base_payoff() else {
            return Err(QlError::InvalidArgument("non-plain payoff given".into()));
        };
        let forward = |process: &GeneralizedBlackScholesProcess| -> Result<Real> {
            Ok(process.state_variable().value()?
                / process.risk_free_rate().discount(maturity, false)?
                * process.dividend_yield().discount(maturity, false)?)
        };
        let (f1, f2) = (forward(&self.process1)?, forward(&self.process2)?);
        let inputs = SpreadInputs {
            f1,
            f2,
            strike: base.strike(),
            option_type: base.option_type(),
            variance1: self
                .process1
                .black_volatility()
                .black_variance(maturity, f1, false)?,
            variance2: self
                .process2
                .black_volatility()
                .black_variance(maturity, f2, false)?,
            df: risk_free.discount(maturity, false)?,
        };
        Ok(OptionResults::from_value(formula(&inputs)?))
    }
}

/// Builds a spread engine's constructor and its `PricingEngine` impl.
macro_rules! spread_engine {
    ($engine:ident) => {
        impl PricingEngine<BasketOption> for $engine {
            type Results = OptionResults;

            fn calculate(&self, option: &BasketOption) -> Result<OptionResults> {
                self.processes.price(option, |inputs| self.formula(inputs))
            }
        }
    };
}

/// Kirk's approximation for spread options (`QuantLib::KirkEngine`): the
/// spread is priced as an option to exchange the first forward for the
/// second plus the strike, the latter taken as lognormal.
#[derive(Clone, Debug)]
pub struct KirkEngine {
    processes: SpreadProcesses,
}

impl KirkEngine {
    /// Engine on the two processes with correlation `rho`.
    #[must_use]
    pub const fn new(
        process1: Arc<GeneralizedBlackScholesProcess>,
        process2: Arc<GeneralizedBlackScholesProcess>,
        rho: Real,
    ) -> Self {
        Self {
            processes: SpreadProcesses {
                process1,
                process2,
                rho,
            },
        }
    }

    fn formula(&self, i: &SpreadInputs) -> Result<Real> {
        kirk(i, self.processes.rho)
    }
}

spread_engine!(KirkEngine);

/// Kirk's price of the spread.
pub(super) fn kirk(i: &SpreadInputs, rho: Real) -> Result<Real> {
    let shifted = i.f2 + i.strike;
    let weight = i.f2 / shifted;
    let v = (i.variance1 + i.variance2 * weight * weight
        - 2.0 * rho * (i.variance1 * i.variance2).sqrt() * weight)
        .sqrt();
    let black = BlackCalculator::new(i.option_type, 1.0, i.f1 / shifted, v, i.df)?;
    Ok(shifted * black.value())
}

/// Bjerksund and Stensland's (2014) closed form for spread options
/// (`QuantLib::BjerksundStenslandSpreadEngine`).
#[derive(Clone, Debug)]
pub struct BjerksundStenslandSpreadEngine {
    processes: SpreadProcesses,
}

impl BjerksundStenslandSpreadEngine {
    /// Engine on the two processes with correlation `rho`.
    #[must_use]
    pub const fn new(
        process1: Arc<GeneralizedBlackScholesProcess>,
        process2: Arc<GeneralizedBlackScholesProcess>,
        rho: Real,
    ) -> Self {
        Self {
            processes: SpreadProcesses {
                process1,
                process2,
                rho,
            },
        }
    }

    #[expect(
        clippy::unnecessary_wraps,
        reason = "shares the spread formulas' signature"
    )]
    fn formula(&self, i: &SpreadInputs) -> Result<Real> {
        let rho = self.processes.rho;
        let cp = match i.option_type {
            OptionType::Call => 1.0,
            OptionType::Put => -1.0,
        };
        let a = i.f2 + i.strike;
        let b = i.f2 / a;
        let (sigma1, sigma2) = (i.variance1.sqrt(), i.variance2.sqrt());
        let stdev = (i.variance1 + b * b * i.variance2 - 2.0 * rho * b * sigma1 * sigma2).sqrt();
        let lfa = (i.f1 / a).ln();
        let d1 = (lfa
            + (0.5 * i.variance1 + 0.5 * b * b * i.variance2 - b * rho * sigma1 * sigma2))
            / stdev;
        let d2 = (lfa
            + (-0.5 * i.variance1 + i.variance2 * b * (0.5 * b - 1.0) + rho * sigma1 * sigma2))
            / stdev;
        let d3 = (lfa + (-0.5 * i.variance1 + 0.5 * b * b * i.variance2)) / stdev;
        let phi = CumulativeNormalDistribution::standard();
        Ok(i.df
            * cp
            * (i.f1 * phi.value(cp * d1)
                - i.f2 * phi.value(cp * d2)
                - i.strike * phi.value(cp * d3)))
    }
}

spread_engine!(BjerksundStenslandSpreadEngine);

/// Prices spread options by integrating Black prices conditional on the
/// second forward (`QuantLib::PearsonSpreadEngine`).
///
/// The defaults are C++'s: tolerance `1e-10`, at most 10,000 iterations, and
/// 8 standard deviations either side.
#[derive(Clone, Debug)]
pub struct PearsonSpreadEngine {
    processes: SpreadProcesses,
    integration_tolerance: Real,
    max_integration_iterations: Size,
    n_std: Real,
}

impl PearsonSpreadEngine {
    /// Engine on the two processes with correlation `rho`.
    #[must_use]
    pub const fn new(
        process1: Arc<GeneralizedBlackScholesProcess>,
        process2: Arc<GeneralizedBlackScholesProcess>,
        rho: Real,
    ) -> Self {
        Self {
            processes: SpreadProcesses {
                process1,
                process2,
                rho,
            },
            integration_tolerance: 1e-10,
            max_integration_iterations: 10_000,
            n_std: 8.0,
        }
    }

    /// Absolute tolerance of the Gauss-Lobatto integration.
    #[must_use]
    pub const fn with_integration_tolerance(mut self, tolerance: Real) -> Self {
        self.integration_tolerance = tolerance;
        self
    }

    /// Most iterations of the integration.
    #[must_use]
    pub const fn with_max_integration_iterations(mut self, iterations: Size) -> Self {
        self.max_integration_iterations = iterations;
        self
    }

    /// Standard deviations either side to integrate over.
    #[must_use]
    pub const fn with_n_std(mut self, n_std: Real) -> Self {
        self.n_std = n_std;
        self
    }

    fn formula(&self, i: &SpreadInputs) -> Result<Real> {
        let rho = self.processes.rho;
        let (sigma1, sigma2) = (i.variance1.sqrt(), i.variance2.sqrt());
        let sigma1_cond = sigma1 * (1.0 - rho * rho).max(0.0).sqrt();
        let phi = NormalDistribution::standard();
        // a failed Black price cannot happen for a positive strike and
        // forward; it is kept to report rather than hide
        let failure = std::cell::Cell::new(None);
        let integrand = |z: Real| -> Real {
            let f2z = i.f2 * (-0.5 * i.variance2 + sigma2 * z).exp();
            let effective_strike = f2z + i.strike;
            let f1_cond = i.f1 * (rho * sigma1 * z - 0.5 * rho * rho * i.variance1).exp();
            if effective_strike <= 0.0 {
                return phi.value(z) * (f1_cond - effective_strike).max(0.0);
            }
            let payoff = PlainVanillaPayoff::new(i.option_type, effective_strike);
            match BlackCalculator::with_payoff(&payoff.into(), f1_cond, sigma1_cond, 1.0) {
                Ok(black) => phi.value(z) * black.value(),
                Err(error) => {
                    failure.set(Some(error));
                    0.0
                }
            }
        };
        let integrator = GaussLobattoIntegral::with_defaults(
            self.max_integration_iterations,
            self.integration_tolerance,
        )?;
        let undiscounted = integrator.integrate(&integrand, -self.n_std, self.n_std)?;
        if let Some(error) = failure.take() {
            return Err(error);
        }
        Ok(i.df * undiscounted)
    }
}

spread_engine!(PearsonSpreadEngine);
