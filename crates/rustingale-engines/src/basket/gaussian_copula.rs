//! Spread options on smile-implied marginals joined by a Gaussian copula
//! (`ql/pricingengines/basket/gaussiancopulaspreadengine.{hpp,cpp}`).

use std::f64::consts::{PI, SQRT_2};
use std::sync::Arc;

use rustingale_core::{Payoff, QL_EPSILON, Real, Result, Size, ql_require};
use rustingale_instruments::{BasketOption, BasketType, OptionResults, PricingEngine};
use rustingale_math::distributions::CumulativeNormalDistribution;
use rustingale_math::integrals::GaussHermiteIntegration;
use rustingale_models::processes::GeneralizedBlackScholesProcess;
use rustingale_models::rnd::SmileSectionRndCalculator;
use rustingale_termstructures::volatility::{AtmSmileSection, BlackVolSmileSection, SmileSection};
use rustingale_time::ExerciseType;

use super::extractor;
use super::single_factor::plain_vanilla;
use crate::vanilla::expired_results;

/// Prices European spread options with each asset's risk-neutral law
/// implied by its volatility smile at maturity, the two joined by a
/// Gaussian copula with correlation `rho` (`QuantLib::GaussianCopulaSpreadEngine`).
///
/// The expectation is a nested Gauss-Hermite quadrature of `points`
/// (default 64) nodes in each direction. Both processes must discount on
/// the same risk-free curve.
#[derive(Clone, Debug)]
pub struct GaussianCopulaSpreadEngine {
    process1: Arc<GeneralizedBlackScholesProcess>,
    process2: Arc<GeneralizedBlackScholesProcess>,
    rho: Real,
    points: Size,
}

impl GaussianCopulaSpreadEngine {
    /// The engine on `process1` and `process2` with correlation `rho`.
    ///
    /// # Errors
    /// Returns an error if `rho` is outside `[-1, 1]` or the processes do
    /// not share their risk-free curve.
    pub fn new(
        process1: Arc<GeneralizedBlackScholesProcess>,
        process2: Arc<GeneralizedBlackScholesProcess>,
        rho: Real,
    ) -> Result<Self> {
        ql_require!(
            (-1.0..=1.0).contains(&rho),
            "correlation must be in [-1, 1], got {rho}"
        );
        ql_require!(
            Arc::ptr_eq(process1.risk_free_rate(), process2.risk_free_rate()),
            "process1 and process2 must share the risk-free term structure (used for \
             discounting the spread payoff)"
        );
        Ok(Self {
            process1,
            process2,
            rho,
            points: 64,
        })
    }

    /// Uses `points` quadrature nodes in each direction.
    #[must_use]
    pub const fn with_points(mut self, points: Size) -> Self {
        self.points = points;
        self
    }
}

impl PricingEngine<BasketOption> for GaussianCopulaSpreadEngine {
    type Results = OptionResults;

    fn calculate(&self, option: &BasketOption) -> Result<OptionResults> {
        let exercise = option.exercise();
        ql_require!(
            exercise.exercise_type() == ExerciseType::European,
            "not a European exercise"
        );
        ql_require!(
            *option.payoff().basket_type() == BasketType::Spread,
            "spread payoff expected"
        );
        let payoff = plain_vanilla(option.payoff().base_payoff()).map_err(|_| {
            rustingale_core::QlError::InvalidArgument("non-plain payoff given".into())
        })?;
        let maturity = exercise.last_date()?;
        let r_ts = self.process1.risk_free_rate();
        if maturity < r_ts.reference_date() {
            return Ok(expired_results());
        }
        if maturity == r_ts.reference_date() {
            let processes = [Arc::clone(&self.process1), Arc::clone(&self.process2)];
            return extractor::expiry_day_results(&processes, option);
        }

        // 1. forwards, discount and smile sections
        let forward = |p: &GeneralizedBlackScholesProcess| -> Result<Real> {
            Ok(
                p.state_variable().value()? * p.dividend_yield().discount(maturity, false)?
                    / p.risk_free_rate().discount(maturity, false)?,
            )
        };
        let df = r_ts.discount(maturity, false)?;
        let marginal = |p: &GeneralizedBlackScholesProcess| -> Result<SmileSectionRndCalculator> {
            let vol_ts = p.black_volatility();
            let t = vol_ts.time_from_reference(maturity);
            let source: Arc<dyn SmileSection> = Arc::new(BlackVolSmileSection::from_time(
                Arc::clone(vol_ts),
                t,
                false,
            )?);
            // 2. the risk-neutral marginals
            SmileSectionRndCalculator::new(Arc::new(AtmSmileSection::new(
                source,
                Some(forward(p)?),
            )))
        };
        let rnd1 = marginal(&self.process1)?;
        let rnd2 = marginal(&self.process2)?;

        // 3. nested Gauss-Hermite quadrature: z = sqrt(2) x, weighted by
        // exp(-x_i^2 - x_j^2) / pi
        let gh = GaussHermiteIntegration::with_order(self.points)?;
        let (x, w) = (gh.x(), gh.weights());
        let phi = CumulativeNormalDistribution::standard();
        let rho_comp = (1.0 - self.rho * self.rho).max(0.0).sqrt();
        let quantile = |rnd: &SmileSectionRndCalculator, z: Real| -> Result<Real> {
            // at extreme nodes Phi saturates to 0 or 1
            let u = phi.value(z).clamp(QL_EPSILON, 1.0 - QL_EPSILON);
            Ok(rnd.invcdf_at_exercise(u)?.exp())
        };

        let mut sum = 0.0;
        for i in 0..gh.order() {
            let z1 = SQRT_2 * x[i];
            let s1 = quantile(&rnd1, z1)?;
            let exp_x1_sq = (-x[i] * x[i]).exp();
            let mut inner_sum = 0.0;
            for j in 0..gh.order() {
                let z2 = self.rho * z1 + rho_comp * (SQRT_2 * x[j]);
                let s2 = quantile(&rnd2, z2)?;
                let kernel = exp_x1_sq * (-x[j] * x[j]).exp();
                inner_sum += w[j] * kernel * payoff.value(s1 - s2);
            }
            sum += w[i] * inner_sum;
        }
        Ok(OptionResults::from_value(df * (1.0 / PI) * sum))
    }
}
