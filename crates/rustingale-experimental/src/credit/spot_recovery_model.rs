//! Recoveries correlated with the defaults
//! (`ql/experimental/credit/spotlosslatentmodel.hpp`).

use rustingale_core::{Real, Result, Size, ql_require};
use rustingale_math::integrals::GaussLegendreIntegration;

use super::conditional_loss_model::ConditionalLossModel;
use super::constant_loss_model::check_recoveries;
use crate::math::{Copula, LatentModel};

/// Nodes of the average of the recovery over the defaults before a date.
const QUADRATURE_ORDER: Size = 16;

/// Defaults and recoveries driven by the same [`LatentModel`]
/// (`QuantLib::SpotRecoveryLatentModel`).
///
/// The first half of the latent variables are those of the defaults of the
/// names, as in [`ConstantLossModel`](super::ConstantLossModel), and the
/// second half those of their recoveries. The recovery rate on default is
/// `Phi((W - c y) / (a s) + sqrt(1 + 1/a^2) Phi^-1(R))`, where `W` is the
/// variable of the recovery, `y` that of the default, `c` their correlation,
/// `s = sqrt(1 - c^2)` and `R` the average recovery, which it keeps whenever
/// the default happens. The larger `a`, the closer is the recovery to `R`.
///
/// See Y. Li, "A dynamic correlation modelling framework with consistent
/// stochastic recovery" (2009), and H. Li, "Extension of spot recovery model
/// for Gaussian copula" (2009). The expected recoveries given the factors
/// are exact for Gaussian copulas only.
///
/// Three deviations from C++, so that the model keeps the expected loss of
/// each name as intended: the correlation of `y` and `W` is the sum of the
/// products of their weights, not the root of the sum of the squares of
/// those; the expected recovery given the factors depends on them with the
/// weights of the recovery, not of the default; and, for a default by a date,
/// it is the average over the time of the default, not what is recovered on
/// the last day.
#[derive(Debug, Clone)]
pub struct SpotRecoveryModel<C> {
    latent: LatentModel<C>,
    recoveries: Vec<Real>,
    /// The parameter `a`.
    dispersion: Real,
    names: Vec<Name>,
    /// Between 0 and 1.
    quadrature: Vec<(Real, Real)>,
}

/// What can be computed once for each name.
#[derive(Debug, Clone, Copy)]
struct Name {
    /// Of the default and the recovery variables.
    correlation: Real,
    /// What remains of it: `sqrt(1 - correlation^2)`.
    independent: Real,
    /// The quantile of the average recovery; `None` if it is 0 or 1.
    recovery_quantile: Option<Real>,
}

impl<C: Copula> SpotRecoveryModel<C> {
    /// Model with two variables for each name in `latent`, the average
    /// `recoveries` and the parameter `a` of the paper (`modelA`).
    ///
    /// # Errors
    /// Returns an error if there are not two variables for each recovery, a
    /// recovery is not in `[0, 1]` or the parameter is not positive.
    pub fn new(latent: LatentModel<C>, recoveries: Vec<Real>, a: Real) -> Result<Self> {
        ql_require!(
            latent.size() == 2 * recoveries.len(),
            "{} latent variables given for the defaults and recoveries of {} names",
            latent.size(),
            recoveries.len()
        );
        check_recoveries(&recoveries)?;
        ql_require!(a > 0.0, "model parameter ({a}) must be positive");
        let names = recoveries
            .iter()
            .enumerate()
            .map(|(name, &recovery)| {
                let variable = name + recoveries.len();
                let correlation = latent.correlation(name, variable);
                Ok(Name {
                    correlation,
                    independent: (1.0 - correlation * correlation).sqrt(),
                    recovery_quantile: (recovery > 0.0 && recovery < 1.0)
                        .then(|| {
                            latent
                                .copula()
                                .inverse_cumulative_latent(recovery, variable)
                        })
                        .transpose()?,
                })
            })
            .collect::<Result<_>>()?;
        let legendre = GaussLegendreIntegration::new(QUADRATURE_ORDER)?;
        let quadrature = legendre
            .x()
            .iter()
            .zip(legendre.weights())
            .map(|(x, weight)| (0.5 * (1.0 + x), 0.5 * weight))
            .collect();
        Ok(Self {
            latent,
            recoveries,
            dispersion: a,
            names,
            quadrature,
        })
    }

    /// The recovery rate of `name` when its default variable is `default` and
    /// that of its recovery is `recovery` (`conditionalRecovery`).
    pub(super) fn recovery(&self, name: Size, default: Real, recovery: Real) -> Real {
        let Name {
            correlation,
            independent,
            recovery_quantile,
        } = self.names[name];
        let Some(quantile) = recovery_quantile else {
            return self.recoveries[name];
        };
        let a = self.dispersion;
        self.latent.copula().cumulative_latent(
            (recovery - correlation * default) / (a * independent)
                + (1.0 + 1.0 / (a * a)).sqrt() * quantile,
            name + self.recoveries.len(),
        )
    }

    /// The expected recovery rate of `name` given the `factors` and that it
    /// defaults when its variable is `default`: just on the date of which
    /// that is the threshold (`expCondRecoveryInvPinvRR`).
    pub fn expected_spot_recovery(&self, name: Size, default: Real, factors: &[Real]) -> Real {
        let Name {
            correlation,
            independent,
            recovery_quantile,
        } = self.names[name];
        let Some(quantile) = recovery_quantile else {
            return self.recoveries[name];
        };
        let variable = name + self.recoveries.len();
        let a = self.dispersion;
        let own = self.latent.idiosyncratic_weight(variable);
        self.latent.copula().cumulative_idiosyncratic(
            (self.latent.latent_value(variable, factors, 0.0) - correlation * default
                + independent * (1.0 + a * a).sqrt() * quantile)
                / (own * own + (a * independent).powi(2)).sqrt(),
        )
    }
}

impl<C: Copula> ConditionalLossModel for SpotRecoveryModel<C> {
    type Copula = C;

    fn latent_model(&self) -> &LatentModel<C> {
        &self.latent
    }

    fn recovery_rates(&self) -> &[Real] {
        &self.recoveries
    }

    fn conditional_recovery(&self, name: Size, threshold: Option<Real>, factors: &[Real]) -> Real {
        let p = self.conditional_default_probability(name, threshold, factors);
        self.quadrature
            .iter()
            .map(|(x, weight)| {
                // a quantile of the default variable below the threshold
                self.latent
                    .copula()
                    .inverse_cumulative_idiosyncratic(x * p)
                    .map(|z| {
                        let default = self.latent.latent_value(name, factors, z);
                        weight * self.expected_spot_recovery(name, default, factors)
                    })
            })
            .sum::<Result<Real>>()
            // no default is possible
            .unwrap_or(self.recoveries[name])
    }
}
