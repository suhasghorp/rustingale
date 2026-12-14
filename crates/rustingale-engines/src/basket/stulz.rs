//! Stulz's formulas for options on the minimum or maximum of two assets
//! (`ql/pricingengines/basket/stulzengine.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_core::{
    OptionType, QlError, Real, Result, StrikedPayoff, StrikedTypePayoff, ql_require,
};
use rustingale_instruments::{BasketOption, BasketType, OptionResults, PricingEngine};
use rustingale_math::distributions::{
    BivariateCumulativeNormalDistribution, CumulativeNormalDistribution,
};
use rustingale_models::processes::GeneralizedBlackScholesProcess;
use rustingale_termstructures::black_formula::black_formula;
use rustingale_time::ExerciseType;

use crate::vanilla::expired_results;

/// Prices European options on the minimum or maximum of two assets
/// (`QuantLib::StulzEngine`; Stulz 1982, as in Haug's "Option Pricing
/// Formulas").
///
/// Puts come from calls by `put(K) = K D - call(0) + call(K)`. The forwards
/// use each asset's dividend yield, which, as C++ warns, the formulas were
/// not derived for.
#[derive(Clone, Debug)]
pub struct StulzEngine {
    process1: Arc<GeneralizedBlackScholesProcess>,
    process2: Arc<GeneralizedBlackScholesProcess>,
    rho: Real,
}

impl StulzEngine {
    /// Engine on the two processes with correlation `rho`.
    #[must_use]
    pub const fn new(
        process1: Arc<GeneralizedBlackScholesProcess>,
        process2: Arc<GeneralizedBlackScholesProcess>,
        rho: Real,
    ) -> Self {
        Self {
            process1,
            process2,
            rho,
        }
    }
}

/// The two forwards, variances and discount, and the correlation.
#[derive(Clone, Copy)]
struct TwoAssets {
    forward1: Real,
    forward2: Real,
    discount: Real,
    variance1: Real,
    variance2: Real,
    rho: Real,
}

impl TwoAssets {
    /// A call on the lower of the two (C++ `euroTwoAssetMinBasketCall`).
    fn min_call(&self, strike: Real) -> Result<Real> {
        let Self {
            forward1,
            forward2,
            discount,
            variance1,
            variance2,
            rho,
        } = *self;
        let (std_dev1, std_dev2) = (variance1.sqrt(), variance2.sqrt());
        let std_dev = (variance1 + variance2 - 2.0 * rho * std_dev1 * std_dev2).sqrt();
        let mod_rho1 = (rho * std_dev2 - std_dev1) / std_dev;
        let mod_rho2 = (rho * std_dev1 - std_dev2) / std_dev;
        let d1 = ((forward1 / forward2).ln() + 0.5 * std_dev * std_dev) / std_dev;
        let (alpha, beta, gamma) = if strike == 0.0 {
            let n = CumulativeNormalDistribution::standard();
            (n.value(-d1), n.value(d1 - std_dev), 1.0)
        } else {
            let d1_1 = ((forward1 / strike).ln() + 0.5 * variance1) / std_dev1;
            let d1_2 = ((forward2 / strike).ln() + 0.5 * variance2) / std_dev2;
            (
                BivariateCumulativeNormalDistribution::new(mod_rho1)?.value(d1_1, -d1),
                BivariateCumulativeNormalDistribution::new(mod_rho2)?.value(d1_2, d1 - std_dev),
                BivariateCumulativeNormalDistribution::new(rho)?
                    .value(d1_1 - std_dev1, d1_2 - std_dev2),
            )
        };
        Ok(discount * (forward1 * alpha + forward2 * beta - strike * gamma))
    }

    /// A call on the higher of the two (C++ `euroTwoAssetMaxBasketCall`):
    /// the two calls less the call on the lower.
    fn max_call(&self, strike: Real) -> Result<Real> {
        let black = |forward: Real, variance: Real| {
            black_formula(OptionType::Call, strike, forward, variance.sqrt(), 1.0, 0.0)
        };
        Ok(black(self.forward1, self.variance1)? * self.discount
            + black(self.forward2, self.variance2)? * self.discount
            - self.min_call(strike)?)
    }
}

impl PricingEngine<BasketOption> for StulzEngine {
    type Results = OptionResults;

    fn calculate(&self, option: &BasketOption) -> Result<OptionResults> {
        let exercise = option.exercise();
        ql_require!(
            exercise.exercise_type() == ExerciseType::European,
            "not an European Option"
        );
        let maturity = exercise.last_date()?;
        let risk_free = self.process1.risk_free_rate();
        if maturity < risk_free.reference_date() {
            return Ok(expired_results());
        }
        let payoff = option.payoff();
        let is_max = match payoff.basket_type() {
            BasketType::Min => false,
            BasketType::Max => true,
            _ => return Err(QlError::InvalidArgument("unknown basket type".into())),
        };
        let StrikedPayoff::PlainVanilla(base) = payoff.base_payoff() else {
            return Err(QlError::InvalidArgument("non-plain payoff given".into()));
        };
        if maturity == risk_free.reference_date() {
            // Rust-only: C++ never reaches here on the expiry day (its
            // instrument counts as expired), and the bivariate normal of
            // zero variances is undefined; the value is the intrinsic one.
            let spots = [
                self.process1.state_variable().value()?,
                self.process2.state_variable().value()?,
            ];
            return Ok(OptionResults::from_value(payoff.value(&spots)?));
        }
        let strike = base.strike();
        let discount = risk_free.discount(maturity, false)?;
        let forward = |process: &GeneralizedBlackScholesProcess| -> Result<Real> {
            Ok(process.state_variable().value()?
                * process.dividend_yield().discount(maturity, false)?
                / discount)
        };
        let assets = TwoAssets {
            forward1: forward(&self.process1)?,
            forward2: forward(&self.process2)?,
            discount,
            variance1: self
                .process1
                .black_volatility()
                .black_variance(maturity, strike, false)?,
            variance2: self
                .process2
                .black_volatility()
                .black_variance(maturity, strike, false)?,
            rho: self.rho,
        };
        let call = |k: Real| -> Result<Real> {
            if is_max {
                assets.max_call(k)
            } else {
                assets.min_call(k)
            }
        };
        let value = match base.option_type() {
            OptionType::Call => call(strike)?,
            OptionType::Put => strike * discount - call(0.0)? + call(strike)?,
        };
        Ok(OptionResults::from_value(value))
    }
}
