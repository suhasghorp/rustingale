//! Quanto adjustment for finite-difference operators
//! (`ql/methods/finitedifferences/utilities/fdmquantohelper.{hpp,cpp}`).

use std::fmt;
use std::sync::Arc;

use rustingale_core::{Real, Result, Time};
use rustingale_math::Array;
use rustingale_termstructures::volatility::BlackVolTermStructure;
use rustingale_termstructures::yields::YieldTermStructure;

use super::forward_rate;

/// Market data of the quanto drift adjustment (`QuantLib::FdmQuantoHelper`).
///
/// An asset quoted in a foreign currency and paid in the domestic one drifts
/// by `r_d - r_f + σ σ_fx ρ` less than in its own currency; the operators
/// subtract [`quanto_adjustment`](Self::quanto_adjustment) from their drift.
#[derive(Clone)]
pub struct FdmQuantoHelper {
    r_ts: Arc<dyn YieldTermStructure>,
    f_ts: Arc<dyn YieldTermStructure>,
    fx_vol_ts: Arc<dyn BlackVolTermStructure>,
    equity_fx_correlation: Real,
    exch_rate_atm_level: Real,
}

impl fmt::Debug for FdmQuantoHelper {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FdmQuantoHelper")
            .field("equity_fx_correlation", &self.equity_fx_correlation)
            .field("exch_rate_atm_level", &self.exch_rate_atm_level)
            .finish_non_exhaustive()
    }
}

impl FdmQuantoHelper {
    /// Helper for the domestic curve `r_ts`, the foreign curve `f_ts`, the
    /// exchange-rate volatility (read at `exch_rate_atm_level`) and the
    /// equity/exchange-rate correlation.
    pub fn new(
        r_ts: Arc<dyn YieldTermStructure>,
        f_ts: Arc<dyn YieldTermStructure>,
        fx_vol_ts: Arc<dyn BlackVolTermStructure>,
        equity_fx_correlation: Real,
        exch_rate_atm_level: Real,
    ) -> Self {
        Self {
            r_ts,
            f_ts,
            fx_vol_ts,
            equity_fx_correlation,
            exch_rate_atm_level,
        }
    }

    /// The domestic risk-free curve.
    pub const fn risk_free_rate(&self) -> &Arc<dyn YieldTermStructure> {
        &self.r_ts
    }

    /// The foreign risk-free curve.
    pub const fn foreign_risk_free_rate(&self) -> &Arc<dyn YieldTermStructure> {
        &self.f_ts
    }

    /// The exchange-rate volatility.
    pub const fn exchange_rate_volatility(&self) -> &Arc<dyn BlackVolTermStructure> {
        &self.fx_vol_ts
    }

    /// Correlation between the equity and the exchange rate.
    pub const fn equity_fx_correlation(&self) -> Real {
        self.equity_fx_correlation
    }

    /// Exchange-rate level of the volatility lookup.
    pub const fn exch_rate_atm_level(&self) -> Real {
        self.exch_rate_atm_level
    }

    /// `(r_d - r_f, σ_fx ρ)` forward over `[t1, t2]`.
    fn terms(&self, t1: Time, t2: Time) -> Result<(Real, Real)> {
        let r_domestic = forward_rate(self.r_ts.as_ref(), t1, t2)?;
        let r_foreign = forward_rate(self.f_ts.as_ref(), t1, t2)?;
        let fx_vol =
            self.fx_vol_ts
                .black_forward_vol_time(t1, t2, self.exch_rate_atm_level, false)?;
        Ok((r_domestic - r_foreign, fx_vol * self.equity_fx_correlation))
    }

    /// Drift adjustment `r_d - r_f + σ σ_fx ρ` over `[t1, t2]` for equity
    /// volatility `equity_vol`.
    ///
    /// # Errors
    /// Returns an error if a curve or the volatility cannot be evaluated.
    pub fn quanto_adjustment(&self, equity_vol: Real, t1: Time, t2: Time) -> Result<Real> {
        let (rate_spread, fx_term) = self.terms(t1, t2)?;
        Ok(rate_spread + equity_vol * fx_term)
    }

    /// [`quanto_adjustment`](Self::quanto_adjustment) for each volatility.
    ///
    /// # Errors
    /// Returns an error if a curve or the volatility cannot be evaluated.
    pub fn quanto_adjustments(&self, equity_vol: &Array, t1: Time, t2: Time) -> Result<Array> {
        let (rate_spread, fx_term) = self.terms(t1, t2)?;
        Ok(rate_spread + &(fx_term * equity_vol))
    }
}
