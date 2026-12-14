//! Escrowed cash-dividend model
//! (`ql/methods/finitedifferences/utilities/escroweddividendadjustment.{hpp,cpp}` and
//! `fdmescrowedloginnervaluecalculator.{hpp,cpp}`, `fdmshoutloginnervaluecalculator.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_cashflows::Dividend;
use rustingale_core::{
    OptionType, PlainVanillaPayoff, Real, Result, Size, StrikedTypePayoff, Time,
};
use rustingale_methods::finitedifferences::{
    FdmInnerValueCalculator, FdmLinearOpIterator, FdmMesher,
};
use rustingale_termstructures::black_formula::black_formula;
use rustingale_termstructures::volatility::BlackVolTermStructure;
use rustingale_termstructures::yields::YieldTermStructure;

/// Present value at time `t` of the cash dividends paid between `t` and maturity,
/// carried at the risk-free rate net of the dividend yield
/// (`QuantLib::EscrowedDividendAdjustment`).
///
/// In the escrowed model the process diffuses the spot net of this value; the
/// real spot at `t` is the diffusing one minus [`Self::dividend_adjustment`].
#[derive(Clone)]
pub struct EscrowedDividendAdjustment {
    /// `(payment time, amount)` of each dividend.
    dividends: Vec<(Time, Real)>,
    r_ts: Arc<dyn YieldTermStructure>,
    q_ts: Arc<dyn YieldTermStructure>,
    maturity: Time,
}

impl std::fmt::Debug for EscrowedDividendAdjustment {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EscrowedDividendAdjustment")
            .field("dividends", &self.dividends)
            .field("maturity", &self.maturity)
            .finish_non_exhaustive()
    }
}

impl EscrowedDividendAdjustment {
    /// Adjustment for `dividends` up to `maturity`, with dates turned into times by
    /// `to_time` (C++ takes the same function).
    ///
    /// # Errors
    /// Returns an error if a dividend amount or time cannot be computed.
    pub fn new(
        dividends: &[Arc<dyn Dividend>],
        r_ts: Arc<dyn YieldTermStructure>,
        q_ts: Arc<dyn YieldTermStructure>,
        to_time: impl Fn(rustingale_time::Date) -> Result<Time>,
        maturity: Time,
    ) -> Result<Self> {
        let dividends = dividends
            .iter()
            .map(|d| Ok((to_time(d.date())?, d.amount(d.date())?)))
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            dividends,
            r_ts,
            q_ts,
            maturity,
        })
    }

    /// Minus the value at `t` of the dividends paid in `[t, maturity]`
    /// (non-positive).
    ///
    /// # Errors
    /// Returns an error if a curve cannot be evaluated.
    pub fn dividend_adjustment(&self, t: Time) -> Result<Real> {
        let mut adjustment = 0.0;
        for &(div_time, amount) in &self.dividends {
            if div_time >= t && div_time <= self.maturity {
                adjustment -= amount * self.r_ts.discount_time(div_time, true)?
                    / self.r_ts.discount_time(t, true)?
                    * self.q_ts.discount_time(t, true)?
                    / self.q_ts.discount_time(div_time, true)?;
            }
        }
        Ok(adjustment)
    }

    /// The risk-free curve.
    pub const fn risk_free_rate(&self) -> &Arc<dyn YieldTermStructure> {
        &self.r_ts
    }

    /// The dividend-yield curve.
    pub const fn dividend_yield(&self) -> &Arc<dyn YieldTermStructure> {
        &self.q_ts
    }
}

/// Inner value in the escrowed model: the payoff of the real spot, i.e. the
/// diffusing spot `exp(x)` plus the dividends still to be paid
/// (`QuantLib::FdmEscrowedLogInnerValueCalculator`). No cell averaging.
pub struct FdmEscrowedLogInnerValue {
    adjustment: Arc<EscrowedDividendAdjustment>,
    payoff: Arc<dyn Fn(Real) -> Real + Send + Sync>,
    mesher: Arc<dyn FdmMesher>,
    direction: Size,
}

impl std::fmt::Debug for FdmEscrowedLogInnerValue {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FdmEscrowedLogInnerValue")
            .field("adjustment", &self.adjustment)
            .field("direction", &self.direction)
            .finish_non_exhaustive()
    }
}

impl FdmEscrowedLogInnerValue {
    /// Calculator for `payoff` on the `ln S` coordinate `direction` of `mesher`.
    pub fn new(
        adjustment: Arc<EscrowedDividendAdjustment>,
        payoff: Arc<dyn Fn(Real) -> Real + Send + Sync>,
        mesher: Arc<dyn FdmMesher>,
        direction: Size,
    ) -> Self {
        Self {
            adjustment,
            payoff,
            mesher,
            direction,
        }
    }
}

impl FdmInnerValueCalculator for FdmEscrowedLogInnerValue {
    fn inner_value(&self, iter: &FdmLinearOpIterator, t: Time) -> Result<Real> {
        let s_t = self.mesher.location(iter, self.direction).exp();
        Ok((self.payoff)(s_t - self.adjustment.dividend_adjustment(t)?))
    }
}

/// Inner value of a shout option: the value of shouting now, i.e. the
/// discounted intrinsic value locked in plus an at-the-money European option on
/// the rest of the life (`QuantLib::FdmShoutLogInnerValueCalculator`). The
/// spot is the escrowed one; no cell averaging.
pub struct FdmShoutLogInnerValue {
    black_volatility: Arc<dyn BlackVolTermStructure>,
    adjustment: Arc<EscrowedDividendAdjustment>,
    maturity: Time,
    option_type: OptionType,
    strike: Real,
    mesher: Arc<dyn FdmMesher>,
    direction: Size,
}

impl std::fmt::Debug for FdmShoutLogInnerValue {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FdmShoutLogInnerValue")
            .field("adjustment", &self.adjustment)
            .field("maturity", &self.maturity)
            .field("option_type", &self.option_type)
            .field("strike", &self.strike)
            .field("direction", &self.direction)
            .finish_non_exhaustive()
    }
}

impl FdmShoutLogInnerValue {
    /// Calculator for a shout option of `option_type` struck at `strike`, maturing
    /// at `maturity`, on the `ln S` coordinate `direction` of `mesher`.
    pub fn new(
        black_volatility: Arc<dyn BlackVolTermStructure>,
        adjustment: Arc<EscrowedDividendAdjustment>,
        maturity: Time,
        payoff: PlainVanillaPayoff,
        mesher: Arc<dyn FdmMesher>,
        direction: Size,
    ) -> Self {
        Self {
            black_volatility,
            adjustment,
            maturity,
            option_type: payoff.option_type(),
            strike: payoff.strike(),
            mesher,
            direction,
        }
    }
}

impl FdmInnerValueCalculator for FdmShoutLogInnerValue {
    fn inner_value(&self, iter: &FdmLinearOpIterator, t: Time) -> Result<Real> {
        let s_t = self.mesher.location(iter, self.direction).exp();
        let q_ts = self.adjustment.dividend_yield();
        let r_ts = self.adjustment.risk_free_rate();
        let qf = q_ts.discount_time(self.maturity, false)? / q_ts.discount_time(t, false)?;
        let df = r_ts.discount_time(self.maturity, false)? / r_ts.discount_time(t, false)?;
        let forward = s_t * qf / df;
        let std_dev = self
            .black_volatility
            .black_forward_vol_time(t, self.maturity, s_t, false)?
            * (self.maturity - t).sqrt();
        // the option left after shouting is struck at the current spot
        let npv = black_formula(self.option_type, s_t, forward, std_dev, df, 0.0)?;
        let spot = s_t - self.adjustment.dividend_adjustment(t)?;
        let intrinsic = match self.option_type {
            OptionType::Call => spot - self.strike,
            OptionType::Put => self.strike - spot,
        };
        Ok((npv + intrinsic * df).max(0.0))
    }
}
