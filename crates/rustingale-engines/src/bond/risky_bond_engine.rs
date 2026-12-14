//! Risky bond engine (`ql/pricingengines/bond/riskybondengine.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_cashflows::CashFlows;
use rustingale_core::{QlError, Real, Result};
use rustingale_instruments::{Bond, BondResults, Instrument, PricingEngine};
use rustingale_termstructures::credit::DefaultProbabilityTermStructure;
use rustingale_termstructures::yields::YieldTermStructure;
use rustingale_time::Date;

/// Prices a bond by weighting each cash flow by its survival probability
/// and adding the recovery on each coupon's notional if default happens
/// within its period, assumed halfway through it
/// (`QuantLib::RiskyBondEngine`).
#[derive(Clone)]
pub struct RiskyBondEngine {
    default_curve: Arc<dyn DefaultProbabilityTermStructure>,
    recovery_rate: Real,
    yield_curve: Arc<dyn YieldTermStructure>,
    evaluation_date: Date,
}

impl std::fmt::Debug for RiskyBondEngine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RiskyBondEngine")
            .field("recovery_rate", &self.recovery_rate)
            .field("evaluation_date", &self.evaluation_date)
            .finish_non_exhaustive()
    }
}

impl RiskyBondEngine {
    /// Engine on the default and risk-free curves, settling from
    /// `evaluation_date`.
    pub fn new(
        default_curve: Arc<dyn DefaultProbabilityTermStructure>,
        recovery_rate: Real,
        yield_curve: Arc<dyn YieldTermStructure>,
        evaluation_date: Date,
    ) -> Self {
        Self {
            default_curve,
            recovery_rate,
            yield_curve,
            evaluation_date,
        }
    }

    /// The default-probability curve.
    pub const fn default_curve(&self) -> &Arc<dyn DefaultProbabilityTermStructure> {
        &self.default_curve
    }

    /// The recovery rate.
    pub const fn recovery_rate(&self) -> Real {
        self.recovery_rate
    }

    /// The risk-free curve.
    pub const fn yield_curve(&self) -> &Arc<dyn YieldTermStructure> {
        &self.yield_curve
    }
}

impl<I> PricingEngine<I> for RiskyBondEngine
where
    I: AsRef<Bond> + Instrument,
{
    type Results = BondResults;

    fn calculate(&self, instrument: &I) -> Result<BondResults> {
        let bond = instrument.as_ref();
        let yields = &*self.yield_curve;
        let default = &*self.default_curve;
        let npv_date = yields.reference_date();
        if instrument.is_expired(self.evaluation_date)? {
            return Ok(BondResults {
                value: 0.0,
                settlement_value: 0.0,
                valuation_date: npv_date,
            });
        }
        let settlement_date = bond.settlement_date(self.evaluation_date)?;
        let start_date = CashFlows::start_date(bond.cashflows())
            .ok_or_else(|| QlError::InvalidArgument("no cash flow provided".into()))?;
        let mut d1 = npv_date.max(start_date);
        let mut npv = 0.0;
        let mut settlement_value = 0.0;
        for cf in bond.cashflows() {
            let d2 = cf.date();
            if d2 > npv_date {
                let weighted_amount =
                    cf.amount(self.evaluation_date)? * default.survival_probability(d2, false)?;
                let pv = weighted_amount * yields.discount(d2, false)?;
                npv += pv;
                if d2 > settlement_date {
                    settlement_value += pv;
                }
                if let Some(coupon) = cf.as_coupon() {
                    let default_date = d1 + (d2 - d1) / 2;
                    let weighted_recovery = coupon.nominal()
                        * self.recovery_rate
                        * (default.survival_probability(d1, false)?
                            - default.survival_probability(d2, false)?);
                    let recovery = weighted_recovery * yields.discount(default_date, false)?;
                    npv += recovery;
                    if d2 > settlement_date {
                        settlement_value += recovery;
                    }
                    d1 = d2;
                }
            }
        }
        Ok(BondResults {
            value: npv,
            settlement_value: settlement_value / yields.discount(settlement_date, false)?,
            valuation_date: npv_date,
        })
    }
}
