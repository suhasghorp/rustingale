//! Value of a virtual power plant on known prices
//! (`ql/experimental/finitedifferences/dynprogvppintrinsicvalueengine.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_core::{Real, Result, Size, Time, ql_require};
use rustingale_instruments::{OptionResults, PricingEngine};
use rustingale_math::Array;
use rustingale_methods::finitedifferences::{
    FdmInnerValueCalculator, FdmLinearOpIterator, FdmMesherComposite, StepCondition,
    Uniform1dMesher,
};

use super::{FdmVppStepCondition, VanillaVppOption, VppPrices};

/// Values a power plant on given fuel and power prices by dynamic
/// programming (`QuantLib::DynProgVPPIntrinsicValueEngine`).
///
/// The plant starts in its most valuable state. As in C++ the cash flows are
/// not discounted; C++ takes a curve but does not use it.
#[derive(Debug, Clone)]
pub struct DynProgVppIntrinsicValueEngine {
    fuel_prices: Vec<Real>,
    power_prices: Vec<Real>,
    fuel_cost_addon: Real,
}

impl DynProgVppIntrinsicValueEngine {
    /// Engine on the prices of each period, `fuel_cost_addon` being added to
    /// the fuel's.
    ///
    /// # Errors
    /// Returns an error if there are not as many prices of fuel as of power.
    pub fn new(
        fuel_prices: Vec<Real>,
        power_prices: Vec<Real>,
        fuel_cost_addon: Real,
    ) -> Result<Self> {
        ql_require!(
            fuel_prices.len() == power_prices.len(),
            "number of fuel prices ({}) differs from number of power prices ({})",
            fuel_prices.len(),
            power_prices.len()
        );
        Ok(Self {
            fuel_prices,
            power_prices,
            fuel_cost_addon,
        })
    }
}

/// Values by period; the period is the truncated time.
struct PeriodValues(Vec<Real>);

impl FdmInnerValueCalculator for PeriodValues {
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "the times are the periods' indices"
    )]
    fn inner_value(&self, _iter: &FdmLinearOpIterator, t: Time) -> Result<Real> {
        let period = t as Size;
        ql_require!(period < self.0.len(), "invalid time");
        Ok(self.0[period])
    }
}

impl PricingEngine<VanillaVppOption> for DynProgVppIntrinsicValueEngine {
    type Results = OptionResults;

    /// # Errors
    /// Returns an error if the number of prices is not that of the exercise
    /// times; C++ ignores the latter.
    fn calculate(&self, option: &VanillaVppOption) -> Result<OptionResults> {
        let periods = self.power_prices.len();
        ql_require!(
            option.exercise().dates().len() == periods,
            "number of prices ({periods}) differs from number of exercise times ({})",
            option.exercise().dates().len()
        );
        let terms = *option.terms();
        let states = FdmVppStepCondition::number_of_states(&terms);
        let spark_spreads = self
            .power_prices
            .iter()
            .zip(&self.fuel_prices)
            .map(|(power, fuel)| power - terms.heat_rate * fuel)
            .collect();
        let condition = FdmVppStepCondition::new(
            terms,
            VppPrices {
                fuel: Arc::new(PeriodValues(self.fuel_prices.clone())),
                spark_spread: Arc::new(PeriodValues(spark_spreads)),
                fuel_cost_addon: self.fuel_cost_addon,
            },
            Arc::new(FdmMesherComposite::from_1d(Arc::new(
                Uniform1dMesher::new(0.0, 1.0, states)?,
            ))?),
            0,
        )?;
        let mut values = Array::new(states);
        for period in (0..periods).rev() {
            condition.apply_to(&mut values, period as Time)?;
        }
        Ok(OptionResults::from_value(largest(values.iter().copied())))
    }
}

/// The value in the best state.
pub(super) fn largest(values: impl Iterator<Item = Real>) -> Real {
    values.fold(Real::NEG_INFINITY, Real::max)
}
