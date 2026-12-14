//! The swap behind a swap-rate index (`QuantLib::SwapIndex::underlyingSwap`).

use std::sync::Arc;

use rustingale_core::{QlError, Result};
use rustingale_indexes::{Index, InterestRateIndex, SwapIndex};
use rustingale_instruments::VanillaSwap;
use rustingale_time::Date;

use super::{DiscountingSwapEngine, MakeVanillaSwap};

/// The swap, with a zero fixed rate, whose fair rate `index` fixes on
/// `fixing_date`.
///
/// # Errors
/// Returns an error if the swap cannot be built.
pub fn underlying_swap(
    index: &SwapIndex,
    fixing_date: Date,
    evaluation_date: Date,
) -> Result<VanillaSwap> {
    MakeVanillaSwap::new(
        index.tenor(),
        Arc::new(index.ibor_index().clone()),
        evaluation_date,
    )
    .with_fixed_rate(0.0)
    .with_effective_date(index.value_date(fixing_date)?)
    .with_fixed_leg_calendar(index.fixing_calendar())
    .with_fixed_leg_day_count(index.day_counter().clone())
    .with_fixed_leg_tenor(index.fixed_leg_tenor())
    .with_fixed_leg_convention(index.fixed_leg_convention())
    .with_fixed_leg_termination_date_convention(index.fixed_leg_convention())
    .build()
}

/// The engine `index` prices its underlying swap with: discounting on its
/// own discount curve if it has one, or on the forwarding curve.
///
/// # Errors
/// Returns an error if the index has neither curve.
pub fn underlying_swap_engine(
    index: &SwapIndex,
    evaluation_date: Date,
) -> Result<DiscountingSwapEngine> {
    let curve = index
        .discounting_term_structure()
        .or_else(|| index.forwarding_term_structure())
        .ok_or_else(|| {
            QlError::MissingData(format!(
                "null term structure set to this instance of {}",
                index.name()
            ))
        })?;
    Ok(DiscountingSwapEngine::new(
        Arc::clone(curve),
        evaluation_date,
    ))
}
