//! Asian option engines (`ql/pricingengines/asian/`).

mod analytic_continuous_geometric_average_price;
mod analytic_discrete_geometric_average_price;
mod analytic_discrete_geometric_average_price_heston;
mod analytic_discrete_geometric_average_strike;
mod choi;
mod continuous_arithmetic_levy;
mod fd_black_scholes;
mod mc_discrete;
mod mc_discrete_heston;
mod turnbull_wakeman;

pub use analytic_continuous_geometric_average_price::AnalyticContinuousGeometricAveragePriceAsianEngine;
pub use analytic_discrete_geometric_average_price::AnalyticDiscreteGeometricAveragePriceAsianEngine;
pub use analytic_discrete_geometric_average_price_heston::{
    AnalyticDiscreteGeometricAveragePriceAsianHestonEngine, fourier_terms,
};
pub use analytic_discrete_geometric_average_strike::AnalyticDiscreteGeometricAverageStrikeAsianEngine;
pub use choi::ChoiAsianEngine;
pub use continuous_arithmetic_levy::ContinuousArithmeticAsianLevyEngine;
pub use fd_black_scholes::FdBlackScholesAsianEngine;
pub use mc_discrete::{
    McDiscreteArithmeticAPEngine, McDiscreteArithmeticASEngine, McDiscreteGeometricAPEngine,
};
pub use mc_discrete_heston::{
    McDiscreteArithmeticAPHestonEngine, McDiscreteGeometricAPHestonEngine,
};
pub use turnbull_wakeman::TurnbullWakemanAsianEngine;

use rustingale_core::{Compounding, Real, Result};
use rustingale_termstructures::yields::YieldTermStructure;
use rustingale_time::{Date, Frequency};

/// The continuous zero rate of `curve` to `date`, on the curve's own day
/// counter (C++ `zeroRate(date, curve->dayCounter(), Continuous,
/// NoFrequency)`).
fn zero_rate(curve: &dyn YieldTermStructure, date: Date) -> Result<Real> {
    Ok(curve
        .zero_rate(
            date,
            curve.day_counter(),
            Compounding::Continuous,
            Frequency::NoFrequency,
            false,
        )?
        .rate())
}

/// The year fraction from `curve`'s reference date to `date` on its day
/// counter.
fn year_fraction(
    curve: &(impl rustingale_termstructures::TermStructure + ?Sized),
    date: Date,
) -> Real {
    curve
        .day_counter()
        .year_fraction(curve.reference_date(), date)
}
