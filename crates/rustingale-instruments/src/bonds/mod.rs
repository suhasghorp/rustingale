//! Bonds (`ql/instruments/bond.hpp`, `ql/instruments/bonds/` and
//! `ql/pricingengines/bond/bondfunctions.hpp`).

mod amortizing_cms_rate_bond;
mod amortizing_fixed_rate_bond;
mod amortizing_floating_rate_bond;
mod bond;
mod bond_functions;
mod btp;
mod cms_rate_bond;
mod convertible_bond;
mod cpi_bond;
mod ex_coupon;
mod fixed_rate_bond;
mod floating_rate_bond;
mod zero_coupon_bond;

pub use amortizing_cms_rate_bond::{AmortizingCmsRateBond, AmortizingCmsRateBondTerms};
pub use amortizing_fixed_rate_bond::{
    AmortizingFixedRateBond, AmortizingFixedRateBondTerms, sinking_notionals, sinking_schedule,
};
pub use amortizing_floating_rate_bond::{
    AmortizingFloatingRateBond, AmortizingFloatingRateBondTerms,
};
pub use bond::{Bond, BondPrice, BondResults};
pub use bond_functions::{BondFunctions, YieldSolverOptions};
pub use btp::{Btp, Ccteu, RendistatoBasket, RendistatoBond, placeholder_start_date};
pub use cms_rate_bond::{CmsRateBond, CmsRateBondTerms};
pub use convertible_bond::{
    Callability, CallabilityType, ConvertibleBond, ConvertibleBondArguments, ConvertibleBondTerms,
};
pub use cpi_bond::{CPIBond, CPIBondTerms};
pub use ex_coupon::ExCoupon;
pub use fixed_rate_bond::{FixedRateBond, FixedRateBondTerms};
pub use floating_rate_bond::{FloatingRateBond, FloatingRateBondTerms};
pub use rustingale_termstructures::yields::BondPriceType;
pub use zero_coupon_bond::ZeroCouponBond;
