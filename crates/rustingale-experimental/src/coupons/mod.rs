//! CMS-spread and stripped coupons (`ql/experimental/coupons`).
//!
//! The CMS-spread coupons are in the cash-flow crate, for swaps to use them.
//! Quanto coupons are priced by
//! [`BlackIborCouponPricer::with_quanto_adjustment`](rustingale_cashflows::BlackIborCouponPricer::with_quanto_adjustment),
//! and indexes that follow another one are made by
//! [`IborIndex::with_proxy`](rustingale_indexes::IborIndex::with_proxy).

mod stripped_capped_floored_coupon;

pub use stripped_capped_floored_coupon::{StrippedCappedFlooredCoupon, strip_capped_floored_leg};

pub use rustingale_cashflows::{
    CmsSpreadCoupon, CmsSpreadCouponPricer, CmsSpreadLeg, DigitalCmsSpreadLeg,
    LognormalCmsSpreadPricer, SpreadVolatility,
};
pub use rustingale_indexes::SwapSpreadIndex;
