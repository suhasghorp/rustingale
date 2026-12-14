//! CMS-spread coupons (`ql/experimental/coupons`), here rather than in the
//! experimental crate because swaps take them.

mod cms_spread_coupon;
mod digital_cms_spread_leg;
mod lognormal_cms_spread_pricer;

pub use cms_spread_coupon::{CmsSpreadCoupon, CmsSpreadCouponPricer, CmsSpreadLeg};
pub use digital_cms_spread_leg::DigitalCmsSpreadLeg;
pub use lognormal_cms_spread_pricer::{LognormalCmsSpreadPricer, SpreadVolatility};
