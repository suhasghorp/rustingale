//! Cash flows, coupons, legs, pricers, and cash-flow analytics for rustingale.
//!
//! Ported from QuantLib C++ `ql/cashflow.*` and `ql/cashflows/*`.
//!
//! # Examples
//!
//! ```
//! use rustingale_cashflows::{CashFlow, CashFlows, SimpleCashFlow};
//! use rustingale_core::Compounding;
//! use rustingale_time::{Date, DayCounter, Frequency, InterestRate, Month, daycounters::Actual365Fixed};
//! use std::sync::Arc;
//!
//! let eval_date = Date::new(15, Month::January, 2025)?;
//! let pay_date = Date::new(15, Month::January, 2026)?;
//! let leg: Vec<Arc<dyn CashFlow>> = vec![Arc::new(SimpleCashFlow::new(100.0, pay_date)?)];
//! let y = InterestRate::new(0.05, DayCounter::new(Actual365Fixed::new()), Compounding::Continuous, Frequency::NoFrequency)?;
//! let npv = CashFlows::npv_yield(&leg, &y, false, eval_date, eval_date, eval_date)?;
//! assert!((npv - 100.0 * (-0.05_f64).exp()).abs() < 1e-12);
//! # Ok::<(), rustingale_core::QlError>(())
//! ```

pub mod average_bma_coupon;
pub mod cap_floored_coupon;
pub mod cashflow;
pub mod cashflow_vectors;
pub mod cashflows;
pub mod cms_coupon;
pub mod cms_spread;
pub mod coupon;
pub mod cpi_coupon;
pub mod digital_coupon;
pub mod dividend;
pub mod duration;
pub mod equity_cashflow;
pub mod fixed_rate_coupon;
pub mod floating_rate_coupon;
pub mod ibor_coupon;
pub mod indexed_cashflow;
pub mod inflation_coupon;
pub mod multiple_resets_coupon;
pub mod overnight_indexed_coupon;
pub mod range_accrual;
pub mod replication;
pub mod simple_cashflow;
pub mod stub_ibor_coupon;
pub mod time_basket;
pub mod yoy_inflation_coupon;
pub mod zero_inflation_cashflow;

pub use average_bma_coupon::{
    AverageBMACoupon, AverageBMACouponPricer, AverageBMALeg, AverageBmaCoupon, AverageBmaLeg,
};
pub use cap_floored_coupon::{
    CappedFlooredCmsCoupon, CappedFlooredCoupon, CappedFlooredIborCoupon,
};
pub use cashflow::{CashFlow, Leg, downcast_cashflow};
pub use cashflows::{BorrowedZeroSpreadedTermStructure, CashFlows};
pub use cms_coupon::{
    AnalyticHaganPricer, CmsCoupon, CmsCouponPricer, CmsLeg, LinearTsrPricer, LinearTsrSettings,
    LinearTsrStrategy, MeanRevertingPricer, NumericHaganPricer, SwaptionVolatilityStructure,
    YieldCurveModel,
};
pub use cms_spread::{
    CmsSpreadCoupon, CmsSpreadCouponPricer, CmsSpreadLeg, DigitalCmsSpreadLeg,
    LognormalCmsSpreadPricer, SpreadVolatility,
};
pub use coupon::Coupon;
pub use cpi_coupon::{CPICashFlow, CPICoupon, CPICouponPricer, CPILeg};
pub use digital_coupon::{
    DigitalCmsCoupon, DigitalCmsLeg, DigitalCoupon, DigitalIborCoupon, DigitalIborLeg,
};
pub use dividend::{Dividend, FixedDividend, FractionalDividend, dividend_vector};
pub use duration::DurationType;
pub use equity_cashflow::{
    EquityCashFlow, EquityCashFlowPricer, EquityQuantoCashFlowPricer, QuantoTermStructure,
    set_equity_cashflow_pricer,
};
pub use fixed_rate_coupon::{FixedRateCoupon, FixedRateLeg};
pub use floating_rate_coupon::{
    FloatingCoupon, FloatingRateCoupon, FloatingRateCouponPricer, set_coupon_pricer,
    set_coupon_pricers, set_coupon_pricers_first_matching,
};
pub use ibor_coupon::{
    BlackIborCouponPricer, IborCoupon, IborCouponSettings, IborLeg, TimingAdjustment,
};
pub use indexed_cashflow::IndexedCashFlow;
pub use inflation_coupon::{
    InflationCoupon, InflationCouponHeader, InflationCouponPricer, set_inflation_coupon_pricer,
};
pub use multiple_resets_coupon::{
    AveragingMultipleResetsPricer, CompoundingMultipleResetsPricer, MultipleResetsCoupon,
    MultipleResetsLeg,
};
pub use overnight_indexed_coupon::{
    ArithmeticAveragedOvernightIndexedCouponPricer, BlackAveragingOvernightIndexedCouponPricer,
    BlackCompoundingOvernightIndexedCouponPricer, CappedFlooredOvernightIndexedCoupon,
    CompoundingOvernightIndexedCouponPricer, OvernightIndexedCoupon, OvernightIndexedCouponPricer,
    OvernightLeg,
};
pub use range_accrual::{RangeAccrualFloatersCoupon, RangeAccrualLeg, RangeAccrualPricerByBgm};
pub use replication::{DigitalReplication, ReplicationType};
pub use simple_cashflow::{AmortizingPayment, Redemption, SimpleCashFlow};
pub use stub_ibor_coupon::{
    StubIborCoupon, StubIndexConvention, StubIndexSelection, WeightedIborIndex,
    WeightedIndexComponent,
};
pub use time_basket::TimeBasket;
pub use yoy_inflation_coupon::{
    BachelierYoYInflationCouponPricer, BlackYoYInflationCouponPricer,
    CappedFlooredYoYInflationCoupon, UnitDisplacedBlackYoYInflationCouponPricer,
    YoYInflationCoupon, YoYInflationCouponPricer, YoYInflationLeg, YoYInflationOptionModel,
};
pub use zero_inflation_cashflow::ZeroInflationCashFlow;
