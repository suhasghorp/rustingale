//! `price_bond` tool adapter for Fixed, Floating, and Zero-Coupon bonds.

use std::sync::Arc;

use chrono::NaiveDate;
use rustingale::engines::DiscountingBondEngine;
use rustingale::instruments::{
    Bond, BondFunctions, BondPriceType, FixedRateBond, FixedRateBondTerms, FloatingRateBond,
    FloatingRateBondTerms, PricingEngine, ZeroCouponBond,
};
use rustingale::{
    BlackIborCouponPricer, BusinessDayConvention, Compounding, ConstantOptionletVolatility,
    DateGenerationRule, DurationType, Frequency, InterestRate, Period, Schedule, TimeUnit,
    VolatilityType, set_coupon_pricer,
};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::cache::CurveCache;
use crate::tools::common::{
    BusinessDayConventionKind, CalendarKind, CurrencyKind, CurveInput, DayCountKind, FrequencyKind,
};
use crate::validation::{ensure_finite, to_ql_date};

/// Bond instrument style.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum BondTypeKind {
    /// Fixed-rate coupon bond
    Fixed,
    /// Floating-rate IBOR bond
    Floating,
    /// Zero-coupon discount bond
    ZeroCoupon,
}

/// Input parameters for `price_bond`.
#[derive(Debug, Clone, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PriceBondParams {
    /// Bond issue date (YYYY-MM-DD). Defaults to `settlement_date` if omitted.
    #[serde(default)]
    pub issue_date: Option<NaiveDate>,
    /// Settlement / valuation date (YYYY-MM-DD).
    pub settlement_date: NaiveDate,
    /// Bond maturity date (YYYY-MM-DD).
    pub maturity_date: NaiveDate,
    /// Bond type (`fixed`, `floating`, or `zero_coupon`).
    #[serde(default = "default_bond_type")]
    pub bond_type: BondTypeKind,
    /// Fixed coupon rate (for `fixed`) or spread (for `floating`) as decimal (e.g., 0.045 for 4.5%).
    #[serde(default)]
    #[schemars(extend("minimum" = -0.10, "maximum" = 1.0))]
    pub coupon_rate_decimal: f64,
    /// Face / notional amount (default 100.0).
    #[serde(default = "default_face_amount")]
    #[schemars(extend("minimum" = 1e-6, "maximum" = 1_000_000_000.0))]
    pub face_amount: f64,
    /// Redemption price per 100 face (default 100.0).
    #[serde(default = "default_redemption")]
    #[schemars(extend("minimum" = 1e-6, "maximum" = 10_000.0))]
    pub redemption: f64,
    /// Coupon payment frequency (ignored for `zero_coupon`).
    #[serde(default = "default_frequency")]
    pub frequency: FrequencyKind,
    /// Holiday calendar for schedule generation.
    #[serde(default = "default_calendar")]
    pub calendar: CalendarKind,
    /// Accrual day-count convention.
    #[serde(default = "default_day_count")]
    pub day_count: DayCountKind,
    /// Business-day payment convention.
    #[serde(default = "default_convention")]
    pub payment_convention: BusinessDayConventionKind,
    /// Settlement days (default 2).
    #[serde(default = "default_settlement_days")]
    #[schemars(extend("minimum" = 0, "maximum" = 30))]
    pub settlement_days: u32,
    /// Currency used for floating-rate bond IBOR index (defaults to USD).
    #[serde(default = "default_currency")]
    pub currency: CurrencyKind,
    /// Discount yield curve (`cached`, `flat`, or `bootstrapped`).
    pub discount_curve: CurveInput,
    /// Optional projection curve for `floating` bonds (defaults to `discount_curve`).
    #[serde(default)]
    pub projection_curve: Option<CurveInput>,
}

const fn default_bond_type() -> BondTypeKind {
    BondTypeKind::Fixed
}

const fn default_face_amount() -> f64 {
    100.0
}

const fn default_redemption() -> f64 {
    100.0
}

const fn default_frequency() -> FrequencyKind {
    FrequencyKind::Semiannual
}

const fn default_calendar() -> CalendarKind {
    CalendarKind::TARGET
}

const fn default_day_count() -> DayCountKind {
    DayCountKind::ActualActualISDA
}

const fn default_convention() -> BusinessDayConventionKind {
    BusinessDayConventionKind::ModifiedFollowing
}

const fn default_settlement_days() -> u32 {
    2
}

const fn default_currency() -> CurrencyKind {
    CurrencyKind::USD
}

impl PriceBondParams {
    /// Validates bond dates, coupon/notional bounds, and curve inputs.
    pub fn validate(&self) -> Result<(), String> {
        if self.maturity_date <= self.settlement_date {
            return Err("maturity_date must be strictly after settlement_date.".into());
        }
        if let Some(issue) = self.issue_date
            && issue > self.settlement_date
        {
            return Err("issue_date cannot be after settlement_date.".into());
        }
        if !self.coupon_rate_decimal.is_finite() || !(-0.10..=1.0).contains(&self.coupon_rate_decimal)
        {
            return Err("coupon_rate_decimal must be finite and in [-0.10, 1.0].".into());
        }
        if !self.face_amount.is_finite() || !(1e-6..=1_000_000_000.0).contains(&self.face_amount) {
            return Err("face_amount must be finite and in [1e-6, 1e9].".into());
        }
        if !self.redemption.is_finite() || !(1e-6..=10_000.0).contains(&self.redemption) {
            return Err("redemption must be finite and in [1e-6, 10_000].".into());
        }
        if self.settlement_days > 30 {
            return Err("settlement_days must be <= 30.".into());
        }
        self.discount_curve.validate()?;
        if let Some(proj) = &self.projection_curve {
            proj.validate()?;
        }
        Ok(())
    }
}

/// Output payload for `price_bond`.
#[derive(Debug, Clone, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PriceBondOutput {
    /// Net present value on curve reference date.
    pub npv: f64,
    /// Clean price per 100 face value.
    pub clean_price: f64,
    /// Dirty price per 100 face value.
    pub dirty_price: f64,
    /// Accrued interest per 100 face value.
    pub accrued_amount: f64,
    /// Yield to maturity as decimal (compounded at bond frequency).
    pub ytm_decimal: f64,
    /// Modified duration in years.
    pub modified_duration: f64,
    /// Bond convexity.
    pub convexity: f64,
    /// Dollar value of 1 basis point (DV01 / basis-point value).
    pub dv01: f64,
}

/// Values a Fixed, Floating, or Zero-Coupon bond on the resolved discount curve.
pub fn run(params: &PriceBondParams, cache: &CurveCache) -> Result<PriceBondOutput, String> {
    params.validate()?;

    let (discount_curve, curve_ref_date) = params.discount_curve.resolve(cache)?;
    let settlement_ql = to_ql_date(params.settlement_date)?;
    let issue_ql = to_ql_date(params.issue_date.unwrap_or(params.settlement_date))?;
    let maturity_ql = to_ql_date(params.maturity_date)?;
    let cal = params.calendar.into_calendar();
    let dc = params.day_count.into_day_counter();
    let conv = params.payment_convention.into_ql();

    if settlement_ql < curve_ref_date {
        return Err(format!(
            "settlement_date ({}) cannot precede discount curve reference date.",
            params.settlement_date
        ));
    }

    let freq = params.frequency.into_ql();
    let tenor = Period::from_frequency(freq).map_err(|e| e.to_string())?;
    let schedule = Schedule::new(
        issue_ql,
        maturity_ql,
        tenor,
        cal.clone(),
        BusinessDayConvention::Unadjusted,
        BusinessDayConvention::Unadjusted,
        DateGenerationRule::Backward,
        false,
        None,
        None,
    )
    .map_err(|e| format!("Failed to build bond schedule: {e}"))?;

    // Keep concrete wrapper alive where needed and work through &Bond.
    let fixed_bond;
    let floating_bond;
    let zero_bond;
    let bond_ref: &Bond = match params.bond_type {
        BondTypeKind::Fixed => {
            let terms = FixedRateBondTerms {
                payment_convention: conv,
                redemption: params.redemption,
                issue_date: Some(issue_ql),
                ..FixedRateBondTerms::new(
                    params.settlement_days,
                    params.face_amount,
                    schedule,
                    vec![params.coupon_rate_decimal],
                    dc.clone(),
                )
            };
            fixed_bond =
                FixedRateBond::new(terms).map_err(|e| format!("Invalid FixedRateBond: {e}"))?;
            fixed_bond.bond()
        }
        BondTypeKind::Floating => {
            let (proj_curve, _) = match &params.projection_curve {
                Some(p) => p.resolve(cache)?,
                None => (Arc::clone(&discount_curve), curve_ref_date),
            };
            let ibor = params
                .currency
                .default_ibor_index(tenor, Some(proj_curve))?;
            let terms = FloatingRateBondTerms {
                payment_convention: conv,
                fixing_days: Some(params.settlement_days),
                spreads: vec![params.coupon_rate_decimal],
                redemption: params.redemption,
                issue_date: Some(issue_ql),
                ..FloatingRateBondTerms::new(
                    params.settlement_days,
                    params.face_amount,
                    schedule,
                    Arc::new(ibor),
                    dc.clone(),
                )
            };
            floating_bond = FloatingRateBond::new(terms)
                .map_err(|e| format!("Invalid FloatingRateBond: {e}"))?;
            let vol = ConstantOptionletVolatility::from_settlement_days(
                curve_ref_date,
                params.settlement_days,
                cal,
                conv,
                0.0,
                dc.clone(),
                VolatilityType::ShiftedLognormal,
                0.0,
            )
            .map_err(|e| format!("Optionlet volatility setup failed: {e}"))?;
            let pricer = BlackIborCouponPricer::new(Some(Arc::new(vol))).into_arc();
            set_coupon_pricer(floating_bond.bond().cashflows(), pricer)
                .map_err(|e| format!("Failed to attach coupon pricer: {e}"))?;
            floating_bond.bond()
        }
        BondTypeKind::ZeroCoupon => {
            zero_bond = ZeroCouponBond::new(
                params.settlement_days,
                cal,
                params.face_amount,
                maturity_ql,
                conv,
                params.redemption,
                Some(issue_ql),
            )
            .map_err(|e| format!("Invalid ZeroCouponBond: {e}"))?;
            zero_bond.bond()
        }
    };

    let engine = DiscountingBondEngine::new(discount_curve, curve_ref_date);
    let results = engine
        .calculate(bond_ref)
        .map_err(|e| format!("Bond pricing failed: {e}"))?;

    let clean_price = bond_ref
        .clean_price(&results, curve_ref_date)
        .map_err(|e| format!("Clean price failed: {e}"))?;
    let dirty_price = bond_ref
        .dirty_price(&results, curve_ref_date)
        .map_err(|e| format!("Dirty price failed: {e}"))?;
    let accrued_amount = bond_ref
        .accrued_amount(Some(settlement_ql), curve_ref_date)
        .map_err(|e| format!("Accrued amount failed: {e}"))?;

    let ytm_freq = match params.bond_type {
        BondTypeKind::ZeroCoupon => Frequency::Annual,
        _ => freq,
    };
    let ytm = bond_ref
        .yield_rate(
            &results,
            &dc,
            Compounding::Compounded,
            ytm_freq,
            BondPriceType::Clean,
            curve_ref_date,
        )
        .map_err(|e| format!("YTM solver failed: {e}"))?;

    let yield_rate = InterestRate::new(ytm, dc, Compounding::Compounded, ytm_freq)
        .map_err(|e| format!("InterestRate creation failed: {e}"))?;
    let modified_duration = BondFunctions::duration(
        bond_ref,
        &yield_rate,
        DurationType::Modified,
        Some(settlement_ql),
        curve_ref_date,
    )
    .map_err(|e| format!("Duration calculation failed: {e}"))?;
    let convexity =
        BondFunctions::convexity(bond_ref, &yield_rate, Some(settlement_ql), curve_ref_date)
            .map_err(|e| format!("Convexity calculation failed: {e}"))?;
    let dv01 = BondFunctions::basis_point_value(
        bond_ref,
        &yield_rate,
        Some(settlement_ql),
        curve_ref_date,
    )
    .map_err(|e| format!("DV01 calculation failed: {e}"))?;

    // Keep unused TimeUnit import silent if not referenced directly
    let _ = TimeUnit::Days;

    ensure_finite(&[
        ("npv", results.value),
        ("clean_price", clean_price),
        ("dirty_price", dirty_price),
        ("accrued_amount", accrued_amount),
        ("ytm_decimal", ytm),
        ("modified_duration", modified_duration),
        ("convexity", convexity),
        ("dv01", dv01),
    ])?;

    Ok(PriceBondOutput {
        npv: results.value,
        clean_price,
        dirty_price,
        accrued_amount,
        ytm_decimal: ytm,
        modified_duration,
        convexity,
        dv01,
    })
}
