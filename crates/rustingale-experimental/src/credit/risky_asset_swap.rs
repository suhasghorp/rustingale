//! Asset swap on a defaultable bond
//! (`ql/experimental/credit/riskyassetswap.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_core::{Integer, Natural, QlError, Quote, Rate, Real, Result, ql_require};
use rustingale_instruments::{Instrument, InstrumentResults, PricingEngine};
use rustingale_termstructures::bootstrap::BootstrapHelper;
use rustingale_termstructures::credit::DefaultProbabilityTermStructure;
use rustingale_termstructures::yields::YieldTermStructure;
use rustingale_time::{
    BusinessDayConvention, Calendar, Date, DateGenerationRule, DayCounter, MakeSchedule, Period,
    Schedule, TimeUnit,
};

/// The dates and day counter of a leg of a [`RiskyAssetSwap`].
#[derive(Debug, Clone)]
pub struct RiskyAssetSwapLeg {
    /// The payment dates, after the start.
    pub schedule: Schedule,
    /// The day counter.
    pub day_counter: DayCounter,
}

impl RiskyAssetSwapLeg {
    /// The length and the end of each period.
    fn periods(&self) -> impl Iterator<Item = (Real, Date)> + '_ {
        self.schedule.dates().windows(2).map(|period| {
            (
                self.day_counter.year_fraction(period[0], period[1]),
                period[1],
            )
        })
    }

    /// The value of a unit rate on the leg.
    fn annuity(&self, curve: &dyn YieldTermStructure) -> Result<Real> {
        self.periods()
            .map(|(length, end)| Ok(length * curve.discount(end, false)?))
            .sum()
    }
}

/// A bond that might default together with a swap of its coupons for a
/// floating rate plus a spread (`QuantLib::RiskyAssetSwap`).
///
/// The payer of the fixed rate holds the bond and receives the floating rate;
/// the swap goes on if the bond defaults.
#[derive(Debug, Clone)]
pub struct RiskyAssetSwap {
    fixed_payer: bool,
    nominal: Real,
    fixed_leg: RiskyAssetSwapLeg,
    floating_leg: RiskyAssetSwapLeg,
    spread: Rate,
    recovery_rate: Real,
    coupon: Option<Rate>,
}

impl RiskyAssetSwap {
    /// Package with the given `spread` over the floating rate and the par
    /// swap rate as the coupon of the bond.
    ///
    /// # Errors
    /// Returns an error if a leg has no periods or the recovery rate is not in `[0, 1]`.
    pub fn new(
        fixed_payer: bool,
        nominal: Real,
        fixed_leg: RiskyAssetSwapLeg,
        floating_leg: RiskyAssetSwapLeg,
        spread: Rate,
        recovery_rate: Real,
    ) -> Result<Self> {
        ql_require!(
            fixed_leg.schedule.len() > 1 && floating_leg.schedule.len() > 1,
            "no periods in the schedule of a leg"
        );
        ql_require!(
            (0.0..=1.0).contains(&recovery_rate),
            "recovery rate ({recovery_rate}) must be in [0, 1]"
        );
        Ok(Self {
            fixed_payer,
            nominal,
            fixed_leg,
            floating_leg,
            spread,
            recovery_rate,
            coupon: None,
        })
    }

    /// The package with a bond that pays `coupon`.
    #[must_use]
    pub const fn with_coupon(mut self, coupon: Rate) -> Self {
        self.coupon = Some(coupon);
        self
    }

    /// Whether the fixed rate is paid, and the bond held.
    pub const fn is_fixed_payer(&self) -> bool {
        self.fixed_payer
    }

    /// The nominal.
    pub const fn nominal(&self) -> Real {
        self.nominal
    }

    /// The spread over the floating rate.
    pub const fn spread(&self) -> Rate {
        self.spread
    }

    /// The value of a unit of spread on a unit of nominal
    /// (`floatAnnuity`).
    ///
    /// # Errors
    /// Returns an error if the curve cannot be evaluated.
    pub fn floating_annuity(&self, discount_curve: &dyn YieldTermStructure) -> Result<Real> {
        self.floating_leg.annuity(discount_curve)
    }

    /// The last date of the bond.
    fn maturity(&self) -> Result<Date> {
        self.fixed_leg.schedule.end_date()
    }
}

impl Instrument for RiskyAssetSwap {
    /// Expired once the last fixed payment is reached.
    fn is_expired(&self, evaluation_date: Date) -> Result<bool> {
        Ok(self.maturity()? <= evaluation_date)
    }
}

/// The values of a [`RiskyAssetSwap`]. All but the first are for a unit of
/// nominal.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct RiskyAssetSwapResults {
    /// The value of the bond and the swap for the holder of the bond; the
    /// opposite for the other side.
    pub value: Real,
    /// The spread at which bond and swap together are worth par, which is
    /// what an asset-swap buyer pays for them.
    pub fair_spread: Rate,
    /// The coupon of the bond.
    pub coupon: Rate,
    /// The fixed rate that makes the swap without spread worth zero.
    pub par_coupon: Rate,
    /// The value of a unit of fixed rate.
    pub fixed_annuity: Real,
    /// The value of a unit of spread.
    pub floating_annuity: Real,
    /// The value of what the bond recovers on default.
    pub recovery_value: Real,
    /// The value of the bond, with its recovery.
    pub risky_bond_price: Real,
}

impl InstrumentResults for RiskyAssetSwapResults {
    fn npv(&self) -> Real {
        self.value
    }
}

/// Prices asset swaps on a discount curve and the default curve of the bond
/// (the calculations of `QuantLib::RiskyAssetSwap`).
///
/// The recovery is paid on the day of default. Three deviations from C++:
/// the annuity of the fixed leg is on its own schedule, not on that of the
/// floating leg; the fair spread is per unit of the floating annuity, since
/// it is paid there, not of the fixed one; and the recovery covers all the
/// days, where C++ leaves out the last of each period.
#[derive(Clone)]
pub struct RiskyAssetSwapEngine {
    discount_curve: Arc<dyn YieldTermStructure>,
    default_curve: Arc<dyn DefaultProbabilityTermStructure>,
}

impl std::fmt::Debug for RiskyAssetSwapEngine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RiskyAssetSwapEngine")
            .field("reference_date", &self.discount_curve.reference_date())
            .finish_non_exhaustive()
    }
}

impl RiskyAssetSwapEngine {
    /// Engine on `discount_curve` and the `default_curve` of the bond, as of
    /// the reference date of the former.
    pub const fn new(
        discount_curve: Arc<dyn YieldTermStructure>,
        default_curve: Arc<dyn DefaultProbabilityTermStructure>,
    ) -> Self {
        Self {
            discount_curve,
            default_curve,
        }
    }

    /// The value of a unit paid on the day of a default during the life of
    /// the bond.
    fn unit_recovery(&self, swap: &RiskyAssetSwap) -> Result<Real> {
        let start = swap.fixed_leg.schedule.start_date()?;
        let end = swap.maturity()?;
        let mut date = start.max(self.default_curve.reference_date());
        let mut survival = self.default_curve.survival_probability(date, true)?;
        let mut value = 0.0;
        while date < end {
            date += 1;
            let previous = std::mem::replace(
                &mut survival,
                self.default_curve.survival_probability(date, true)?,
            );
            value += (previous - survival) * self.discount_curve.discount(date, false)?;
        }
        Ok(value)
    }
}

impl PricingEngine<RiskyAssetSwap> for RiskyAssetSwapEngine {
    type Results = RiskyAssetSwapResults;

    fn calculate(&self, swap: &RiskyAssetSwap) -> Result<RiskyAssetSwapResults> {
        let curve = self.discount_curve.as_ref();
        if swap.is_expired(curve.reference_date())? {
            return Ok(RiskyAssetSwapResults::default());
        }
        let survival = |date| self.default_curve.survival_probability(date, true);
        let start_discount = curve.discount(swap.fixed_leg.schedule.start_date()?, false)?;
        let maturity = swap.maturity()?;
        let end_discount = curve.discount(maturity, false)?;

        let floating_annuity = swap.floating_annuity(curve)?;
        let fixed_annuity = swap.fixed_leg.annuity(curve)?;
        let par_coupon = (start_discount - end_discount) / fixed_annuity;
        let coupon = swap.coupon.unwrap_or(par_coupon);

        let recovery_value = if swap.recovery_rate > 0.0 {
            swap.recovery_rate * self.unit_recovery(swap)?
        } else {
            0.0
        };
        let risky_annuity: Real = swap
            .fixed_leg
            .periods()
            .map(|(length, end)| Ok(length * curve.discount(end, false)? * survival(end)?))
            .sum::<Result<Real>>()?;
        let risky_bond_price =
            coupon * risky_annuity + end_discount * survival(maturity)? + recovery_value;

        // the bond and the swap without its spread
        let package = risky_bond_price - coupon * fixed_annuity + start_discount - end_discount;
        let value = swap.nominal * (package + swap.spread * floating_annuity);
        Ok(RiskyAssetSwapResults {
            value: if swap.fixed_payer { value } else { -value },
            fair_spread: (1.0 - package) / floating_annuity,
            coupon,
            par_coupon,
            fixed_annuity,
            floating_annuity,
            recovery_value,
            risky_bond_price,
        })
    }
}

/// How often and on which days a leg of an [`AssetSwapHelper`] pays.
#[derive(Debug, Clone)]
pub struct AssetSwapHelperLeg {
    /// The length of the periods.
    pub period: Period,
    /// The adjustment of the dates.
    pub convention: BusinessDayConvention,
    /// The day counter.
    pub day_counter: DayCounter,
}

/// The terms of the swap behind an [`AssetSwapHelper`].
#[derive(Clone)]
pub struct AssetSwapHelperTerms {
    /// The length of the swap.
    pub tenor: Period,
    /// Business days from the evaluation date to the start.
    pub settlement_days: Natural,
    /// The calendar.
    pub calendar: Calendar,
    /// The coupons of the bond.
    pub fixed_leg: AssetSwapHelperLeg,
    /// The floating leg.
    pub floating_leg: AssetSwapHelperLeg,
    /// The fraction of the nominal recovered on default.
    pub recovery_rate: Real,
    /// The curve for discounting.
    pub discount_curve: Arc<dyn YieldTermStructure>,
}

impl std::fmt::Debug for AssetSwapHelperTerms {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AssetSwapHelperTerms")
            .field("tenor", &self.tenor)
            .field("recovery_rate", &self.recovery_rate)
            .finish_non_exhaustive()
    }
}

/// Helper for bootstrapping default probabilities over asset-swap spreads
/// (`QuantLib::AssetSwapHelper`), for bonds that pay the par swap rate.
#[derive(Clone)]
pub struct AssetSwapHelper {
    spread: Arc<dyn Quote>,
    terms: AssetSwapHelperTerms,
    swap: RiskyAssetSwap,
    earliest_date: Date,
    latest_date: Date,
}

impl std::fmt::Debug for AssetSwapHelper {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AssetSwapHelper")
            .field("terms", &self.terms)
            .field("earliest_date", &self.earliest_date)
            .field("latest_date", &self.latest_date)
            .finish_non_exhaustive()
    }
}

impl AssetSwapHelper {
    /// A swap of the given terms, quoted at `spread` on `evaluation_date`.
    ///
    /// # Errors
    /// Returns an error if the swap cannot be built.
    pub fn new(
        spread: Arc<dyn Quote>,
        terms: AssetSwapHelperTerms,
        evaluation_date: Date,
    ) -> Result<Self> {
        let calendar = &terms.calendar;
        let settlement_days = Integer::try_from(terms.settlement_days)
            .map_err(|_| QlError::InvalidArgument("too many settlement days".into()))?;
        let start = calendar.advance(
            evaluation_date,
            settlement_days,
            TimeUnit::Days,
            BusinessDayConvention::Following,
            false,
        )?;
        let maturity = start.checked_add_period(terms.tenor)?;
        let leg = |leg: &AssetSwapHelperLeg| -> Result<RiskyAssetSwapLeg> {
            Ok(RiskyAssetSwapLeg {
                schedule: MakeSchedule::new()
                    .from(start)
                    .to(maturity)
                    .with_tenor(leg.period)
                    .with_calendar(calendar.clone())
                    .with_convention(leg.convention)
                    .with_termination_date_convention(leg.convention)
                    .with_rule(DateGenerationRule::Forward)
                    .build()?,
                day_counter: leg.day_counter.clone(),
            })
        };
        let swap = RiskyAssetSwap::new(
            true,
            100.0,
            leg(&terms.fixed_leg)?,
            leg(&terms.floating_leg)?,
            0.01,
            terms.recovery_rate,
        )?;
        Ok(Self {
            latest_date: calendar.adjust(maturity, terms.fixed_leg.convention),
            spread,
            terms,
            swap,
            earliest_date: start,
        })
    }

    /// The swap, at a spread of 1%.
    pub const fn swap(&self) -> &RiskyAssetSwap {
        &self.swap
    }
}

impl BootstrapHelper<dyn DefaultProbabilityTermStructure> for AssetSwapHelper {
    fn quote(&self) -> Result<Real> {
        self.spread.value()
    }

    fn implied_quote(&self, ts: &dyn DefaultProbabilityTermStructure) -> Result<Real> {
        let default_curve = ts.snapshot().ok_or_else(|| {
            QlError::InvalidOperation(
                "asset-swap helper needs a curve that can be snapshotted".into(),
            )
        })?;
        let engine =
            RiskyAssetSwapEngine::new(Arc::clone(&self.terms.discount_curve), default_curve);
        Ok(engine.calculate(&self.swap)?.fair_spread)
    }

    fn earliest_date(&self) -> Date {
        self.earliest_date
    }

    fn pillar_date(&self) -> Date {
        self.latest_date
    }
}
