//! Stub IBOR coupon fixing on selected/interpolated indices
//! matching `ql/cashflows/stubiborcoupon.{hpp,cpp}`.

use crate::cashflow::CashFlow;
use crate::coupon::Coupon;
use crate::floating_rate_coupon::{FloatingRateCoupon, FloatingRateCouponPricer};
use crate::ibor_coupon::{IborCoupon, IborCouponLike};
use rustingale_core::{Integer, Natural, QlError, Rate, Real, Result, Spread, ql_require};
use rustingale_indexes::{IborIndex, Index, InterestRateIndex};
use rustingale_time::{BusinessDayConvention, Date, DayCounter, Period, TimeUnit};
use std::any::Any;
use std::sync::Arc;

/// Convention used to select or interpolate candidate indices for an irregular Ibor coupon
/// (`QuantLib::StubIndexSelection::Convention`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum StubIndexConvention {
    /// Select the candidate index whose maturity is closest to the coupon end date.
    #[default]
    ClosestIndex,
    /// Linearly interpolate in calendar days between the two bracketing candidate maturities.
    Interpolated,
}

/// Candidate index selection configuration for irregular Ibor periods
/// (`QuantLib::StubIndexSelection`).
#[derive(Debug, Clone, Default)]
pub struct StubIndexSelection {
    convention: StubIndexConvention,
    indices: Vec<Arc<IborIndex>>,
}

impl StubIndexSelection {
    /// Creates a `StubIndexSelection` with `convention` and candidate `indices`.
    pub fn new(convention: StubIndexConvention, indices: Vec<Arc<IborIndex>>) -> Result<Self> {
        ql_require!(
            !indices.is_empty(),
            "no candidate indices provided for stub index selection"
        );
        Ok(Self {
            convention,
            indices,
        })
    }

    /// Creates a `StubIndexSelection` from `Option<Arc<IborIndex>>` entries (rejecting `None`,
    /// mirroring QuantLib's null pointer guard).
    pub fn from_options(
        convention: StubIndexConvention,
        indices: Vec<Option<Arc<IborIndex>>>,
    ) -> Result<Self> {
        ql_require!(
            !indices.is_empty(),
            "no candidate indices provided for stub index selection"
        );
        let mut resolved = Vec::with_capacity(indices.len());
        for idx in indices {
            resolved.push(idx.ok_or_else(|| {
                QlError::InvalidArgument("null candidate index for stub index selection".into())
            })?);
        }
        Self::new(convention, resolved)
    }

    /// Returns `true` if no candidate indices are configured.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.indices.is_empty()
    }

    /// Returns the stub index selection convention.
    #[inline]
    pub const fn convention(&self) -> StubIndexConvention {
        self.convention
    }

    /// Returns the candidate IBOR indices.
    #[inline]
    pub fn indices(&self) -> &[Arc<IborIndex>] {
        &self.indices
    }
}

/// Component index and its weight in a [`WeightedIborIndex`].
pub type WeightedIndexComponent = (Arc<IborIndex>, Real);

/// Fixed-weight linear combination of IBOR indices (`QuantLib::StubIborCoupon::WeightedIndex`).
#[derive(Debug, Clone)]
pub struct WeightedIborIndex {
    name: String,
    tenor: Period,
    components: Vec<WeightedIndexComponent>,
    representative: IborIndex,
}

impl WeightedIborIndex {
    /// Creates a `WeightedIborIndex` from `(index, weight)` components, validating matching conventions.
    pub fn new(components: Vec<WeightedIndexComponent>) -> Result<Self> {
        ql_require!(
            !components.is_empty(),
            "no components given for weighted index"
        );
        let first = &components[0].0;
        let mut longest_tenor = first.tenor();
        for (idx, _) in &components {
            ql_require!(
                idx.fixing_days() == first.fixing_days(),
                "{} fixing days ({}) do not match {} ({})",
                idx.name(),
                idx.fixing_days(),
                first.name(),
                first.fixing_days()
            );
            ql_require!(
                idx.fixing_calendar() == first.fixing_calendar(),
                "{} fixing calendar does not match {}",
                idx.name(),
                first.name()
            );
            ql_require!(
                idx.day_counter() == first.day_counter(),
                "{} day counter does not match {}",
                idx.name(),
                first.name()
            );
            ql_require!(
                idx.currency() == first.currency(),
                "{} currency does not match {}",
                idx.name(),
                first.name()
            );
            if idx.tenor() > longest_tenor {
                longest_tenor = idx.tenor();
            }
        }

        let mut parts = Vec::with_capacity(components.len());
        for (idx, weight) in &components {
            parts.push(format!("{}({weight:.4})", idx.name()));
        }
        let name = parts.join(" + ");

        let representative = IborIndex::new(
            "Weighted",
            longest_tenor,
            first.fixing_days(),
            first.currency().clone(),
            first.fixing_calendar(),
            first.business_day_convention(),
            first.end_of_month(),
            first.day_counter().clone(),
        );

        Ok(Self {
            name,
            tenor: longest_tenor,
            components,
            representative,
        })
    }

    /// Returns the name of this weighted index.
    #[inline]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Returns the longest tenor among the components.
    #[inline]
    pub const fn tenor(&self) -> Period {
        self.tenor
    }

    /// Returns the weighted components.
    #[inline]
    pub fn components(&self) -> &[WeightedIndexComponent] {
        &self.components
    }

    /// Returns the representative [`IborIndex`] holding shared conventions.
    #[inline]
    pub const fn representative(&self) -> &IborIndex {
        &self.representative
    }

    /// Returns the maximum maturity date across all component indices.
    pub fn maturity_date(&self, value_date: Date) -> Result<Date> {
        let mut maturity = Date::min_date();
        for (idx, _) in &self.components {
            maturity = maturity.max(idx.maturity_date(value_date)?);
        }
        Ok(maturity)
    }

    /// Computes the weighted fixing at `fixing_date` given `eval_date`.
    pub fn fixing(
        &self,
        fixing_date: Date,
        eval_date: Date,
        forecast_todays_fixing: bool,
    ) -> Result<Rate> {
        let mut result = 0.0;
        for (idx, weight) in &self.components {
            result += weight * idx.fixing(fixing_date, eval_date, forecast_todays_fixing)?;
        }
        Ok(result)
    }

    /// Computes the weighted past fixing if all components have a historical fixing.
    pub fn past_fixing(&self, fixing_date: Date) -> Result<Option<Rate>> {
        let mut result = 0.0;
        for (idx, weight) in &self.components {
            let Some(comp_fix) = idx.past_fixing(fixing_date)? else {
                return Ok(None);
            };
            result += weight * comp_fix;
        }
        Ok(Some(result))
    }

    /// Returns `true` if every component has a historical fixing at `fixing_date`.
    pub fn all_have_historical_fixing(&self, fixing_date: Date) -> bool {
        self.components
            .iter()
            .all(|(idx, _)| idx.has_historical_fixing(fixing_date))
    }
}

fn select_components(
    selection: &StubIndexSelection,
    fixing_date: Date,
    accrual_start_date: Date,
    accrual_end_date: Date,
) -> Result<Vec<WeightedIndexComponent>> {
    ql_require!(
        !selection.is_empty(),
        "no candidate indices provided for stub index selection"
    );
    let mut candidates: Vec<(Date, Arc<IborIndex>)> = Vec::with_capacity(selection.indices().len());
    for candidate in selection.indices() {
        let candidate_value_date = candidate.value_date(fixing_date)?;
        ql_require!(
            candidate_value_date == accrual_start_date,
            "{} value date {candidate_value_date} does not match accrual start date {accrual_start_date}",
            candidate.name()
        );
        let mat = candidate.maturity_date(candidate_value_date)?;
        candidates.push((mat, candidate.clone()));
    }
    candidates.sort_by_key(|(mat, _)| *mat);
    for w in candidates.windows(2) {
        ql_require!(
            w[0].0 < w[1].0,
            "duplicate candidate index maturity {}",
            w[1].0
        );
    }

    match selection.convention() {
        StubIndexConvention::ClosestIndex => {
            let mut best = &candidates[0];
            let mut best_dist = (best.0 - accrual_end_date).abs();
            for cand in &candidates[1..] {
                let d = (cand.0 - accrual_end_date).abs();
                if d < best_dist {
                    best = cand;
                    best_dist = d;
                }
            }
            Ok(vec![(best.1.clone(), 1.0)])
        }
        StubIndexConvention::Interpolated => {
            let pos = candidates.partition_point(|(mat, _)| *mat < accrual_end_date);
            ql_require!(
                pos < candidates.len(),
                "index maturities do not bracket irregular coupon end date {accrual_end_date}"
            );
            if candidates[pos].0 == accrual_end_date {
                return Ok(vec![(candidates[pos].1.clone(), 1.0)]);
            }
            ql_require!(
                pos > 0,
                "index maturities do not bracket irregular coupon end date {accrual_end_date}"
            );
            let shorter = &candidates[pos - 1];
            let longer = &candidates[pos];
            let weight =
                Real::from(accrual_end_date - shorter.0) / Real::from(longer.0 - shorter.0);
            Ok(vec![
                (shorter.1.clone(), 1.0 - weight),
                (longer.1.clone(), weight),
            ])
        }
    }
}

/// Stub IBOR coupon fixing on an explicitly supplied selection of indices
/// (`QuantLib::StubIborCoupon`).
#[derive(Debug)]
pub struct StubIborCoupon {
    inner: IborCoupon,
    stub_index_selection: StubIndexSelection,
    weighted_index: WeightedIborIndex,
}

impl StubIborCoupon {
    /// Creates a `StubIborCoupon`.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors QuantLib C++ constructor"
    )]
    pub fn new(
        payment_date: Date,
        nominal: Real,
        start_date: Date,
        end_date: Date,
        fixing_days: Option<Natural>,
        stub_index_selection: StubIndexSelection,
        gearing: Real,
        spread: Spread,
        ref_period_start: Option<Date>,
        ref_period_end: Option<Date>,
        day_counter: Option<DayCounter>,
        is_in_arrears: bool,
        ex_coupon_date: Option<Date>,
        fixing_convention: BusinessDayConvention,
    ) -> Result<Self> {
        ql_require!(
            !stub_index_selection.is_empty(),
            "StubIborCoupon requires a non-empty stub index selection"
        );
        ql_require!(
            !is_in_arrears,
            "stub index selection is not supported for in-arrears coupons"
        );
        let first_idx = &stub_index_selection.indices()[0];
        let eff_fixing_days = fixing_days.unwrap_or_else(|| first_idx.fixing_days());
        let fixing_date = first_idx.fixing_calendar().advance(
            start_date,
            -(eff_fixing_days as Integer),
            TimeUnit::Days,
            fixing_convention,
            false,
        )?;
        let components =
            select_components(&stub_index_selection, fixing_date, start_date, end_date)?;
        let weighted_index = WeightedIborIndex::new(components)?;
        let inner = IborCoupon::new(
            payment_date,
            nominal,
            start_date,
            end_date,
            Some(eff_fixing_days),
            Arc::new(weighted_index.representative().clone()),
            gearing,
            spread,
            ref_period_start,
            ref_period_end,
            day_counter,
            is_in_arrears,
            ex_coupon_date,
            fixing_convention,
        )?
        .with_indexed_coupon(true);

        let actual_fixing = inner.fixing_date()?;
        for (comp, _) in weighted_index.components() {
            let vd = comp.value_date(actual_fixing)?;
            ql_require!(
                vd == start_date,
                "{} value date for the coupon fixing date {actual_fixing} does not match accrual start date {start_date}",
                comp.name()
            );
        }

        Ok(Self {
            inner,
            stub_index_selection,
            weighted_index,
        })
    }

    /// Configures whether historic fixings are enforced on `eval_date`.
    #[must_use]
    pub fn with_enforce_todays_historic_fixings(mut self, flag: bool) -> Self {
        self.inner = self.inner.with_enforce_todays_historic_fixings(flag);
        self
    }

    pub(crate) const fn inner(&self) -> &IborCoupon {
        &self.inner
    }

    /// Returns the stub index selection configuration.
    #[inline]
    pub const fn stub_index_selection(&self) -> &StubIndexSelection {
        &self.stub_index_selection
    }

    /// Returns the weighted index constructed for this stub coupon.
    #[inline]
    pub const fn weighted_index(&self) -> &WeightedIborIndex {
        &self.weighted_index
    }

    /// Returns the end of the deposit period underlying the fixing: the latest
    /// maturity of the selected indices (stub coupons are always indexed).
    pub fn fixing_end_date(&self) -> Result<Date> {
        self.weighted_index
            .maturity_date(self.inner.accrual_start_date())
    }

    /// Returns `true` if all selected component indices have fixed as of `eval_date`.
    pub fn has_fixed(&self, eval_date: Date, enforce_todays_historic_fixings: bool) -> bool {
        let Ok(f_date) = self.inner.fixing_date() else {
            return false;
        };
        if f_date > eval_date {
            return false;
        }
        if f_date < eval_date || enforce_todays_historic_fixings {
            return true;
        }
        self.weighted_index.all_have_historical_fixing(f_date)
    }
}

impl IborCouponLike for StubIborCoupon {
    fn ibor_index_arc(&self) -> &Arc<IborIndex> {
        self.inner.ibor_index()
    }

    fn ibor_index_fixing(
        &self,
        eval_date: Date,
        _enforce_todays_historic_fixings: bool,
        _use_indexed_coupon: bool,
    ) -> Result<Rate> {
        let f_date = self.inner.fixing_date()?;
        self.weighted_index.fixing(f_date, eval_date, false)
    }

    fn enforce_todays_historic_fixings(&self) -> bool {
        self.inner.enforce_todays_historic_fixings()
    }
}

impl CashFlow for StubIborCoupon {
    fn date(&self) -> Date {
        self.inner.date()
    }

    fn amount(&self, eval_date: Date) -> Result<Real> {
        Ok(self.rate(eval_date)? * self.accrual_period() * self.nominal())
    }

    fn ex_coupon_date(&self) -> Option<Date> {
        self.inner.ex_coupon_date()
    }

    fn as_coupon(&self) -> Option<&dyn Coupon> {
        Some(self)
    }

    fn as_floating_coupon(&self) -> Option<&dyn FloatingRateCoupon> {
        Some(self)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

impl Coupon for StubIborCoupon {
    fn nominal(&self) -> Real {
        self.inner.nominal()
    }

    fn accrual_start_date(&self) -> Date {
        self.inner.accrual_start_date()
    }

    fn accrual_end_date(&self) -> Date {
        self.inner.accrual_end_date()
    }

    fn reference_period_start(&self) -> Date {
        self.inner.reference_period_start()
    }

    fn reference_period_end(&self) -> Date {
        self.inner.reference_period_end()
    }

    fn day_counter(&self) -> &DayCounter {
        self.inner.day_counter()
    }

    fn rate(&self, eval_date: Date) -> Result<Rate> {
        let p = self
            .inner
            .pricer()
            .ok_or_else(|| QlError::MissingData("pricer not set".into()))?;
        p.swaplet_rate(self, eval_date)
    }

    fn accrued_amount(&self, d: Date, eval_date: Date) -> Result<Real> {
        if d <= self.accrual_start_date() || d > self.date() {
            Ok(0.0)
        } else {
            Ok(self.nominal() * self.rate(eval_date)? * self.accrued_period(d))
        }
    }
}

impl FloatingRateCoupon for StubIborCoupon {
    fn index(&self) -> &dyn InterestRateIndex {
        self.inner.index()
    }

    fn index_arc(&self) -> Arc<dyn InterestRateIndex> {
        self.inner.index_arc()
    }

    fn fixing_days(&self) -> Natural {
        self.inner.fixing_days()
    }

    fn fixing_date(&self) -> Result<Date> {
        self.inner.fixing_date()
    }

    fn gearing(&self) -> Real {
        self.inner.gearing()
    }

    fn spread(&self) -> Spread {
        self.inner.spread()
    }

    fn is_in_arrears(&self) -> bool {
        self.inner.is_in_arrears()
    }

    fn fixing_convention(&self) -> BusinessDayConvention {
        self.inner.fixing_convention()
    }

    fn index_fixing(&self, eval_date: Date) -> Result<Rate> {
        let f_date = self.inner.fixing_date()?;
        self.weighted_index.fixing(f_date, eval_date, false)
    }

    fn set_pricer(&self, pricer: Option<Arc<dyn FloatingRateCouponPricer>>) -> Result<()> {
        self.inner.set_pricer(pricer)
    }

    fn pricer(&self) -> Option<Arc<dyn FloatingRateCouponPricer>> {
        self.inner.pricer()
    }
}
