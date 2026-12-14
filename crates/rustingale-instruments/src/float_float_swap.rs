//! Float-float swap (`ql/instruments/floatfloatswap.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_cashflows::{CashFlow, CmsLeg, CmsSpreadLeg, IborLeg, Leg, Redemption};
use rustingale_core::{
    QL_EPSILON, QlError, Rate, Real, Result, Size, Spread, Time, close, ql_require,
};
use rustingale_indexes::{IborIndex, SwapIndex, SwapSpreadIndex};
use rustingale_time::{BusinessDayConvention, Date, DayCounter, Schedule};

use crate::instrument::Instrument;
use crate::swap::{Swap, SwapResults, SwapType};

const BASIS_POINT: Real = 1.0e-4;

/// The index of a float-float swap leg.
#[derive(Debug, Clone)]
pub enum FloatingIndex {
    /// An Ibor index: an Ibor leg.
    Ibor(Arc<IborIndex>),
    /// A swap index: a CMS leg.
    Cms(Arc<SwapIndex>),
    /// The spread between two swap rates: a CMS-spread leg.
    CmsSpread(Arc<SwapSpreadIndex>),
}

impl From<Arc<IborIndex>> for FloatingIndex {
    fn from(index: Arc<IborIndex>) -> Self {
        Self::Ibor(index)
    }
}

impl From<Arc<SwapIndex>> for FloatingIndex {
    fn from(index: Arc<SwapIndex>) -> Self {
        Self::Cms(index)
    }
}

impl From<Arc<SwapSpreadIndex>> for FloatingIndex {
    fn from(index: Arc<SwapSpreadIndex>) -> Self {
        Self::CmsSpread(index)
    }
}

/// The terms of one leg of a [`FloatFloatSwap`].
///
/// Per-coupon vectors hold one entry per schedule period; the builders set a
/// constant value on every coupon.
#[derive(Debug, Clone)]
pub struct FloatFloatLegTerms {
    nominals: Vec<Real>,
    schedule: Schedule,
    index: FloatingIndex,
    day_count: DayCounter,
    gearings: Vec<Real>,
    spreads: Vec<Spread>,
    caps: Option<Vec<Rate>>,
    floors: Option<Vec<Rate>>,
    payment_convention: Option<BusinessDayConvention>,
}

impl FloatFloatLegTerms {
    /// A leg of constant `nominal` on `index` over `schedule`, with gearing 1,
    /// no spread, cap or floor, paid on the schedule's convention.
    pub fn new(
        nominal: Real,
        schedule: Schedule,
        index: impl Into<FloatingIndex>,
        day_count: DayCounter,
    ) -> Self {
        let n = schedule.len().saturating_sub(1);
        Self {
            nominals: vec![nominal; n],
            gearings: vec![1.0; n],
            spreads: vec![0.0; n],
            schedule,
            index: index.into(),
            day_count,
            caps: None,
            floors: None,
            payment_convention: None,
        }
    }

    fn periods(&self) -> usize {
        self.schedule.len().saturating_sub(1)
    }

    /// Per-coupon notionals.
    #[must_use]
    pub fn with_nominals(mut self, nominals: Vec<Real>) -> Self {
        self.nominals = nominals;
        self
    }

    /// The same gearing on every coupon.
    #[must_use]
    pub fn with_gearing(mut self, gearing: Real) -> Self {
        self.gearings = vec![gearing; self.periods()];
        self
    }

    /// Per-coupon gearings.
    #[must_use]
    pub fn with_gearings(mut self, gearings: Vec<Real>) -> Self {
        self.gearings = gearings;
        self
    }

    /// The same spread on every coupon.
    #[must_use]
    pub fn with_spread(mut self, spread: Spread) -> Self {
        self.spreads = vec![spread; self.periods()];
        self
    }

    /// Per-coupon spreads.
    #[must_use]
    pub fn with_spreads(mut self, spreads: Vec<Spread>) -> Self {
        self.spreads = spreads;
        self
    }

    /// The same cap on every coupon.
    #[must_use]
    pub fn with_cap(mut self, cap: Rate) -> Self {
        self.caps = Some(vec![cap; self.periods()]);
        self
    }

    /// Per-coupon caps.
    #[must_use]
    pub fn with_caps(mut self, caps: Vec<Rate>) -> Self {
        self.caps = Some(caps);
        self
    }

    /// The same floor on every coupon.
    #[must_use]
    pub fn with_floor(mut self, floor: Rate) -> Self {
        self.floors = Some(vec![floor; self.periods()]);
        self
    }

    /// Per-coupon floors.
    #[must_use]
    pub fn with_floors(mut self, floors: Vec<Rate>) -> Self {
        self.floors = Some(floors);
        self
    }

    /// Payment convention; defaults to the schedule's.
    #[must_use]
    pub const fn with_payment_convention(mut self, convention: BusinessDayConvention) -> Self {
        self.payment_convention = Some(convention);
        self
    }

    /// The per-coupon notionals.
    pub fn nominals(&self) -> &[Real] {
        &self.nominals
    }

    /// The schedule.
    pub const fn schedule(&self) -> &Schedule {
        &self.schedule
    }

    /// The index.
    pub const fn index(&self) -> &FloatingIndex {
        &self.index
    }

    /// The day counter.
    pub const fn day_count(&self) -> &DayCounter {
        &self.day_count
    }

    /// The per-coupon gearings (a vanishing gearing is replaced by
    /// `QL_EPSILON`).
    pub fn gearings(&self) -> &[Real] {
        &self.gearings
    }

    /// The per-coupon spreads.
    pub fn spreads(&self) -> &[Spread] {
        &self.spreads
    }

    fn validate(&self, leg: usize) -> Result<()> {
        let n = self.periods();
        ql_require!(
            self.nominals.len() == n,
            "nominal{leg} size ({}) does not match schedule{leg} size ({})",
            self.nominals.len(),
            self.schedule.len()
        );
        for (what, len) in [
            ("gearing", Some(self.gearings.len())),
            ("cappedRate", self.caps.as_ref().map(Vec::len)),
            ("flooredRate", self.floors.as_ref().map(Vec::len)),
        ] {
            if let Some(len) = len {
                ql_require!(
                    len == n,
                    "nominal{leg} size ({n}) does not match {what}{leg} size ({len})"
                );
            }
        }
        Ok(())
    }

    fn build_leg(&self) -> Result<Leg> {
        let convention = self
            .payment_convention
            .unwrap_or_else(|| self.schedule.business_day_convention());
        // the three builders share no trait
        macro_rules! build {
            ($builder:ident, $index:expr) => {{
                let mut leg = $builder::new(self.schedule.clone(), Arc::clone($index))
                    .with_notionals(self.nominals.clone())
                    .with_payment_day_counter(self.day_count.clone())
                    .with_payment_adjustment(convention)
                    .with_spreads(self.spreads.clone())
                    .with_gearings(self.gearings.clone());
                if let Some(caps) = &self.caps {
                    leg = leg.with_caps(caps.clone());
                }
                if let Some(floors) = &self.floors {
                    leg = leg.with_floors(floors.clone());
                }
                leg.build()
            }};
        }
        match &self.index {
            FloatingIndex::Ibor(index) => build!(IborLeg, index),
            FloatingIndex::Cms(index) => build!(CmsLeg, index),
            FloatingIndex::CmsSpread(index) => build!(CmsSpreadLeg, index),
        }
    }
}

/// Inserts a redemption after each coupon whose notional differs from the
/// next one's, for the notional exchanged there.
fn add_intermediate_exchanges(leg: &mut Leg, nominals: &mut Vec<Real>) -> Result<()> {
    let mut i = 0;
    while i + 1 < leg.len() {
        let exchanged = nominals[i] - nominals[i + 1];
        if !close(exchanged, 0.0) {
            let date = leg[i].date();
            leg.insert(i + 1, Arc::new(Redemption::new(exchanged, date)?));
            nominals.insert(i + 1, nominals[i]);
            i += 1;
        }
        i += 1;
    }
    Ok(())
}

/// What a flow of a [`FloatFloatSwap`] pays.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum FloatFloatFlowKind {
    /// `nominal * accrual_time` times the rate `gearing * fixing + spread`,
    /// capped and floored.
    Coupon {
        /// The notional.
        nominal: Real,
        /// The accrual period.
        accrual_time: Time,
        /// The gearing.
        gearing: Real,
        /// The spread.
        spread: Spread,
        /// The highest rate.
        cap: Option<Rate>,
        /// The lowest rate, which wins over the cap.
        floor: Option<Rate>,
    },
    /// This amount of notional.
    Redemption(Real),
}

/// A flow of a [`FloatFloatSwap`] as its swaption engine sees it (C++ has
/// them in `FloatFloatSwap::arguments`). A redemption has the dates of the
/// coupon it follows.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FloatFloatFlow {
    /// The start of the period.
    pub reset_date: Date,
    /// The fixing date.
    pub fixing_date: Date,
    /// The payment date.
    pub pay_date: Date,
    /// What is paid.
    pub kind: FloatFloatFlowKind,
}

/// A swap exchanging two floating legs, Ibor, CMS or CMS-spread, with optional caps,
/// floors and notional exchanges (`QuantLib::FloatFloatSwap`).
///
/// A payer pays leg 1 and receives leg 2.
#[derive(Debug, Clone)]
pub struct FloatFloatSwap {
    swap: Swap,
    swap_type: SwapType,
    leg1: FloatFloatLegTerms,
    leg2: FloatFloatLegTerms,
    intermediate_capital_exchange: bool,
    final_capital_exchange: bool,
}

impl FloatFloatSwap {
    /// Swap of `leg1` against `leg2`; notionals are exchanged wherever they
    /// change if `intermediate_capital_exchange`, and at the end if
    /// `final_capital_exchange`.
    ///
    /// # Errors
    /// Returns an error if a per-coupon vector does not match its schedule,
    /// or if a leg cannot be built.
    pub fn new(
        swap_type: SwapType,
        mut leg1: FloatFloatLegTerms,
        mut leg2: FloatFloatLegTerms,
        intermediate_capital_exchange: bool,
        final_capital_exchange: bool,
    ) -> Result<Self> {
        leg1.validate(1)?;
        leg2.validate(2)?;
        for terms in [&mut leg1, &mut leg2] {
            for g in &mut terms.gearings {
                if close(*g, 0.0) {
                    *g = QL_EPSILON;
                }
            }
        }
        let mut legs = [leg1.build_leg()?, leg2.build_leg()?];
        let mut nominals = [leg1.nominals.clone(), leg2.nominals.clone()];
        if intermediate_capital_exchange {
            for (leg, nominals) in legs.iter_mut().zip(&mut nominals) {
                add_intermediate_exchanges(leg, nominals)?;
            }
        }
        if final_capital_exchange {
            for (leg, nominals) in legs.iter_mut().zip(&mut nominals) {
                if let (Some(&last), Some(cf)) = (nominals.last(), leg.last()) {
                    let redemption: Arc<dyn CashFlow> = Arc::new(Redemption::new(last, cf.date())?);
                    leg.push(redemption);
                }
            }
        }
        let [first, second] = legs;
        let swap = match swap_type {
            SwapType::Payer => Swap::new(first, second),
            SwapType::Receiver => Swap::from_legs(vec![first, second], &[false, true])?,
        };
        Ok(Self {
            swap,
            swap_type,
            leg1,
            leg2,
            intermediate_capital_exchange,
            final_capital_exchange,
        })
    }

    /// The underlying two-leg swap.
    pub const fn swap(&self) -> &Swap {
        &self.swap
    }

    /// Payer or receiver.
    pub const fn swap_type(&self) -> SwapType {
        self.swap_type
    }

    /// The terms of leg 1.
    pub const fn leg1_terms(&self) -> &FloatFloatLegTerms {
        &self.leg1
    }

    /// The terms of leg 2.
    pub const fn leg2_terms(&self) -> &FloatFloatLegTerms {
        &self.leg2
    }

    /// Whether notionals are exchanged where they change.
    pub const fn intermediate_capital_exchange(&self) -> bool {
        self.intermediate_capital_exchange
    }

    /// Whether notionals are exchanged at the end.
    pub const fn final_capital_exchange(&self) -> bool {
        self.final_capital_exchange
    }

    /// Leg 1's cash flows.
    pub fn leg1(&self) -> &Leg {
        &self.swap.legs()[0]
    }

    /// Leg 2's cash flows.
    pub fn leg2(&self) -> &Leg {
        &self.swap.legs()[1]
    }

    /// The flows of leg 1 and of leg 2.
    ///
    /// # Errors
    /// Returns an error if a coupon's fixing date cannot be computed.
    pub fn flows(&self) -> Result<[Vec<FloatFloatFlow>; 2]> {
        Ok([
            Self::leg_flows(self.leg1(), &self.leg1)?,
            Self::leg_flows(self.leg2(), &self.leg2)?,
        ])
    }

    fn leg_flows(leg: &Leg, terms: &FloatFloatLegTerms) -> Result<Vec<FloatFloatFlow>> {
        let mut flows: Vec<FloatFloatFlow> = Vec::with_capacity(leg.len());
        let mut coupons = 0;
        for cf in leg {
            let flow = if let Some(coupon) = cf.as_floating_coupon() {
                let rate = |rates: &Option<Vec<Rate>>, i: Size| {
                    rates.as_ref().and_then(|rates| rates.get(i)).copied()
                };
                let kind = FloatFloatFlowKind::Coupon {
                    nominal: coupon.nominal(),
                    accrual_time: coupon.accrual_period(),
                    gearing: coupon.gearing(),
                    spread: coupon.spread(),
                    cap: rate(&terms.caps, coupons),
                    floor: rate(&terms.floors, coupons),
                };
                coupons += 1;
                FloatFloatFlow {
                    reset_date: coupon.accrual_start_date(),
                    fixing_date: coupon.fixing_date()?,
                    pay_date: cf.date(),
                    kind,
                }
            } else {
                let coupon = flows.last().ok_or_else(|| {
                    QlError::InvalidArgument(format!(
                        "nominal redemption on {} has no corresponding coupon",
                        cf.date()
                    ))
                })?;
                FloatFloatFlow {
                    // known whatever the date
                    kind: FloatFloatFlowKind::Redemption(cf.amount(cf.date())?),
                    pay_date: cf.date(),
                    ..*coupon
                }
            };
            flows.push(flow);
        }
        Ok(flows)
    }

    fn fair_spread(results: &SwapResults, leg: usize, spreads: &[Spread]) -> Result<Spread> {
        let bps = results.leg_bps.get(leg).copied().unwrap_or(0.0);
        ql_require!(bps != 0.0, "fair spread {} not available", leg + 1);
        let current = spreads.first().copied().unwrap_or(0.0);
        Ok(current - results.value / (bps / BASIS_POINT))
    }

    /// The spread on leg 1 making the swap worth zero, from `results`.
    ///
    /// # Errors
    /// Returns "fair spread 1 not available" when leg 1's BPS vanishes, as
    /// for an expired swap or a zero notional.
    pub fn fair_spread1(&self, results: &SwapResults) -> Result<Spread> {
        Self::fair_spread(results, 0, &self.leg1.spreads)
    }

    /// The spread on leg 2 making the swap worth zero, from `results`.
    ///
    /// # Errors
    /// Returns "fair spread 2 not available" when leg 2's BPS vanishes.
    pub fn fair_spread2(&self, results: &SwapResults) -> Result<Spread> {
        Self::fair_spread(results, 1, &self.leg2.spreads)
    }
}

impl AsRef<Swap> for FloatFloatSwap {
    fn as_ref(&self) -> &Swap {
        &self.swap
    }
}

impl Instrument for FloatFloatSwap {
    fn is_expired(&self, evaluation_date: Date) -> Result<bool> {
        self.swap.is_expired(evaluation_date)
    }
}

#[cfg(test)]
mod tests {
    use rustingale_cashflows::SimpleCashFlow;
    use rustingale_time::Month;

    use super::*;

    fn flow(day: i32) -> Arc<dyn CashFlow> {
        Arc::new(SimpleCashFlow::new(1.0, Date::new(day, Month::January, 2030).unwrap()).unwrap())
    }

    #[test]
    fn intermediate_exchanges_follow_notional_changes() {
        let mut leg: Leg = vec![flow(1), flow(2), flow(3), flow(4)];
        let mut nominals = vec![100.0, 100.0, 60.0, 50.0];
        add_intermediate_exchanges(&mut leg, &mut nominals).unwrap();
        // redemptions of 40 after the 2nd coupon and 10 after the 3rd
        let amounts: Vec<_> = leg
            .iter()
            .map(|cf| (cf.date().day_of_month(), cf.amount(cf.date()).unwrap()))
            .collect();
        assert_eq!(
            amounts,
            [(1, 1.0), (2, 1.0), (2, 40.0), (3, 1.0), (3, 10.0), (4, 1.0)]
        );
        assert_eq!(nominals, [100.0, 100.0, 100.0, 60.0, 60.0, 50.0]);
    }
}
