//! Fixed-vs-floating swap with per-coupon nominals, rates, gearings and
//! spreads, and optional capital exchanges
//! (`ql/instruments/nonstandardswap.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_cashflows::{CashFlow, FixedRateLeg, Leg, Redemption};
use rustingale_core::{
    Compounding, Integer, QL_EPSILON, QlError, Rate, Real, Result, Spread, Time, close, ql_require,
};
use rustingale_time::{BusinessDayConvention, Calendar, Date, DayCounter, Frequency, Schedule};

use crate::floating_leg::{FloatingLegIndex, FloatingLegSpec, OvernightConventions};
use crate::instrument::Instrument;
use crate::multiple_resets_swap::MultipleResetsSwap;
use crate::overnight_indexed_swap::OvernightIndexedSwap;
use crate::swap::{FixedVsFloatingSwap, Swap, SwapType, VanillaSwap};

/// Gearing and spread: one for every coupon, or one each.
#[derive(Debug, Clone, PartialEq)]
enum Coefficients {
    Single {
        gearing: Real,
        spread: Spread,
    },
    PerCoupon {
        gearings: Vec<Real>,
        spreads: Vec<Spread>,
    },
}

/// The terms of a [`NonstandardSwap`] (the arguments of C++'s
/// constructors). Per-coupon vectors hold one entry per schedule period.
#[derive(Debug, Clone)]
pub struct NonstandardSwapTerms {
    swap_type: SwapType,
    fixed_nominals: Vec<Real>,
    floating_nominals: Vec<Real>,
    fixed_schedule: Schedule,
    fixed_rates: Vec<Rate>,
    fixed_day_count: DayCounter,
    floating_schedule: Schedule,
    index: FloatingLegIndex,
    coefficients: Coefficients,
    floating_day_count: DayCounter,
    intermediate_capital_exchange: bool,
    final_capital_exchange: bool,
    payment_convention: Option<BusinessDayConvention>,
    payment_lag: Integer,
    payment_calendar: Option<Calendar>,
}

impl NonstandardSwapTerms {
    /// Terms with unit gearing, no spread, no capital exchange, the
    /// floating schedule's convention for payments, no lag and the
    /// schedules' calendars.
    #[expect(clippy::too_many_arguments, reason = "mirrors the C++ constructor")]
    pub fn new(
        swap_type: SwapType,
        fixed_nominals: Vec<Real>,
        floating_nominals: Vec<Real>,
        fixed_schedule: Schedule,
        fixed_rates: Vec<Rate>,
        fixed_day_count: DayCounter,
        floating_schedule: Schedule,
        index: FloatingLegIndex,
        floating_day_count: DayCounter,
    ) -> Self {
        Self {
            swap_type,
            fixed_nominals,
            floating_nominals,
            fixed_schedule,
            fixed_rates,
            fixed_day_count,
            floating_schedule,
            index,
            coefficients: Coefficients::Single {
                gearing: 1.0,
                spread: 0.0,
            },
            floating_day_count,
            intermediate_capital_exchange: false,
            final_capital_exchange: false,
            payment_convention: None,
            payment_lag: 0,
            payment_calendar: None,
        }
    }

    /// One gearing and spread for every floating coupon.
    #[must_use]
    pub fn with_gearing_and_spread(mut self, gearing: Real, spread: Spread) -> Self {
        self.coefficients = Coefficients::Single { gearing, spread };
        self
    }

    /// A gearing and a spread for each floating coupon.
    #[must_use]
    pub fn with_gearings_and_spreads(mut self, gearings: Vec<Real>, spreads: Vec<Spread>) -> Self {
        self.coefficients = Coefficients::PerCoupon { gearings, spreads };
        self
    }

    /// Exchange the notional differences between coupons.
    #[must_use]
    pub const fn with_intermediate_capital_exchange(mut self, exchange: bool) -> Self {
        self.intermediate_capital_exchange = exchange;
        self
    }

    /// Exchange the final notional at maturity.
    #[must_use]
    pub const fn with_final_capital_exchange(mut self, exchange: bool) -> Self {
        self.final_capital_exchange = exchange;
        self
    }

    /// The payment convention of both legs.
    #[must_use]
    pub const fn with_payment_convention(mut self, convention: BusinessDayConvention) -> Self {
        self.payment_convention = Some(convention);
        self
    }

    /// The payment lag of both legs, in business days.
    #[must_use]
    pub const fn with_payment_lag(mut self, lag: Integer) -> Self {
        self.payment_lag = lag;
        self
    }

    /// The payment calendar of both legs.
    #[must_use]
    pub fn with_payment_calendar(mut self, calendar: Calendar) -> Self {
        self.payment_calendar = Some(calendar);
        self
    }

    /// The terms of `swap` with `index`: its nominal and rate on every
    /// coupon, unit gearing (C++'s converting constructor).
    fn from_fixed_vs_floating(swap: &FixedVsFloatingSwap, index: FloatingLegIndex) -> Result<Self> {
        let nominal = swap.nominal()?;
        let (n_fixed, n_floating) = (swap.fixed_leg().len(), swap.floating_leg().len());
        Ok(Self {
            swap_type: swap.swap_type(),
            fixed_nominals: vec![nominal; n_fixed],
            floating_nominals: vec![nominal; n_floating],
            fixed_schedule: swap.fixed_schedule().clone(),
            fixed_rates: vec![swap.fixed_rate(); n_fixed],
            fixed_day_count: swap.fixed_day_count().clone(),
            floating_schedule: swap.floating_schedule().clone(),
            index,
            coefficients: Coefficients::Single {
                gearing: 1.0,
                spread: swap.spread(),
            },
            floating_day_count: swap.floating_day_count().clone(),
            intermediate_capital_exchange: false,
            final_capital_exchange: false,
            payment_convention: Some(swap.payment_convention()),
            payment_lag: swap.payment_lag(),
            payment_calendar: swap.payment_calendar().cloned(),
        })
    }
}

/// A fixed-vs-floating swap whose nominals, fixed rates, gearings and
/// spreads may change from coupon to coupon, with optional exchanges of
/// the notional (`QuantLib::NonstandardSwap`). A capital exchange is a
/// [`Redemption`] following the coupon it belongs to.
#[derive(Debug, Clone)]
pub struct NonstandardSwap {
    swap: Swap,
    terms: NonstandardSwapTerms,
    /// The fixed nominals and rates and the floating nominals, one per
    /// flow: a redemption repeats its coupon's nominal with a zero rate.
    fixed_nominals: Vec<Real>,
    fixed_rates: Vec<Rate>,
    floating_nominals: Vec<Real>,
    gearings: Vec<Real>,
    spreads: Vec<Spread>,
    payment_convention: BusinessDayConvention,
}

/// The coupons with a redemption of each notional step inserted after the
/// coupon before it (C++'s intermediate capital exchange); returns the leg
/// and the nominals per flow.
fn with_intermediate_exchanges(leg: Leg, nominals: &[Real]) -> Result<(Leg, Vec<Real>, Vec<bool>)> {
    let mut flows = Vec::with_capacity(leg.len());
    let mut flow_nominals = Vec::with_capacity(leg.len());
    let mut redemptions = Vec::with_capacity(leg.len());
    let n = leg.len();
    for (i, cf) in leg.into_iter().enumerate() {
        let date = cf.date();
        flows.push(cf);
        flow_nominals.push(nominals[i]);
        redemptions.push(false);
        if i + 1 < n {
            let capital = nominals[i] - nominals[i + 1];
            if !close(capital, 0.0) {
                flows.push(Arc::new(Redemption::new(capital, date)?) as Arc<dyn CashFlow>);
                flow_nominals.push(nominals[i]);
                redemptions.push(true);
            }
        }
    }
    Ok((flows, flow_nominals, redemptions))
}

/// The gearing and spread of each floating coupon, a zero gearing taken as
/// machine epsilon.
fn coefficients(
    terms: &NonstandardSwapTerms,
    n_floating: usize,
) -> Result<(Vec<Real>, Vec<Spread>)> {
    let (gearings, spreads) = match &terms.coefficients {
        Coefficients::Single { gearing, spread } => {
            (vec![*gearing; n_floating], vec![*spread; n_floating])
        }
        Coefficients::PerCoupon { gearings, spreads } => (gearings.clone(), spreads.clone()),
    };
    ql_require!(
        n_floating == spreads.len(),
        "Floating nominal size ({n_floating}) does not match spread size ({})",
        spreads.len()
    );
    ql_require!(
        n_floating == gearings.len(),
        "Floating nominal size ({n_floating}) does not match gearing size ({})",
        gearings.len()
    );
    // a zero gearing would make the coupon look fixed to some engines
    let gearings = gearings
        .into_iter()
        .map(|g| if close(g, 0.0) { QL_EPSILON } else { g })
        .collect();
    Ok((gearings, spreads))
}

/// The fixed coupons, paid on the payment calendar or the schedule's.
fn fixed_leg(
    terms: &NonstandardSwapTerms,
    payment_convention: BusinessDayConvention,
) -> Result<Leg> {
    FixedRateLeg::new(terms.fixed_schedule.clone())
        .with_notionals(terms.fixed_nominals.clone())
        .with_coupon_rates(
            &terms.fixed_rates,
            terms.fixed_day_count.clone(),
            Compounding::Simple,
            Frequency::Annual,
        )?
        .with_payment_adjustment(payment_convention)
        .with_payment_lag(terms.payment_lag)
        .with_payment_calendar(
            terms
                .payment_calendar
                .clone()
                .unwrap_or_else(|| terms.fixed_schedule.calendar().clone()),
        )
        .build()
}

/// The Ibor or overnight coupons.
fn floating_leg(
    terms: &NonstandardSwapTerms,
    payment_convention: BusinessDayConvention,
    gearings: &[Real],
    spreads: &[Spread],
) -> Result<Leg> {
    let calendar = terms
        .payment_calendar
        .clone()
        .unwrap_or_else(|| terms.floating_schedule.calendar().clone());
    let spec = FloatingLegSpec {
        payment_day_counter: Some(terms.floating_day_count.clone()),
        payment_convention: Some(payment_convention),
        payment_lag: terms.payment_lag,
        payment_calendar: Some(calendar),
        ..FloatingLegSpec::new(
            terms.floating_nominals.clone(),
            gearings.to_vec(),
            spreads.to_vec(),
        )
    };
    terms.index.leg(&terms.floating_schedule, spec)
}

impl NonstandardSwap {
    /// The swap with the given terms.
    ///
    /// # Errors
    /// Returns an error if the per-coupon vectors do not have one entry per
    /// schedule period, or if a leg cannot be built.
    pub fn new(terms: NonstandardSwapTerms) -> Result<Self> {
        let n_fixed = terms.fixed_schedule.len().saturating_sub(1);
        let n_floating = terms.floating_schedule.len().saturating_sub(1);
        ql_require!(
            terms.fixed_nominals.len() == terms.fixed_rates.len(),
            "Fixed nominal size ({}) does not match fixed rate size ({})",
            terms.fixed_nominals.len(),
            terms.fixed_rates.len()
        );
        ql_require!(
            terms.fixed_nominals.len() == n_fixed,
            "Fixed nominal size ({}) does not match schedule size ({}) - 1",
            terms.fixed_nominals.len(),
            terms.fixed_schedule.len()
        );
        ql_require!(
            terms.floating_nominals.len() == n_floating,
            "Floating nominal size ({}) does not match schedule size ({}) - 1",
            terms.floating_nominals.len(),
            terms.floating_schedule.len()
        );
        let (gearings, spreads) = coefficients(&terms, n_floating)?;
        let payment_convention = terms
            .payment_convention
            .unwrap_or_else(|| terms.floating_schedule.business_day_convention());
        let fixed_leg = fixed_leg(&terms, payment_convention)?;
        let floating_leg = floating_leg(&terms, payment_convention, &gearings, &spreads)?;

        let mut fixed_nominals = terms.fixed_nominals.clone();
        let mut fixed_rates = terms.fixed_rates.clone();
        let mut floating_nominals = terms.floating_nominals.clone();
        let (mut fixed_leg, mut floating_leg) = (fixed_leg, floating_leg);
        if terms.intermediate_capital_exchange {
            let (leg, nominals, redemptions) =
                with_intermediate_exchanges(fixed_leg, &fixed_nominals)?;
            let mut rates = terms.fixed_rates.iter();
            fixed_rates = redemptions
                .iter()
                .map(|&r| {
                    if r {
                        0.0
                    } else {
                        *rates.next().unwrap_or(&0.0)
                    }
                })
                .collect();
            (fixed_leg, fixed_nominals) = (leg, nominals);
            let (leg, nominals, _) = with_intermediate_exchanges(floating_leg, &floating_nominals)?;
            (floating_leg, floating_nominals) = (leg, nominals);
        }
        if terms.final_capital_exchange {
            let last = |leg: &Leg| {
                leg.last()
                    .map(|cf| cf.date())
                    .ok_or_else(|| QlError::InvalidArgument("empty leg".into()))
            };
            let (fixed_last, floating_last) = (last(&fixed_leg)?, last(&floating_leg)?);
            let fixed_nominal = *fixed_nominals.last().unwrap_or(&0.0);
            fixed_leg.push(Arc::new(Redemption::new(fixed_nominal, fixed_last)?));
            fixed_nominals.push(fixed_nominal);
            fixed_rates.push(0.0);
            let floating_nominal = *floating_nominals.last().unwrap_or(&0.0);
            floating_leg.push(Arc::new(Redemption::new(floating_nominal, floating_last)?));
            floating_nominals.push(floating_nominal);
        }

        let pays_fixed = terms.swap_type == SwapType::Payer;
        Ok(Self {
            swap: Swap::from_legs(vec![fixed_leg, floating_leg], &[pays_fixed, !pays_fixed])?,
            terms,
            fixed_nominals,
            fixed_rates,
            floating_nominals,
            gearings,
            spreads,
            payment_convention,
        })
    }

    /// The nonstandard form of a vanilla swap.
    ///
    /// # Errors
    /// Returns an error if the swap's nominal varies or a leg cannot be
    /// built.
    pub fn from_vanilla(swap: &VanillaSwap) -> Result<Self> {
        Self::new(NonstandardSwapTerms::from_fixed_vs_floating(
            swap.fixed_vs_floating(),
            FloatingLegIndex::Ibor(Arc::clone(swap.ibor_index())),
        )?)
    }

    /// The nonstandard form of an overnight-indexed swap, keeping how its
    /// coupons observe the overnight rates.
    ///
    /// # Errors
    /// Returns an error if the swap's nominal varies or a leg cannot be
    /// built.
    pub fn from_overnight_indexed(swap: &OvernightIndexedSwap) -> Result<Self> {
        let terms = swap.terms();
        let conventions = OvernightConventions {
            telescopic_value_dates: terms.telescopic_value_dates,
            averaging_method: terms.averaging_method,
            lookback_days: terms.lookback_days,
            lockout_days: terms.lockout_days,
            apply_observation_shift: terms.apply_observation_shift,
            compound_spread_daily: false,
            evaluation_date: terms.evaluation_date,
        };
        Self::new(NonstandardSwapTerms::from_fixed_vs_floating(
            swap.fixed_vs_floating(),
            FloatingLegIndex::Overnight(Arc::clone(&terms.overnight_index), conventions),
        )?)
    }

    /// The nonstandard form of a multiple-resets swap. As in C++, its
    /// floating coupons become plain Ibor coupons on the coupon schedule.
    ///
    /// # Errors
    /// Returns an error if a leg cannot be built.
    pub fn from_multiple_resets(swap: &MultipleResetsSwap) -> Result<Self> {
        Self::new(NonstandardSwapTerms::from_fixed_vs_floating(
            swap.fixed_vs_floating(),
            FloatingLegIndex::Ibor(Arc::clone(&swap.terms().ibor_index)),
        )?)
    }

    /// The underlying two-leg swap.
    pub const fn swap(&self) -> &Swap {
        &self.swap
    }

    /// The terms.
    pub const fn terms(&self) -> &NonstandardSwapTerms {
        &self.terms
    }

    /// Payer or receiver of the fixed leg.
    pub const fn swap_type(&self) -> SwapType {
        self.terms.swap_type
    }

    /// The fixed nominals, one per fixed flow.
    pub fn fixed_nominals(&self) -> &[Real] {
        &self.fixed_nominals
    }

    /// The floating nominals, one per floating flow.
    pub fn floating_nominals(&self) -> &[Real] {
        &self.floating_nominals
    }

    /// The fixed rates, one per fixed flow (zero on redemptions).
    pub fn fixed_rates(&self) -> &[Rate] {
        &self.fixed_rates
    }

    /// The fixed schedule.
    pub const fn fixed_schedule(&self) -> &Schedule {
        &self.terms.fixed_schedule
    }

    /// The fixed day counter.
    pub const fn fixed_day_count(&self) -> &DayCounter {
        &self.terms.fixed_day_count
    }

    /// The floating schedule.
    pub const fn floating_schedule(&self) -> &Schedule {
        &self.terms.floating_schedule
    }

    /// The floating leg's index.
    pub const fn index(&self) -> &FloatingLegIndex {
        &self.terms.index
    }

    /// The floating day counter.
    pub const fn floating_day_count(&self) -> &DayCounter {
        &self.terms.floating_day_count
    }

    /// The spread, when one applies to every coupon.
    ///
    /// # Errors
    /// Returns an error if the spreads were given per coupon.
    pub fn spread(&self) -> Result<Spread> {
        match self.terms.coefficients {
            Coefficients::Single { spread, .. } => Ok(spread),
            Coefficients::PerCoupon { .. } => Err(QlError::InvalidArgument(
                "spread is a vector, use spreads inspector instead".into(),
            )),
        }
    }

    /// The gearing, when one applies to every coupon.
    ///
    /// # Errors
    /// Returns an error if the gearings were given per coupon.
    pub fn gearing(&self) -> Result<Real> {
        match self.terms.coefficients {
            Coefficients::Single { gearing, .. } => Ok(gearing),
            Coefficients::PerCoupon { .. } => Err(QlError::InvalidArgument(
                "gearing is a vector, use gearings inspector instead".into(),
            )),
        }
    }

    /// The spread of each floating coupon.
    pub fn spreads(&self) -> &[Spread] {
        &self.spreads
    }

    /// The gearing of each floating coupon (a zero gearing is stored as
    /// machine epsilon, as in C++).
    pub fn gearings(&self) -> &[Real] {
        &self.gearings
    }

    /// The payment convention of both legs.
    pub const fn payment_convention(&self) -> BusinessDayConvention {
        self.payment_convention
    }

    /// The payment lag in business days.
    pub const fn payment_lag(&self) -> Integer {
        self.terms.payment_lag
    }

    /// The payment calendar, if one was given; otherwise each leg pays on
    /// its schedule's calendar.
    pub const fn payment_calendar(&self) -> Option<&Calendar> {
        self.terms.payment_calendar.as_ref()
    }

    /// The fixed leg, redemptions included.
    pub fn fixed_leg(&self) -> &Leg {
        &self.swap.legs()[0]
    }

    /// The floating leg, redemptions included.
    pub fn floating_leg(&self) -> &Leg {
        &self.swap.legs()[1]
    }

    /// What C++ hands its engines (`NonstandardSwap::arguments`): each
    /// flow's dates and amount, a redemption taking its coupon's start and
    /// fixing dates.
    ///
    /// # Errors
    /// Returns an error if a redemption has no coupon paid on its date or a
    /// fixed amount cannot be computed.
    pub fn arguments(&self, evaluation_date: Date) -> Result<NonstandardSwapArguments> {
        let n = self.fixed_leg().len();
        let mut fixed = FlowArguments::with_capacity(n);
        for cf in self.fixed_leg() {
            if let Some(coupon) = cf.as_coupon() {
                fixed.push(
                    coupon.accrual_start_date(),
                    cf.date(),
                    Some(cf.amount(evaluation_date)?),
                    false,
                );
            } else {
                let j = fixed.coupon_paid_on(cf.date())?;
                fixed.push(
                    fixed.reset_dates[j],
                    cf.date(),
                    Some(cf.amount(evaluation_date)?),
                    true,
                );
            }
        }
        let n = self.floating_leg().len();
        let mut floating = FlowArguments::with_capacity(n);
        let mut fixing_dates = Vec::with_capacity(n);
        let mut accrual_times = Vec::with_capacity(n);
        let mut spreads = Vec::with_capacity(n);
        let mut gearings = Vec::with_capacity(n);
        for cf in self.floating_leg() {
            if let Some(coupon) = cf.as_floating_coupon() {
                floating.push(
                    coupon.accrual_start_date(),
                    cf.date(),
                    cf.amount(evaluation_date).ok(),
                    false,
                );
                fixing_dates.push(coupon.fixing_date()?);
                accrual_times.push(coupon.accrual_period());
                spreads.push(coupon.spread());
                gearings.push(coupon.gearing());
            } else {
                let j = floating.coupon_paid_on(cf.date())?;
                floating.push(
                    floating.reset_dates[j],
                    cf.date(),
                    Some(cf.amount(evaluation_date)?),
                    true,
                );
                fixing_dates.push(fixing_dates[j]);
                accrual_times.push(0.0);
                spreads.push(0.0);
                gearings.push(1.0);
            }
        }
        Ok(NonstandardSwapArguments {
            swap_type: self.swap_type(),
            fixed_nominals: self.fixed_nominals.clone(),
            floating_nominals: self.floating_nominals.clone(),
            fixed_rates: self.fixed_rates.clone(),
            fixed_reset_dates: fixed.reset_dates,
            fixed_pay_dates: fixed.pay_dates,
            fixed_coupons: fixed
                .amounts
                .into_iter()
                .map(Option::unwrap_or_default)
                .collect(),
            fixed_is_redemption_flow: fixed.is_redemption,
            floating_reset_dates: floating.reset_dates,
            floating_fixing_dates: fixing_dates,
            floating_pay_dates: floating.pay_dates,
            floating_accrual_times: accrual_times,
            floating_spreads: spreads,
            floating_gearings: gearings,
            floating_coupons: floating.amounts,
            floating_is_redemption_flow: floating.is_redemption,
            index: self.terms.index.clone(),
        })
    }
}

/// The dates and amounts of one leg's flows, as they are collected.
struct FlowArguments {
    reset_dates: Vec<Date>,
    pay_dates: Vec<Date>,
    amounts: Vec<Option<Real>>,
    is_redemption: Vec<bool>,
}

impl FlowArguments {
    fn with_capacity(n: usize) -> Self {
        Self {
            reset_dates: Vec::with_capacity(n),
            pay_dates: Vec::with_capacity(n),
            amounts: Vec::with_capacity(n),
            is_redemption: Vec::with_capacity(n),
        }
    }

    fn push(&mut self, reset: Date, pay: Date, amount: Option<Real>, redemption: bool) {
        self.reset_dates.push(reset);
        self.pay_dates.push(pay);
        self.amounts.push(amount);
        self.is_redemption.push(redemption);
    }

    /// The first flow paid on `date`.
    fn coupon_paid_on(&self, date: Date) -> Result<usize> {
        self.pay_dates
            .iter()
            .position(|&d| d == date)
            .ok_or_else(|| {
                QlError::InvalidArgument(format!(
                    "nominal redemption on {date}has no corresponding coupon"
                ))
            })
    }
}

/// A [`NonstandardSwap`]'s flows as its engines see them
/// (`QuantLib::NonstandardSwap::arguments`), one entry per flow.
#[derive(Debug, Clone)]
pub struct NonstandardSwapArguments {
    /// Payer or receiver of the fixed leg.
    pub swap_type: SwapType,
    /// The fixed nominals.
    pub fixed_nominals: Vec<Real>,
    /// The floating nominals.
    pub floating_nominals: Vec<Real>,
    /// The fixed rates (zero on redemptions).
    pub fixed_rates: Vec<Rate>,
    /// The fixed accrual starts (a redemption's coupon's).
    pub fixed_reset_dates: Vec<Date>,
    /// The fixed payment dates.
    pub fixed_pay_dates: Vec<Date>,
    /// The fixed amounts.
    pub fixed_coupons: Vec<Real>,
    /// Which fixed flows are redemptions.
    pub fixed_is_redemption_flow: Vec<bool>,
    /// The floating accrual starts (a redemption's coupon's).
    pub floating_reset_dates: Vec<Date>,
    /// The floating fixing dates (a redemption's coupon's).
    pub floating_fixing_dates: Vec<Date>,
    /// The floating payment dates.
    pub floating_pay_dates: Vec<Date>,
    /// The floating accrual periods (zero on redemptions).
    pub floating_accrual_times: Vec<Time>,
    /// The floating spreads (zero on redemptions).
    pub floating_spreads: Vec<Spread>,
    /// The floating gearings (one on redemptions).
    pub floating_gearings: Vec<Real>,
    /// The floating amounts, where they can be computed (C++'s `Null`
    /// otherwise).
    pub floating_coupons: Vec<Option<Real>>,
    /// Which floating flows are redemptions.
    pub floating_is_redemption_flow: Vec<bool>,
    /// The floating leg's index.
    pub index: FloatingLegIndex,
}

impl AsRef<Swap> for NonstandardSwap {
    fn as_ref(&self) -> &Swap {
        &self.swap
    }
}

impl Instrument for NonstandardSwap {
    fn is_expired(&self, evaluation_date: Date) -> Result<bool> {
        self.swap.is_expired(evaluation_date)
    }
}
