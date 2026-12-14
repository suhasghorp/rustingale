//! Zero-coupon inflation-indexed swap
//! (`ql/instruments/zerocouponinflationswap.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_cashflows::{CashFlow, Leg, SimpleCashFlow, ZeroInflationCashFlow};
use rustingale_core::{QlError, Rate, Real, Result, ql_require};
use rustingale_indexes::{CpiInterpolationType, InflationIndex, ZeroInflationIndex};
use rustingale_time::{BusinessDayConvention, Calendar, Date, DayCounter, Period};

use crate::{Instrument, Swap, SwapResults, SwapType};

/// Basis point.
const BASIS_POINT: Real = 1.0e-4;

/// The terms of a [`ZeroCouponInflationSwap`] (C++'s constructor
/// arguments).
#[derive(Debug, Clone)]
pub struct ZeroCouponInflationSwapTerms {
    /// Payer or receiver of the inflation leg.
    pub swap_type: SwapType,
    /// The nominal.
    pub nominal: Real,
    /// The contract's start date.
    pub start_date: Date,
    /// The maturity, before adjustment.
    pub maturity: Date,
    /// The fixed leg's payment calendar.
    pub fix_calendar: Calendar,
    /// The fixed leg's payment convention.
    pub fix_convention: BusinessDayConvention,
    /// The day counter compounding the fixed rate.
    pub day_counter: DayCounter,
    /// The fixed rate, compounded annually.
    pub fixed_rate: Rate,
    /// The inflation index.
    pub index: Arc<ZeroInflationIndex>,
    /// The observation lag.
    pub observation_lag: Period,
    /// How the index is observed.
    pub observation_interpolation: CpiInterpolationType,
    /// Whether the inflation observation dates are adjusted (recorded
    /// only, as in C++).
    pub adjust_inflation_observation_dates: bool,
    /// The inflation leg's payment calendar; `None` takes the fixed leg's.
    pub inflation_calendar: Option<Calendar>,
    /// The inflation leg's payment convention; `None` takes the fixed leg's.
    pub inflation_convention: Option<BusinessDayConvention>,
}

impl ZeroCouponInflationSwapTerms {
    /// The terms with C++'s defaults: no adjusted observation dates, the
    /// fixed leg's calendar and convention for the inflation leg.
    #[expect(
        clippy::too_many_arguments,
        reason = "C++'s required constructor arguments"
    )]
    pub const fn new(
        swap_type: SwapType,
        nominal: Real,
        start_date: Date,
        maturity: Date,
        fix_calendar: Calendar,
        fix_convention: BusinessDayConvention,
        day_counter: DayCounter,
        fixed_rate: Rate,
        index: Arc<ZeroInflationIndex>,
        observation_lag: Period,
        observation_interpolation: CpiInterpolationType,
    ) -> Self {
        Self {
            swap_type,
            nominal,
            start_date,
            maturity,
            fix_calendar,
            fix_convention,
            day_counter,
            fixed_rate,
            index,
            observation_lag,
            observation_interpolation,
            adjust_inflation_observation_dates: false,
            inflation_calendar: None,
            inflation_convention: None,
        }
    }
}

/// A zero-coupon inflation-indexed swap (`QuantLib::ZeroCouponInflationSwap`):
/// at maturity, `N ((1+K)^T - 1)` against `N (I(T)/I(0) - 1)`, the index
/// observed with the given lag.
///
/// Leg 0 is the fixed leg, leg 1 the inflation leg; a payer pays the
/// inflation leg.
#[derive(Debug, Clone)]
pub struct ZeroCouponInflationSwap {
    swap: Swap,
    terms: ZeroCouponInflationSwapTerms,
    base_date: Date,
    observation_date: Date,
}

impl ZeroCouponInflationSwap {
    /// The swap on `terms`.
    ///
    /// # Errors
    /// Returns an error if the observation lag is shorter than the index's
    /// availability lag (plus one index period when interpolating), or a
    /// date is out of range.
    pub fn new(terms: ZeroCouponInflationSwapTerms) -> Result<Self> {
        let index = &terms.index;
        let lag = terms.observation_lag;
        let availability = index.availability_lag();
        if terms.observation_interpolation == CpiInterpolationType::Linear {
            let shift = Period::from_frequency(index.frequency())?;
            ql_require!(
                lag.checked_sub(shift)? >= availability,
                "inconsistency between swap observation lag {lag}, interpolated index period \
                 {shift} and index availability {availability}: need (obsLag-index period) >= \
                 availLag"
            );
        } else {
            ql_require!(
                availability <= lag,
                "index tries to observe inflation fixings that do not yet exist:  availability \
                 lag {availability} versus obs lag = {lag}"
            );
        }
        let inflation_calendar = terms
            .inflation_calendar
            .clone()
            .unwrap_or_else(|| terms.fix_calendar.clone());
        let inflation_convention = terms.inflation_convention.unwrap_or(terms.fix_convention);
        let inflation_pay_date = inflation_calendar.adjust(terms.maturity, inflation_convention);
        let fixed_pay_date = terms
            .fix_calendar
            .adjust(terms.maturity, terms.fix_convention);

        let inflation_flow = ZeroInflationCashFlow::new(
            terms.nominal,
            Arc::clone(index),
            terms.observation_interpolation,
            terms.start_date,
            terms.maturity,
            lag,
            inflation_pay_date,
            true,
        );
        let base_date = inflation_flow.base_date()?;
        let observation_date = inflation_flow.fixing_date()?;
        let t = terms
            .day_counter
            .year_fraction(terms.start_date, terms.maturity);
        let fixed_amount = terms.nominal * ((1.0 + terms.fixed_rate).powf(t) - 1.0);
        let fixed_flow: Arc<dyn CashFlow> =
            Arc::new(SimpleCashFlow::new(fixed_amount, fixed_pay_date)?);
        let inflation_flow: Arc<dyn CashFlow> = Arc::new(inflation_flow);

        let swap = Swap::from_legs(
            vec![vec![fixed_flow], vec![inflation_flow]],
            &[
                terms.swap_type == SwapType::Receiver,
                terms.swap_type == SwapType::Payer,
            ],
        )?;
        Ok(Self {
            swap,
            terms,
            base_date,
            observation_date,
        })
    }

    /// The swap's terms.
    pub const fn terms(&self) -> &ZeroCouponInflationSwapTerms {
        &self.terms
    }

    /// Payer or receiver of the inflation leg.
    pub const fn swap_type(&self) -> SwapType {
        self.terms.swap_type
    }

    /// The nominal.
    pub const fn nominal(&self) -> Real {
        self.terms.nominal
    }

    /// The start date.
    pub const fn start_date(&self) -> Date {
        self.terms.start_date
    }

    /// The maturity, before adjustment.
    pub const fn maturity_date(&self) -> Date {
        self.terms.maturity
    }

    /// The fixed rate.
    pub const fn fixed_rate(&self) -> Rate {
        self.terms.fixed_rate
    }

    /// The inflation index.
    pub const fn inflation_index(&self) -> &Arc<ZeroInflationIndex> {
        &self.terms.index
    }

    /// The observation lag.
    pub const fn observation_lag(&self) -> Period {
        self.terms.observation_lag
    }

    /// The day counter.
    pub const fn day_counter(&self) -> &DayCounter {
        &self.terms.day_counter
    }

    /// The base date: the start less the observation lag.
    pub const fn base_date(&self) -> Date {
        self.base_date
    }

    /// The observation date: the maturity less the observation lag.
    pub const fn observation_date(&self) -> Date {
        self.observation_date
    }

    /// The fixed leg.
    pub fn fixed_leg(&self) -> &Leg {
        &self.swap.legs()[0]
    }

    /// The inflation leg.
    pub fn inflation_leg(&self) -> &Leg {
        &self.swap.legs()[1]
    }

    /// The inflation cash flow.
    ///
    /// # Errors
    /// Never, in practice: the inflation leg is a single
    /// [`ZeroInflationCashFlow`].
    pub fn inflation_cash_flow(&self) -> Result<&ZeroInflationCashFlow> {
        self.inflation_leg()
            .first()
            .and_then(|cf| cf.as_any().downcast_ref::<ZeroInflationCashFlow>())
            .ok_or_else(|| {
                QlError::InvalidOperation(
                    "failed to downcast to IndexedCashFlow in ::fairRate()".into(),
                )
            })
    }

    /// The fixed rate making the swap worth zero: the inflation growth,
    /// annualized (it needs no discounting).
    ///
    /// # Errors
    /// Returns an error if the index cannot be fixed or forecast.
    pub fn fair_rate(&self, evaluation_date: Date) -> Result<Rate> {
        let flow = self.inflation_cash_flow()?;
        let growth = flow.amount(evaluation_date)? / flow.notional() + 1.0;
        let t = self
            .terms
            .day_counter
            .year_fraction(self.terms.start_date, self.terms.maturity);
        Ok(growth.powf(1.0 / t) - 1.0)
    }

    /// The fixed leg's value in `results`.
    ///
    /// # Errors
    /// Returns an error if the results have no legs.
    pub fn fixed_leg_npv(results: &SwapResults) -> Result<Real> {
        results.leg_npv(0)
    }

    /// The inflation leg's value in `results`.
    ///
    /// # Errors
    /// Returns an error if the results have no legs.
    pub fn inflation_leg_npv(results: &SwapResults) -> Result<Real> {
        results.leg_npv(1)
    }

    /// The change in the fixed leg's value for a basis point on the fixed
    /// rate, from `results` (the fixed leg is a single flow, so the engine's
    /// BPS does not cover it).
    ///
    /// # Errors
    /// Returns an error if the results hold no discount to the fixed leg's
    /// end.
    pub fn fixed_leg_bps(&self, results: &SwapResults) -> Result<Real> {
        let end_discount = results
            .end_discounts
            .first()
            .copied()
            .flatten()
            .ok_or_else(|| {
                QlError::InvalidOperation(
                    "cannot calculate fixedLegBPS because end discount is not populated".into(),
                )
            })?;
        let df = self.swap.payer_signs()[0] * end_discount;
        let t = self
            .terms
            .day_counter
            .year_fraction(self.terms.start_date, self.terms.maturity);
        let k = self.terms.fixed_rate;
        Ok(df * self.terms.nominal * ((1.0 + k + BASIS_POINT).powf(t) - (1.0 + k).powf(t)))
    }
}

impl AsRef<Swap> for ZeroCouponInflationSwap {
    fn as_ref(&self) -> &Swap {
        &self.swap
    }
}

impl Instrument for ZeroCouponInflationSwap {
    fn is_expired(&self, evaluation_date: Date) -> Result<bool> {
        self.swap.is_expired(evaluation_date)
    }
}
