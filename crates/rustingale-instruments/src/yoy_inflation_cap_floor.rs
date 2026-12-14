//! Year-on-year inflation caps, floors and collars
//! (`ql/instruments/inflationcapfloor.{hpp,cpp}`).

use rustingale_cashflows::{
    CappedFlooredYoYInflationCoupon, CashFlow, CashFlows, InflationCoupon, Leg, YoYInflationCoupon,
};
use rustingale_core::{QlError, Rate, Real, Result, Size, Spread, Time, ql_require};
use rustingale_termstructures::YieldTermStructure;
use rustingale_time::Date;

use crate::cap_floor::CapFloorType;
use crate::instrument::Instrument;

/// A cap, floor or collar on the coupons of a year-on-year inflation leg
/// (`QuantLib::YoYInflationCapFloor`, with `YoYInflationCap`,
/// `YoYInflationFloor` and `YoYInflationCollar` as [`Self::cap`],
/// [`Self::floor`] and [`Self::collar`]).
///
/// Unlike nominal caps, which fix in advance, YoY coupons fix in arrears,
/// so the first optionlet counts and cap minus floor is the swap.
#[derive(Clone)]
pub struct YoYInflationCapFloor {
    kind: CapFloorType,
    yoy_leg: Leg,
    cap_rates: Vec<Rate>,
    floor_rates: Vec<Rate>,
}

impl std::fmt::Debug for YoYInflationCapFloor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("YoYInflationCapFloor")
            .field("kind", &self.kind)
            .field("coupons", &self.yoy_leg.len())
            .field("cap_rates", &self.cap_rates)
            .field("floor_rates", &self.floor_rates)
            .finish()
    }
}

/// The data of one YoY optionlet as an engine needs it (C++'s
/// `YoYInflationCapFloor::arguments`, one entry per coupon).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct YoYOptionlet {
    /// Accrual start date.
    pub start_date: Date,
    /// Fixing date.
    pub fixing_date: Date,
    /// Payment date.
    pub pay_date: Date,
    /// Accrual period.
    pub accrual_time: Time,
    /// Coupon nominal.
    pub nominal: Real,
    /// Coupon gearing.
    pub gearing: Real,
    /// Coupon spread.
    pub spread: Spread,
    /// The cap strike on the index fixing, `(cap - spread) / gearing`, for
    /// a cap or collar.
    pub cap_rate: Option<Rate>,
    /// The floor strike on the index fixing, for a floor or collar.
    pub floor_rate: Option<Rate>,
}

/// Extends `rates` to `n` entries by repeating the last one.
fn extended(mut rates: Vec<Rate>, n: Size) -> Vec<Rate> {
    if let Some(&last) = rates.last() {
        rates.resize(n.max(rates.len()), last);
    }
    rates
}

/// The coupon as a YoY coupon, with its gearing and spread (C++'s
/// `dynamic_pointer_cast<YoYInflationCoupon>`, which also takes capped and
/// floored ones).
fn yoy_coupon(cf: &dyn CashFlow) -> Option<(&dyn InflationCoupon, Real, Spread)> {
    let any = cf.as_any();
    if let Some(c) = any.downcast_ref::<YoYInflationCoupon>() {
        return Some((c, c.gearing(), c.spread()));
    }
    any.downcast_ref::<CappedFlooredYoYInflationCoupon>()
        .map(|c| (c as &dyn InflationCoupon, c.gearing(), c.spread()))
}

impl YoYInflationCapFloor {
    /// A cap, floor or collar with the given cap and floor rates (the last
    /// of each repeating over the remaining coupons).
    ///
    /// # Errors
    /// Returns "no cap rates given" or "no floor rates given" when the
    /// type needs them.
    pub fn new(
        cap_floor_type: CapFloorType,
        yoy_leg: Leg,
        cap_rates: Vec<Rate>,
        floor_rates: Vec<Rate>,
    ) -> Result<Self> {
        let n = yoy_leg.len();
        let has_cap = matches!(cap_floor_type, CapFloorType::Cap | CapFloorType::Collar);
        let has_floor = matches!(cap_floor_type, CapFloorType::Floor | CapFloorType::Collar);
        ql_require!(!has_cap || !cap_rates.is_empty(), "no cap rates given");
        ql_require!(
            !has_floor || !floor_rates.is_empty(),
            "no floor rates given"
        );
        Ok(Self {
            kind: cap_floor_type,
            cap_rates: if has_cap {
                extended(cap_rates, n)
            } else {
                Vec::new()
            },
            floor_rates: if has_floor {
                extended(floor_rates, n)
            } else {
                Vec::new()
            },
            yoy_leg,
        })
    }

    /// A cap at `strikes` (`QuantLib::YoYInflationCap`).
    ///
    /// # Errors
    /// Returns "no strikes given" without strikes.
    pub fn cap(yoy_leg: Leg, strikes: Vec<Rate>) -> Result<Self> {
        ql_require!(!strikes.is_empty(), "no strikes given");
        Self::new(CapFloorType::Cap, yoy_leg, strikes, Vec::new())
    }

    /// A floor at `strikes` (`QuantLib::YoYInflationFloor`).
    ///
    /// # Errors
    /// Returns "no strikes given" without strikes.
    pub fn floor(yoy_leg: Leg, strikes: Vec<Rate>) -> Result<Self> {
        ql_require!(!strikes.is_empty(), "no strikes given");
        Self::new(CapFloorType::Floor, yoy_leg, Vec::new(), strikes)
    }

    /// A collar, long a cap at `cap_rates` and short a floor at
    /// `floor_rates` (`QuantLib::YoYInflationCollar`).
    ///
    /// # Errors
    /// Returns an error if either set of rates is empty.
    pub fn collar(yoy_leg: Leg, cap_rates: Vec<Rate>, floor_rates: Vec<Rate>) -> Result<Self> {
        Self::new(CapFloorType::Collar, yoy_leg, cap_rates, floor_rates)
    }

    /// The type: cap, floor or collar.
    pub const fn cap_floor_type(&self) -> CapFloorType {
        self.kind
    }

    /// The cap rates, one per coupon (empty for a floor).
    pub fn cap_rates(&self) -> &[Rate] {
        &self.cap_rates
    }

    /// The floor rates, one per coupon (empty for a cap).
    pub fn floor_rates(&self) -> &[Rate] {
        &self.floor_rates
    }

    /// The underlying YoY leg.
    pub const fn yoy_leg(&self) -> &Leg {
        &self.yoy_leg
    }

    /// The first accrual start date.
    pub fn start_date(&self) -> Option<Date> {
        CashFlows::start_date(&self.yoy_leg)
    }

    /// The last payment or accrual end date.
    pub fn maturity_date(&self) -> Option<Date> {
        CashFlows::maturity_date(&self.yoy_leg)
    }

    /// The last coupon, if it is a YoY coupon (`lastYoYInflationCoupon`).
    pub fn last_yoy_inflation_coupon(&self) -> Option<&dyn InflationCoupon> {
        self.yoy_leg
            .last()
            .and_then(|cf| yoy_coupon(cf.as_ref()))
            .map(|(c, _, _)| c)
    }

    /// The `i`-th optionlet alone, as a cap, floor or collar on that coupon.
    ///
    /// # Errors
    /// Returns an error if there is no `i`-th coupon.
    pub fn optionlet(&self, i: Size) -> Result<Self> {
        let n = self.yoy_leg.len();
        ql_require!(i < n, "{} optionlet does not exist, only {n}", i + 1);
        let pick = |rates: &[Rate]| rates.get(i).map(|&r| vec![r]).unwrap_or_default();
        Self::new(
            self.kind,
            vec![self.yoy_leg[i].clone()],
            pick(&self.cap_rates),
            pick(&self.floor_rates),
        )
    }

    /// The optionlets' data (C++'s `setupArguments`), with the strikes
    /// translated onto the index fixing.
    ///
    /// # Errors
    /// Returns "non-YoYInflationCoupon given" for any other cash flow, or
    /// an error if a fixing date cannot be computed.
    pub fn optionlets(&self) -> Result<Vec<YoYOptionlet>> {
        let has_cap = matches!(self.kind, CapFloorType::Cap | CapFloorType::Collar);
        let has_floor = matches!(self.kind, CapFloorType::Floor | CapFloorType::Collar);
        self.yoy_leg
            .iter()
            .enumerate()
            .map(|(i, cf)| {
                let (coupon, gearing, spread) = yoy_coupon(cf.as_ref()).ok_or_else(|| {
                    QlError::InvalidArgument("non-YoYInflationCoupon given".into())
                })?;
                let strike = |rates: &[Rate]| (rates[i] - spread) / gearing;
                Ok(YoYOptionlet {
                    start_date: coupon.accrual_start_date(),
                    fixing_date: coupon.fixing_date()?,
                    pay_date: coupon.date(),
                    accrual_time: coupon.accrual_period(),
                    nominal: coupon.nominal(),
                    gearing,
                    spread,
                    cap_rate: has_cap.then(|| strike(&self.cap_rates)),
                    floor_rate: has_floor.then(|| strike(&self.floor_rates)),
                })
            })
            .collect()
    }

    /// The rate making the leg worth its value at par, on
    /// `discount_curve` from its reference date (`atmRate`).
    ///
    /// # Errors
    /// See [`CashFlows::atm_rate`].
    pub fn atm_rate(
        &self,
        discount_curve: &dyn YieldTermStructure,
        evaluation_date: Date,
    ) -> Result<Rate> {
        let settlement = discount_curve.reference_date();
        CashFlows::atm_rate(
            &self.yoy_leg,
            discount_curve,
            false,
            Some(settlement),
            None,
            evaluation_date,
            None,
        )
    }
}

impl Instrument for YoYInflationCapFloor {
    /// Expired once every coupon has been paid.
    fn is_expired(&self, evaluation_date: Date) -> Result<bool> {
        Ok(self
            .yoy_leg
            .iter()
            .all(|cf| cf.has_occurred(evaluation_date, None, None)))
    }
}

/// The values of a [`YoYInflationCapFloor`] (C++'s value and additional
/// results).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct YoYInflationCapFloorResults {
    /// The value.
    pub value: Real,
    /// Each optionlet's value, zero once paid (`optionletsPrice`).
    pub optionlets_price: Vec<Real>,
    /// Each optionlet's forward YoY rate, zero once paid
    /// (`optionletsAtmForward`).
    pub optionlets_atm_forward: Vec<Rate>,
    /// Each optionlet's standard deviation, but for a collar
    /// (`optionletsStdDev`).
    pub optionlets_std_dev: Option<Vec<Real>>,
}
