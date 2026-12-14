//! Caps, floors and collars (`ql/instruments/capfloor.{hpp,cpp}`).

use rustingale_cashflows::{CashFlows, FloatingRateCoupon, Leg};
use rustingale_core::{QlError, Rate, Real, Result, Size, Spread, Time, ql_require};
use rustingale_termstructures::YieldTermStructure;
use rustingale_time::Date;

use crate::instrument::Instrument;

/// The kind of a [`CapFloor`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CapFloorType {
    /// A cap: long a caplet on each coupon.
    Cap,
    /// A floor: long a floorlet on each coupon.
    Floor,
    /// A collar: long a cap and short a floor.
    Collar,
}

impl std::fmt::Display for CapFloorType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Cap => "Cap",
            Self::Floor => "Floor",
            Self::Collar => "Collar",
        })
    }
}

/// A cap, floor or collar on the coupons of a floating leg
/// (`QuantLib::CapFloor`).
#[derive(Clone)]
pub struct CapFloor {
    kind: CapFloorType,
    floating_leg: Leg,
    cap_rates: Vec<Rate>,
    floor_rates: Vec<Rate>,
}

impl std::fmt::Debug for CapFloor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CapFloor")
            .field("kind", &self.kind)
            .field("coupons", &self.floating_leg.len())
            .field("cap_rates", &self.cap_rates)
            .field("floor_rates", &self.floor_rates)
            .finish()
    }
}

/// The data of one optionlet as an engine needs it (C++'s
/// `CapFloor::arguments`, one entry per coupon).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Optionlet {
    /// Accrual start date.
    pub start_date: Date,
    /// Fixing date.
    pub fixing_date: Date,
    /// Payment date.
    pub end_date: Date,
    /// Accrual period.
    pub accrual_time: Time,
    /// The (adjusted) forward fixing, if paid on or after the evaluation
    /// date.
    pub forward: Option<Rate>,
    /// Coupon nominal.
    pub nominal: Real,
    /// Coupon gearing.
    pub gearing: Real,
    /// Coupon spread.
    pub spread: Spread,
    /// The cap strike on the index fixing, for a cap or collar.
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

impl CapFloor {
    /// A cap, floor or collar with the given cap and floor rates (the last
    /// of each repeating over the remaining coupons).
    ///
    /// # Errors
    /// Returns "no cap rates given" or "no floor rates given" when the
    /// type needs them.
    pub fn new(
        cap_floor_type: CapFloorType,
        floating_leg: Leg,
        cap_rates: Vec<Rate>,
        floor_rates: Vec<Rate>,
    ) -> Result<Self> {
        let n = floating_leg.len();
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
            floating_leg,
        })
    }

    /// A cap at `strikes` (`QuantLib::Cap`).
    ///
    /// # Errors
    /// Returns "no strikes given" without strikes.
    pub fn cap(floating_leg: Leg, strikes: Vec<Rate>) -> Result<Self> {
        ql_require!(!strikes.is_empty(), "no strikes given");
        Self::new(CapFloorType::Cap, floating_leg, strikes, Vec::new())
    }

    /// A floor at `strikes` (`QuantLib::Floor`).
    ///
    /// # Errors
    /// Returns "no strikes given" without strikes.
    pub fn floor(floating_leg: Leg, strikes: Vec<Rate>) -> Result<Self> {
        ql_require!(!strikes.is_empty(), "no strikes given");
        Self::new(CapFloorType::Floor, floating_leg, Vec::new(), strikes)
    }

    /// A collar, long a cap at `cap_rates` and short a floor at
    /// `floor_rates` (`QuantLib::Collar`).
    ///
    /// # Errors
    /// See [`Self::new`].
    pub fn collar(floating_leg: Leg, cap_rates: Vec<Rate>, floor_rates: Vec<Rate>) -> Result<Self> {
        Self::new(CapFloorType::Collar, floating_leg, cap_rates, floor_rates)
    }

    /// Cap, floor or collar.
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

    /// The floating leg.
    pub fn floating_leg(&self) -> &Leg {
        &self.floating_leg
    }

    /// The earliest accrual start (`None` for an empty leg).
    pub fn start_date(&self) -> Option<Date> {
        CashFlows::start_date(&self.floating_leg)
    }

    /// The latest payment or accrual end (`None` for an empty leg).
    pub fn maturity_date(&self) -> Option<Date> {
        CashFlows::maturity_date(&self.floating_leg)
    }

    /// The last coupon, if floating.
    pub fn last_floating_rate_coupon(&self) -> Option<&dyn FloatingRateCoupon> {
        self.floating_leg
            .last()
            .and_then(|cf| cf.as_floating_coupon())
    }

    /// The `i`-th optionlet: the same kind of instrument on the `i`-th
    /// coupon alone.
    ///
    /// # Errors
    /// Returns an error if there is no `i`-th coupon.
    pub fn optionlet(&self, i: Size) -> Result<Self> {
        let n = self.floating_leg.len();
        ql_require!(i < n, "optionlet {} does not exist, only {n}", i + 1);
        let pick = |rates: &[Rate]| rates.get(i).map(|&r| vec![r]).unwrap_or_default();
        Self::new(
            self.kind,
            vec![self.floating_leg[i].clone()],
            pick(&self.cap_rates),
            pick(&self.floor_rates),
        )
    }

    /// The optionlets as an engine needs them, with the strikes on the
    /// index fixing (`(strike - spread) / gearing`) and the forwards of the
    /// coupons paid on or after `evaluation_date`.
    ///
    /// # Errors
    /// Returns "non-FloatingRateCoupon given" for another flow, or an error
    /// if a fixing cannot be forecast.
    pub fn optionlets(&self, evaluation_date: Date) -> Result<Vec<Optionlet>> {
        self.floating_leg
            .iter()
            .enumerate()
            .map(|(i, cf)| {
                let coupon = cf.as_floating_coupon().ok_or_else(|| {
                    QlError::InvalidArgument("non-FloatingRateCoupon given".into())
                })?;
                let end_date = coupon.date();
                let (spread, gearing) = (coupon.spread(), coupon.gearing());
                let strike = |rates: &[Rate]| rates.get(i).map(|&r| (r - spread) / gearing);
                Ok(Optionlet {
                    start_date: coupon.accrual_start_date(),
                    fixing_date: coupon.fixing_date()?,
                    end_date,
                    accrual_time: coupon.accrual_period(),
                    forward: if end_date >= evaluation_date {
                        Some(coupon.adjusted_fixing(evaluation_date)?)
                    } else {
                        None
                    },
                    nominal: coupon.nominal(),
                    gearing,
                    spread,
                    cap_rate: strike(&self.cap_rates),
                    floor_rate: strike(&self.floor_rates),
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
            &self.floating_leg,
            discount_curve,
            false,
            Some(settlement),
            None,
            evaluation_date,
            None,
        )
    }
}

impl Instrument for CapFloor {
    /// Expired once every coupon has been paid.
    fn is_expired(&self, evaluation_date: Date) -> Result<bool> {
        Ok(self
            .floating_leg
            .iter()
            .all(|cf| cf.has_occurred(evaluation_date, None, None)))
    }
}

/// The values of a [`CapFloor`] (C++'s value and additional results).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct CapFloorResults {
    /// The value.
    pub value: Real,
    /// The Monte Carlo error estimate, from an engine with one.
    pub error_estimate: Option<Real>,
    /// The sum of the optionlets' vegas (`vega`).
    pub vega: Real,
    /// Each optionlet's value (`optionletsPrice`).
    pub optionlets_price: Vec<Real>,
    /// Each optionlet's vega (`optionletsVega`).
    pub optionlets_vega: Vec<Real>,
    /// Each optionlet's delta on its forward (`optionletsDelta`).
    pub optionlets_delta: Vec<Real>,
    /// Each optionlet's payment discount (`optionletsDiscountFactor`).
    pub optionlets_discount_factor: Vec<Real>,
    /// Each optionlet's forward (`optionletsAtmForward`).
    pub optionlets_atm_forward: Vec<Option<Rate>>,
    /// Each optionlet's standard deviation, but for a collar
    /// (`optionletsStdDev`).
    pub optionlets_std_dev: Option<Vec<Real>>,
}
