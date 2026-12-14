//! Year-on-year cap/floor quotes as bootstrap helpers
//! (`ql/experimental/inflation/yoyoptionlethelpers.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_cashflows::{CashFlow, InflationCoupon, YoYInflationCoupon, downcast_cashflow};
use rustingale_core::{Natural, QlError, Rate, Real, Result};
use rustingale_engines::{
    MakeYoYInflationCapFloor, YoYOptionletFormula, price_yoy_inflation_cap_floor,
};
use rustingale_indexes::{CpiInterpolationType, YoYInflationIndex};
use rustingale_instruments::{CapFloorType, YoYInflationCapFloor};
use rustingale_termstructures::bootstrap::BootstrapHelper;
use rustingale_termstructures::{YieldTermStructure, YoYOptionletVolatilitySurface};
use rustingale_time::{Calendar, Date, DayCounter, Period};

/// The terms of the caps or floors quoted at one strike, which differ in
/// their length only.
#[derive(Debug, Clone)]
pub struct YoYOptionletTerms {
    /// Cap or floor.
    pub cap_floor_type: CapFloorType,
    /// Nominal the prices are for, such as 10,000 for basis points.
    pub notional: Real,
    /// Strike.
    pub strike: Rate,
    /// Time from the observation of the index to the payment.
    pub observation_lag: Period,
    /// How the index is read between its publications.
    pub interpolation: CpiInterpolationType,
    /// Day counter of the payments.
    pub day_counter: DayCounter,
    /// Calendar of the payments.
    pub calendar: Calendar,
    /// Business days from the evaluation date to the start.
    pub fixing_days: Natural,
}

/// Price of a year-on-year inflation cap or floor, for the bootstrap of a
/// [`PiecewiseYoYOptionletVolatilityCurve`] (`QuantLib::YoYOptionletHelper`).
///
/// C++ takes an engine and resets its volatility for each curve. Here the
/// helper holds what the engine is made of and is given the volatility by
/// the bootstrap.
///
/// [`PiecewiseYoYOptionletVolatilityCurve`]: rustingale_termstructures::volatility::PiecewiseYoYOptionletVolatilityCurve
#[derive(Clone)]
pub struct YoYOptionletHelper {
    price: Real,
    cap_floor: YoYInflationCapFloor,
    index: Arc<YoYInflationIndex>,
    nominal_curve: Arc<dyn YieldTermStructure>,
    formula: YoYOptionletFormula,
    first_fixing: Date,
    last_fixing: Date,
}

impl std::fmt::Debug for YoYOptionletHelper {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("YoYOptionletHelper")
            .field("price", &self.price)
            .field("formula", &self.formula)
            .field("first_fixing", &self.first_fixing)
            .field("last_fixing", &self.last_fixing)
            .finish_non_exhaustive()
    }
}

impl YoYOptionletHelper {
    /// Quote `price` for the cap or floor with `terms` and `years` yearly
    /// payments, as of `evaluation_date`. It is valued with `formula` on
    /// `index`'s curve and discounted on `nominal_curve`.
    ///
    /// # Errors
    /// Returns an error if the cap or floor cannot be built.
    pub fn new(
        price: Real,
        terms: &YoYOptionletTerms,
        years: Natural,
        index: Arc<YoYInflationIndex>,
        nominal_curve: Arc<dyn YieldTermStructure>,
        formula: YoYOptionletFormula,
        evaluation_date: Date,
    ) -> Result<Self> {
        let cap_floor = MakeYoYInflationCapFloor::new(
            terms.cap_floor_type,
            Arc::clone(&index),
            years,
            terms.calendar.clone(),
            terms.observation_lag,
            terms.interpolation,
            evaluation_date,
        )
        .with_nominal(terms.notional)
        .with_fixing_days(terms.fixing_days)
        .with_payment_day_counter(terms.day_counter.clone())
        .with_strike(terms.strike)
        .build()?;
        let leg = cap_floor.yoy_leg();
        let fixing = |flow: &dyn CashFlow| -> Result<Date> {
            downcast_cashflow::<YoYInflationCoupon>(flow)
                .ok_or_else(|| {
                    QlError::InvalidArgument("year-on-year inflation coupon expected".to_owned())
                })?
                .fixing_date()
        };
        let (Some(first), Some(last)) = (leg.first(), leg.last()) else {
            return Err(QlError::InvalidArgument(
                "the cap or floor has no payments".to_owned(),
            ));
        };
        let (first_fixing, last_fixing) = (fixing(first.as_ref())?, fixing(last.as_ref())?);
        Ok(Self {
            price,
            cap_floor,
            index,
            nominal_curve,
            formula,
            first_fixing,
            last_fixing,
        })
    }
}

impl BootstrapHelper<dyn YoYOptionletVolatilitySurface> for YoYOptionletHelper {
    fn quote(&self) -> Result<Real> {
        Ok(self.price)
    }

    fn implied_quote(&self, surface: &dyn YoYOptionletVolatilitySurface) -> Result<Real> {
        Ok(price_yoy_inflation_cap_floor(
            &self.cap_floor,
            &self.index,
            surface,
            self.nominal_curve.as_ref(),
            self.formula,
        )?
        .value)
    }

    fn earliest_date(&self) -> Date {
        self.first_fixing
    }

    fn pillar_date(&self) -> Date {
        self.last_fixing
    }
}
