//! Black's formula for bonds with one call or put
//! (`ql/experimental/callablebonds/blackcallablebondengine.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_cashflows::{CashFlows, DurationType};
use rustingale_core::{Compounding, OptionType, Quote, Real, Result, Volatility, ql_require};
use rustingale_instruments::{BondResults, CallabilityType, Instrument, PricingEngine};
use rustingale_termstructures::{YieldTermStructure, black_formula};
use rustingale_time::calendars::NullCalendar;
use rustingale_time::daycounters::Actual365Fixed;
use rustingale_time::{Date, Frequency, InterestRate};

use super::callable_bond::{CallableBond, CallableBondArguments, DirtyCallability, is_received};
use super::volatility::{CallableBondConstantVolatility, CallableBondVolatilityStructure};

/// Prices a bond with a single call or put by Black's formula on its
/// forward price (`QuantLib::BlackCallableFixedRateBondEngine` and
/// `BlackCallableZeroCouponBondEngine`).
///
/// The volatility is that of the forward yield; the forward price moves by
/// it through the bond's modified duration.
///
/// Two C++ slips are not reproduced. The forward price is the value at
/// settlement grown from the settlement date; C++ grows it from the curve's
/// reference date, which is the same only if the curve starts at settlement.
/// And a coupon trading ex at settlement, which the buyer does not receive,
/// is not taken off the forward price; C++ subtracts it although the value
/// does not include it, so that a bond in its ex-coupon period costs as much
/// as one still paying the coupon.
#[derive(Clone)]
pub struct BlackCallableBondEngine {
    volatility: Arc<dyn CallableBondVolatilityStructure>,
    discount_curve: Arc<dyn YieldTermStructure>,
    evaluation_date: Date,
}

impl std::fmt::Debug for BlackCallableBondEngine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BlackCallableBondEngine")
            .field("evaluation_date", &self.evaluation_date)
            .finish_non_exhaustive()
    }
}

impl BlackCallableBondEngine {
    /// An engine with the forward-yield volatilities in `volatility`.
    pub fn new(
        volatility: Arc<dyn CallableBondVolatilityStructure>,
        discount_curve: Arc<dyn YieldTermStructure>,
        evaluation_date: Date,
    ) -> Self {
        Self {
            volatility,
            discount_curve,
            evaluation_date,
        }
    }

    /// An engine with the same forward-yield volatility for all bonds, in
    /// Actual/365 time from the evaluation date.
    pub fn with_constant_volatility(
        volatility: Arc<dyn Quote>,
        discount_curve: Arc<dyn YieldTermStructure>,
        evaluation_date: Date,
    ) -> Self {
        Self::new(
            Arc::new(CallableBondConstantVolatility::with_quote(
                evaluation_date,
                NullCalendar::new().into(),
                volatility,
                Actual365Fixed::new().into(),
            )),
            discount_curve,
            evaluation_date,
        )
    }

    /// The coupons the buyer receives until the exercise, at their value on
    /// the settlement date.
    fn spot_income(&self, bond: &CallableBond, settlement: Date, exercise: Date) -> Result<Real> {
        let curve = &*self.discount_curve;
        let mut income = 0.0;
        if let Some((_, coupons)) = bond.bond().cashflows().split_last() {
            for cf in coupons {
                if cf.date() <= exercise && is_received(&**cf, settlement) {
                    income +=
                        cf.amount(self.evaluation_date)? * curve.discount(cf.date(), false)?;
                }
            }
        }
        Ok(income / curve.discount(settlement, false)?)
    }

    /// The volatility of the forward price: that of the forward yield times
    /// the yield and the modified duration.
    fn forward_price_volatility(
        &self,
        bond: &CallableBond,
        args: &CallableBondArguments,
        exercise: &DirtyCallability,
    ) -> Result<Volatility> {
        let leg = bond.bond().cashflows();
        let date = exercise.date;
        let forward_npv = CashFlows::npv(
            leg,
            &*self.discount_curve,
            false,
            Some(date),
            None,
            self.evaluation_date,
        )?;
        let day_counter = bond.payment_day_counter();
        let frequency = match bond.frequency() {
            Frequency::NoFrequency | Frequency::Once => Frequency::Annual,
            frequency => frequency,
        };
        let forward_yield = CashFlows::yield_rate(
            leg,
            forward_npv,
            day_counter,
            Compounding::Compounded,
            frequency,
            false,
            date,
            date,
            self.evaluation_date,
            1.0e-10,
            100,
            0.05,
        )?;
        let duration = CashFlows::duration(
            leg,
            &InterestRate::new(
                forward_yield,
                day_counter.clone(),
                Compounding::Compounded,
                frequency,
            )?,
            DurationType::Modified,
            false,
            date,
            date,
            self.evaluation_date,
        )?;
        let exercise_time = self.volatility.time_from_reference(date);
        let maturity_time = self.volatility.time_from_reference(args.redemption_date);
        let yield_volatility = self.volatility.volatility(
            exercise_time,
            maturity_time - exercise_time,
            exercise.price * args.face_amount / 100.0,
            false,
        )?;
        Ok(yield_volatility * duration * forward_yield)
    }
}

impl PricingEngine<CallableBond> for BlackCallableBondEngine {
    type Results = BondResults;

    fn calculate(&self, bond: &CallableBond) -> Result<BondResults> {
        let curve = &*self.discount_curve;
        let valuation_date = curve.reference_date();
        if bond.is_expired(self.evaluation_date)? {
            return Ok(BondResults {
                value: 0.0,
                settlement_value: 0.0,
                valuation_date,
            });
        }
        ql_require!(
            bond.callability().len() == 1,
            "must have exactly one call/put date to use Black engine"
        );
        let args = CallableBondArguments::new(bond, self.evaluation_date)?;
        let settlement = args.settlement_date;
        let Some(exercise) = args.callability.first() else {
            return Err(rustingale_core::QlError::InvalidArgument(format!(
                "must have exercise date after settlement date ({settlement})"
            )));
        };

        let npv = |date: Date| {
            CashFlows::npv(
                bond.bond().cashflows(),
                curve,
                false,
                Some(date),
                None,
                self.evaluation_date,
            )
        };
        let value_at_settlement = npv(settlement)?;
        let value = npv(valuation_date)?;
        let discount = curve.discount(exercise.date, false)?;
        let discount_to_settlement = discount / curve.discount(settlement, false)?;
        let income = self.spot_income(bond, settlement, exercise.date)?;
        let forward = (value_at_settlement - income) / discount_to_settlement;
        let strike = exercise.price * args.face_amount / 100.0;
        let exercise_time = self.volatility.time_from_reference(exercise.date);
        let std_dev = self.forward_price_volatility(bond, &args, exercise)? * exercise_time.sqrt();
        // the issuer holds the call and the bondholder the put
        let (option_type, sign) = match exercise.callability_type {
            CallabilityType::Call => (OptionType::Call, -1.0),
            CallabilityType::Put => (OptionType::Put, 1.0),
        };
        let option = sign * black_formula(option_type, strike, forward, std_dev, 1.0, 0.0)?;
        Ok(BondResults {
            value: value + option * discount,
            settlement_value: value_at_settlement + option * discount_to_settlement,
            valuation_date,
        })
    }
}
