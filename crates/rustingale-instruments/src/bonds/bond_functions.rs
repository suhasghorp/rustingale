//! Bond analytics (`ql/pricingengines/bond/bondfunctions.{hpp,cpp}`).
//!
//! Every function takes the settlement date (`None`: the bond's
//! settlement date for the evaluation date) and the evaluation date, which
//! C++ reads from its global settings.

use rustingale_cashflows::{BorrowedZeroSpreadedTermStructure, CashFlows, DurationType};
use rustingale_core::{Compounding, QlError, Rate, Real, Result, Spread, Time};
use rustingale_termstructures::yields::{BondPriceType, YieldTermStructure};
use rustingale_time::{Date, DayCounter, Frequency, InterestRate};

use super::bond::{Bond, BondPrice};

/// Settings of the yield and z-spread solvers, with C++'s
/// `BondFunctions` defaults (accuracy 1e-10, 100 iterations, 5% guess).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct YieldSolverOptions {
    /// Accuracy.
    pub accuracy: Real,
    /// Maximum iterations.
    pub max_iterations: usize,
    /// First guess.
    pub guess: Rate,
}

impl YieldSolverOptions {
    /// C++'s defaults for the z-spread: as [`Default`] but with a 0 guess.
    pub const fn z_spread() -> Self {
        Self {
            accuracy: 1.0e-10,
            max_iterations: 100,
            guess: 0.0,
        }
    }
}

impl Default for YieldSolverOptions {
    fn default() -> Self {
        Self {
            accuracy: 1.0e-10,
            max_iterations: 100,
            guess: 0.05,
        }
    }
}

/// Bond analytics on cash flows, prices, yields and curves
/// (`QuantLib::BondFunctions`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BondFunctions;

fn settlement_or_default(
    bond: &Bond,
    settlement: Option<Date>,
    evaluation_date: Date,
) -> Result<Date> {
    match settlement {
        Some(date) => Ok(date),
        None => bond.settlement_date(evaluation_date),
    }
}

/// The settlement date, required to have notional outstanding.
fn tradable_settlement(
    bond: &Bond,
    settlement: Option<Date>,
    evaluation_date: Date,
) -> Result<Date> {
    let settlement = settlement_or_default(bond, settlement, evaluation_date)?;
    if bond.is_tradable(settlement) {
        Ok(settlement)
    } else {
        Err(QlError::InvalidArgument(format!(
            "non tradable at {settlement} (maturity being {})",
            bond.maturity_date()
                .map_or_else(|| "unknown".to_owned(), |d| d.to_string())
        )))
    }
}

fn dirty_amount(
    bond: &Bond,
    price: BondPrice,
    settlement: Date,
    evaluation_date: Date,
) -> Result<Real> {
    let accrued = match price.price_type {
        BondPriceType::Dirty => 0.0,
        _ => bond.accrued_amount(Some(settlement), evaluation_date)?,
    };
    Ok(price.amount + accrued)
}

impl BondFunctions {
    /// The start of the first accrual.
    pub fn start_date(bond: &Bond) -> Option<Date> {
        bond.start_date()
    }

    /// The maturity.
    pub fn maturity_date(bond: &Bond) -> Option<Date> {
        bond.maturity_date()
    }

    /// Whether notional is outstanding at settlement.
    ///
    /// # Errors
    /// Returns an error if the settlement date cannot be computed.
    pub fn is_tradable(
        bond: &Bond,
        settlement: Option<Date>,
        evaluation_date: Date,
    ) -> Result<bool> {
        Ok(bond.is_tradable(settlement_or_default(bond, settlement, evaluation_date)?))
    }

    /// The date of the last cash flow paid by settlement.
    ///
    /// # Errors
    /// Returns an error if the settlement date cannot be computed.
    pub fn previous_cash_flow_date(
        bond: &Bond,
        settlement: Option<Date>,
        evaluation_date: Date,
    ) -> Result<Option<Date>> {
        let settlement = settlement_or_default(bond, settlement, evaluation_date)?;
        Ok(CashFlows::previous_cashflow_date(
            bond.cashflows(),
            false,
            settlement,
            evaluation_date,
        ))
    }

    /// The date of the next cash flow after settlement.
    ///
    /// # Errors
    /// Returns an error if the settlement date cannot be computed.
    pub fn next_cash_flow_date(
        bond: &Bond,
        settlement: Option<Date>,
        evaluation_date: Date,
    ) -> Result<Option<Date>> {
        let settlement = settlement_or_default(bond, settlement, evaluation_date)?;
        Ok(CashFlows::next_cashflow_date(
            bond.cashflows(),
            false,
            settlement,
            evaluation_date,
        ))
    }

    /// The amount paid on the previous cash-flow date.
    ///
    /// # Errors
    /// Returns an error if an amount cannot be computed.
    pub fn previous_cash_flow_amount(
        bond: &Bond,
        settlement: Option<Date>,
        evaluation_date: Date,
    ) -> Result<Real> {
        let settlement = settlement_or_default(bond, settlement, evaluation_date)?;
        CashFlows::previous_cashflow_amount(bond.cashflows(), false, settlement, evaluation_date)
    }

    /// The amount paid on the next cash-flow date.
    ///
    /// # Errors
    /// Returns an error if an amount cannot be computed.
    pub fn next_cash_flow_amount(
        bond: &Bond,
        settlement: Option<Date>,
        evaluation_date: Date,
    ) -> Result<Real> {
        let settlement = settlement_or_default(bond, settlement, evaluation_date)?;
        CashFlows::next_cashflow_amount(bond.cashflows(), false, settlement, evaluation_date)
    }

    /// The rate of the coupons paid on the previous cash-flow date.
    ///
    /// # Errors
    /// Returns an error if a rate cannot be computed.
    pub fn previous_coupon_rate(
        bond: &Bond,
        settlement: Option<Date>,
        evaluation_date: Date,
    ) -> Result<Rate> {
        let settlement = settlement_or_default(bond, settlement, evaluation_date)?;
        CashFlows::previous_coupon_rate(bond.cashflows(), false, settlement, evaluation_date)
    }

    /// The rate of the coupons paid on the next cash-flow date.
    ///
    /// # Errors
    /// Returns an error if a rate cannot be computed.
    pub fn next_coupon_rate(
        bond: &Bond,
        settlement: Option<Date>,
        evaluation_date: Date,
    ) -> Result<Rate> {
        let settlement = settlement_or_default(bond, settlement, evaluation_date)?;
        CashFlows::next_coupon_rate(bond.cashflows(), false, settlement, evaluation_date)
    }

    /// The start of the current accrual.
    ///
    /// # Errors
    /// Returns an error if the bond is not tradable at settlement.
    pub fn accrual_start_date(
        bond: &Bond,
        settlement: Option<Date>,
        evaluation_date: Date,
    ) -> Result<Option<Date>> {
        let settlement = tradable_settlement(bond, settlement, evaluation_date)?;
        Ok(CashFlows::accrual_start_date(
            bond.cashflows(),
            false,
            settlement,
            evaluation_date,
        ))
    }

    /// The end of the current accrual.
    ///
    /// # Errors
    /// Returns an error if the bond is not tradable at settlement.
    pub fn accrual_end_date(
        bond: &Bond,
        settlement: Option<Date>,
        evaluation_date: Date,
    ) -> Result<Option<Date>> {
        let settlement = tradable_settlement(bond, settlement, evaluation_date)?;
        Ok(CashFlows::accrual_end_date(
            bond.cashflows(),
            false,
            settlement,
            evaluation_date,
        ))
    }

    /// The start of the current reference period.
    ///
    /// # Errors
    /// Returns an error if the bond is not tradable at settlement.
    pub fn reference_period_start(
        bond: &Bond,
        settlement: Option<Date>,
        evaluation_date: Date,
    ) -> Result<Option<Date>> {
        let settlement = tradable_settlement(bond, settlement, evaluation_date)?;
        Ok(CashFlows::reference_period_start(
            bond.cashflows(),
            false,
            settlement,
            evaluation_date,
        ))
    }

    /// The end of the current reference period.
    ///
    /// # Errors
    /// Returns an error if the bond is not tradable at settlement.
    pub fn reference_period_end(
        bond: &Bond,
        settlement: Option<Date>,
        evaluation_date: Date,
    ) -> Result<Option<Date>> {
        let settlement = tradable_settlement(bond, settlement, evaluation_date)?;
        Ok(CashFlows::reference_period_end(
            bond.cashflows(),
            false,
            settlement,
            evaluation_date,
        ))
    }

    /// The length of the current accrual.
    ///
    /// # Errors
    /// Returns an error if the bond is not tradable at settlement.
    pub fn accrual_period(
        bond: &Bond,
        settlement: Option<Date>,
        evaluation_date: Date,
    ) -> Result<Time> {
        let settlement = tradable_settlement(bond, settlement, evaluation_date)?;
        Ok(CashFlows::accrual_period(
            bond.cashflows(),
            false,
            settlement,
            evaluation_date,
        ))
    }

    /// The days in the current accrual.
    ///
    /// # Errors
    /// Returns an error if the bond is not tradable at settlement.
    pub fn accrual_days(
        bond: &Bond,
        settlement: Option<Date>,
        evaluation_date: Date,
    ) -> Result<i64> {
        let settlement = tradable_settlement(bond, settlement, evaluation_date)?;
        Ok(CashFlows::accrual_days(
            bond.cashflows(),
            false,
            settlement,
            evaluation_date,
        ))
    }

    /// The time accrued by settlement.
    ///
    /// # Errors
    /// Returns an error if the bond is not tradable at settlement.
    pub fn accrued_period(
        bond: &Bond,
        settlement: Option<Date>,
        evaluation_date: Date,
    ) -> Result<Time> {
        let settlement = tradable_settlement(bond, settlement, evaluation_date)?;
        Ok(CashFlows::accrued_period(
            bond.cashflows(),
            false,
            settlement,
            evaluation_date,
        ))
    }

    /// The days accrued by settlement.
    ///
    /// # Errors
    /// Returns an error if the bond is not tradable at settlement.
    pub fn accrued_days(
        bond: &Bond,
        settlement: Option<Date>,
        evaluation_date: Date,
    ) -> Result<i64> {
        let settlement = tradable_settlement(bond, settlement, evaluation_date)?;
        Ok(CashFlows::accrued_days(
            bond.cashflows(),
            false,
            settlement,
            evaluation_date,
        ))
    }

    /// The accrued amount per 100 of notional; 0 if not tradable.
    ///
    /// # Errors
    /// Returns an error if a coupon cannot accrue.
    pub fn accrued_amount(
        bond: &Bond,
        settlement: Option<Date>,
        evaluation_date: Date,
    ) -> Result<Real> {
        let settlement = settlement_or_default(bond, settlement, evaluation_date)?;
        if !bond.is_tradable(settlement) {
            return Ok(0.0);
        }
        Ok(
            CashFlows::accrued_amount(bond.cashflows(), false, settlement, evaluation_date)?
                * 100.0
                / bond.notional(settlement),
        )
    }

    /// The clean price on `discount_curve`.
    ///
    /// # Errors
    /// See [`Self::dirty_price_from_curve`].
    pub fn clean_price_from_curve(
        bond: &Bond,
        discount_curve: &dyn YieldTermStructure,
        settlement: Option<Date>,
        evaluation_date: Date,
    ) -> Result<Real> {
        let settlement = settlement_or_default(bond, settlement, evaluation_date)?;
        Ok(
            Self::dirty_price_from_curve(bond, discount_curve, Some(settlement), evaluation_date)?
                - bond.accrued_amount(Some(settlement), evaluation_date)?,
        )
    }

    /// The dirty price on `discount_curve`, discounted to settlement.
    ///
    /// # Errors
    /// Returns an error if the bond is not tradable at settlement or the
    /// curve cannot discount.
    pub fn dirty_price_from_curve(
        bond: &Bond,
        discount_curve: &dyn YieldTermStructure,
        settlement: Option<Date>,
        evaluation_date: Date,
    ) -> Result<Real> {
        let settlement = tradable_settlement(bond, settlement, evaluation_date)?;
        let npv = CashFlows::npv(
            bond.cashflows(),
            discount_curve,
            false,
            Some(settlement),
            Some(settlement),
            evaluation_date,
        )?;
        Ok(npv * 100.0 / bond.notional(settlement))
    }

    /// The basis-point sensitivity on `discount_curve`, per 100 of
    /// notional.
    ///
    /// # Errors
    /// Returns an error if the bond is not tradable at settlement.
    pub fn bps_from_curve(
        bond: &Bond,
        discount_curve: &dyn YieldTermStructure,
        settlement: Option<Date>,
        evaluation_date: Date,
    ) -> Result<Real> {
        let settlement = tradable_settlement(bond, settlement, evaluation_date)?;
        let bps = CashFlows::bps(
            bond.cashflows(),
            discount_curve,
            false,
            Some(settlement),
            Some(settlement),
            evaluation_date,
        )?;
        Ok(bps * 100.0 / bond.notional(settlement))
    }

    /// The coupon rate repricing the bond to `price` (or to its value on
    /// the curve if `None`).
    ///
    /// # Errors
    /// Returns an error if the bond is not tradable at settlement.
    pub fn atm_rate(
        bond: &Bond,
        discount_curve: &dyn YieldTermStructure,
        settlement: Option<Date>,
        price: Option<BondPrice>,
        evaluation_date: Date,
    ) -> Result<Rate> {
        let settlement = tradable_settlement(bond, settlement, evaluation_date)?;
        let npv = price
            .map(|price| -> Result<Real> {
                Ok(
                    dirty_amount(bond, price, settlement, evaluation_date)? / 100.0
                        * bond.notional(settlement),
                )
            })
            .transpose()?;
        CashFlows::atm_rate(
            bond.cashflows(),
            discount_curve,
            false,
            Some(settlement),
            Some(settlement),
            evaluation_date,
            npv,
        )
    }

    /// The clean price at the yield `y`.
    ///
    /// # Errors
    /// See [`Self::dirty_price`].
    pub fn clean_price(
        bond: &Bond,
        y: &InterestRate,
        settlement: Option<Date>,
        evaluation_date: Date,
    ) -> Result<Real> {
        let settlement = settlement_or_default(bond, settlement, evaluation_date)?;
        Ok(
            Self::dirty_price(bond, y, Some(settlement), evaluation_date)?
                - bond.accrued_amount(Some(settlement), evaluation_date)?,
        )
    }

    /// The dirty price at the yield `y`.
    ///
    /// # Errors
    /// Returns an error if the bond is not tradable at settlement.
    pub fn dirty_price(
        bond: &Bond,
        y: &InterestRate,
        settlement: Option<Date>,
        evaluation_date: Date,
    ) -> Result<Real> {
        let settlement = tradable_settlement(bond, settlement, evaluation_date)?;
        let npv = CashFlows::npv_yield(
            bond.cashflows(),
            y,
            false,
            settlement,
            settlement,
            evaluation_date,
        )?;
        Ok(npv * 100.0 / bond.notional(settlement))
    }

    /// The basis-point sensitivity at the yield `y`, per 100 of notional.
    ///
    /// # Errors
    /// Returns an error if the bond is not tradable at settlement.
    pub fn bps(
        bond: &Bond,
        y: &InterestRate,
        settlement: Option<Date>,
        evaluation_date: Date,
    ) -> Result<Real> {
        let settlement = tradable_settlement(bond, settlement, evaluation_date)?;
        let bps = CashFlows::bps_yield(
            bond.cashflows(),
            y,
            false,
            settlement,
            settlement,
            evaluation_date,
        )?;
        Ok(bps * 100.0 / bond.notional(settlement))
    }

    /// The yield implied by `price`.
    ///
    /// # Errors
    /// Returns an error if the bond is not tradable at settlement or the
    /// solver fails.
    #[expect(clippy::too_many_arguments, reason = "mirrors the C++ function")]
    pub fn yield_rate(
        bond: &Bond,
        price: BondPrice,
        day_counter: &DayCounter,
        compounding: Compounding,
        frequency: Frequency,
        settlement: Option<Date>,
        evaluation_date: Date,
        options: YieldSolverOptions,
    ) -> Result<Rate> {
        let settlement = tradable_settlement(bond, settlement, evaluation_date)?;
        let amount = dirty_amount(bond, price, settlement, evaluation_date)?
            / (100.0 / bond.notional(settlement));
        CashFlows::yield_rate(
            bond.cashflows(),
            amount,
            day_counter,
            compounding,
            frequency,
            false,
            settlement,
            settlement,
            evaluation_date,
            options.accuracy,
            options.max_iterations,
            options.guess,
        )
    }

    /// The duration at the yield `y`.
    ///
    /// # Errors
    /// Returns an error if the bond is not tradable at settlement.
    pub fn duration(
        bond: &Bond,
        y: &InterestRate,
        duration_type: DurationType,
        settlement: Option<Date>,
        evaluation_date: Date,
    ) -> Result<Time> {
        let settlement = tradable_settlement(bond, settlement, evaluation_date)?;
        CashFlows::duration(
            bond.cashflows(),
            y,
            duration_type,
            false,
            settlement,
            settlement,
            evaluation_date,
        )
    }

    /// The convexity at the yield `y`.
    ///
    /// # Errors
    /// Returns an error if the bond is not tradable at settlement.
    pub fn convexity(
        bond: &Bond,
        y: &InterestRate,
        settlement: Option<Date>,
        evaluation_date: Date,
    ) -> Result<Real> {
        let settlement = tradable_settlement(bond, settlement, evaluation_date)?;
        CashFlows::convexity(
            bond.cashflows(),
            y,
            false,
            settlement,
            settlement,
            evaluation_date,
        )
    }

    /// The basis-point value at the yield `y`.
    ///
    /// # Errors
    /// Returns an error if the bond is not tradable at settlement.
    pub fn basis_point_value(
        bond: &Bond,
        y: &InterestRate,
        settlement: Option<Date>,
        evaluation_date: Date,
    ) -> Result<Real> {
        let settlement = tradable_settlement(bond, settlement, evaluation_date)?;
        CashFlows::basis_point_value(
            bond.cashflows(),
            y,
            false,
            settlement,
            settlement,
            evaluation_date,
        )
    }

    /// The yield value of a basis point at the yield `y`.
    ///
    /// # Errors
    /// Returns an error if the bond is not tradable at settlement.
    pub fn yield_value_basis_point(
        bond: &Bond,
        y: &InterestRate,
        settlement: Option<Date>,
        evaluation_date: Date,
    ) -> Result<Real> {
        let settlement = tradable_settlement(bond, settlement, evaluation_date)?;
        CashFlows::yield_value_basis_point(
            bond.cashflows(),
            y,
            false,
            settlement,
            settlement,
            evaluation_date,
        )
    }

    /// The clean price on `discount_curve` shifted by the zero spread
    /// `z_spread`.
    ///
    /// # Errors
    /// See [`Self::dirty_price_z_spread`].
    pub fn clean_price_z_spread(
        bond: &Bond,
        discount_curve: &dyn YieldTermStructure,
        z_spread: Spread,
        compounding: Compounding,
        frequency: Frequency,
        settlement: Option<Date>,
        evaluation_date: Date,
    ) -> Result<Real> {
        let settlement = settlement_or_default(bond, settlement, evaluation_date)?;
        Ok(Self::dirty_price_z_spread(
            bond,
            discount_curve,
            z_spread,
            compounding,
            frequency,
            Some(settlement),
            evaluation_date,
        )? - bond.accrued_amount(Some(settlement), evaluation_date)?)
    }

    /// The dirty price on `discount_curve` shifted by the zero spread
    /// `z_spread`.
    ///
    /// # Errors
    /// Returns an error if the bond is not tradable at settlement or the
    /// curve cannot discount.
    pub fn dirty_price_z_spread(
        bond: &Bond,
        discount_curve: &dyn YieldTermStructure,
        z_spread: Spread,
        compounding: Compounding,
        frequency: Frequency,
        settlement: Option<Date>,
        evaluation_date: Date,
    ) -> Result<Real> {
        let settlement = tradable_settlement(bond, settlement, evaluation_date)?;
        let spreaded = BorrowedZeroSpreadedTermStructure::new(
            discount_curve,
            z_spread,
            compounding,
            frequency,
        );
        let npv = CashFlows::npv(
            bond.cashflows(),
            &spreaded,
            false,
            Some(settlement),
            Some(settlement),
            evaluation_date,
        )?;
        Ok(npv * 100.0 / bond.notional(settlement))
    }

    /// The zero spread over `discount_curve` repricing the bond to
    /// `price` (C++'s defaults are [`YieldSolverOptions::z_spread`]).
    ///
    /// # Errors
    /// Returns an error if the bond is not tradable at settlement or the
    /// solver fails.
    #[expect(clippy::too_many_arguments, reason = "mirrors the C++ function")]
    pub fn z_spread(
        bond: &Bond,
        price: BondPrice,
        discount_curve: &dyn YieldTermStructure,
        compounding: Compounding,
        frequency: Frequency,
        settlement: Option<Date>,
        evaluation_date: Date,
        options: YieldSolverOptions,
    ) -> Result<Spread> {
        let settlement = tradable_settlement(bond, settlement, evaluation_date)?;
        let amount = dirty_amount(bond, price, settlement, evaluation_date)?
            / (100.0 / bond.notional(settlement));
        CashFlows::z_spread(
            bond.cashflows(),
            amount,
            discount_curve,
            discount_curve.day_counter(),
            compounding,
            frequency,
            false,
            Some(settlement),
            Some(settlement),
            evaluation_date,
            options.accuracy,
            options.max_iterations,
            options.guess,
        )
    }
}
