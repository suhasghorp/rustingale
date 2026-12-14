//! The bond base (`ql/instruments/bond.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_cashflows::{AmortizingPayment, CashFlow, CashFlows, Leg, Redemption};
use rustingale_core::{
    Compounding, Natural, QlError, Rate, Real, Result, Rounding, close, ql_require,
};
use rustingale_termstructures::yields::BondPriceType;
use rustingale_time::{
    BusinessDayConvention, Calendar, Date, DayCounter, Frequency, InterestRate, TimeUnit,
};

use super::bond_functions::{BondFunctions, YieldSolverOptions};
use crate::instrument::Instrument;

/// A bond price, clean or dirty, per 100 of notional
/// (`QuantLib::Bond::Price`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BondPrice {
    /// The price.
    pub amount: Real,
    /// Clean or dirty.
    pub price_type: BondPriceType,
}

impl BondPrice {
    /// A clean price.
    pub const fn clean(amount: Real) -> Self {
        Self {
            amount,
            price_type: BondPriceType::Clean,
        }
    }

    /// A dirty price.
    pub const fn dirty(amount: Real) -> Self {
        Self {
            amount,
            price_type: BondPriceType::Dirty,
        }
    }
}

/// The values a bond engine produces (`QuantLib::Bond::results`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BondResults {
    /// The value at the valuation date.
    pub value: Real,
    /// The value at the settlement date.
    pub settlement_value: Real,
    /// The date `value` is discounted to.
    pub valuation_date: Date,
}

/// A bond: cash flows with a notional schedule and redemptions
/// (`QuantLib::Bond`).
///
/// C++ prices through the instrument; here the price-dependent values
/// take the engine's [`BondResults`] and the evaluation date.
#[derive(Clone)]
pub struct Bond {
    settlement_days: Natural,
    calendar: Calendar,
    cashflows: Leg,
    /// Outstanding notional up to each of `notional_dates`, then 0.
    notionals: Vec<Real>,
    notional_dates: Vec<Date>,
    redemptions: Leg,
    issue_date: Option<Date>,
    maturity_date: Option<Date>,
    accrued_rounding: Option<Rounding>,
}

impl std::fmt::Debug for Bond {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Bond")
            .field("settlement_days", &self.settlement_days)
            .field("cashflows", &self.cashflows.len())
            .field("notionals", &self.notionals)
            .field("notional_dates", &self.notional_dates)
            .field("issue_date", &self.issue_date)
            .field("maturity_date", &self.maturity_date)
            .finish_non_exhaustive()
    }
}

fn sort_by_date(leg: &mut [Arc<dyn CashFlow>]) {
    leg.sort_by_key(|cf| cf.date());
}

fn check_issue_date(issue_date: Option<Date>, cashflows: &Leg) -> Result<()> {
    if let (Some(issue), Some(first)) = (issue_date, cashflows.first()) {
        ql_require!(
            issue < first.date(),
            "issue date ({issue}) must be earlier than first payment date ({})",
            first.date()
        );
    }
    Ok(())
}

impl Bond {
    fn empty(settlement_days: Natural, calendar: Calendar, issue_date: Option<Date>) -> Self {
        Self {
            settlement_days,
            calendar,
            cashflows: Leg::new(),
            notionals: Vec::new(),
            notional_dates: Vec::new(),
            redemptions: Leg::new(),
            issue_date,
            maturity_date: None,
            accrued_rounding: None,
        }
    }

    /// The bond, its accrued amounts per 100 of notional being rounded.
    #[must_use]
    pub const fn with_accrued_rounding(mut self, rounding: Rounding) -> Self {
        self.accrued_rounding = Some(rounding);
        self
    }

    /// A bond paying `coupons`, whose redemptions follow from the coupon
    /// notionals (at 100); the redemptions must not be among `coupons`.
    ///
    /// # Errors
    /// Returns an error if the issue date is not before the first payment,
    /// or if there are cash flows but no coupons.
    pub fn new(
        settlement_days: Natural,
        calendar: Calendar,
        issue_date: Option<Date>,
        coupons: Leg,
    ) -> Result<Self> {
        let mut bond = Self::empty(settlement_days, calendar, issue_date);
        if !coupons.is_empty() {
            bond.cashflows = coupons;
            sort_by_date(&mut bond.cashflows);
            bond.maturity_date = bond.cashflows.last().map(|cf| cf.date());
            check_issue_date(issue_date, &bond.cashflows)?;
            bond.add_redemptions_to_cashflows(&[])?;
        }
        Ok(bond)
    }

    /// A bond of `face_amount` paying `cashflows`, the last of which is
    /// its redemption; the maturity defaults to the leg's.
    ///
    /// # Errors
    /// Returns an error if the issue date is not before the first payment.
    pub fn with_redemption_flow(
        settlement_days: Natural,
        calendar: Calendar,
        face_amount: Real,
        maturity_date: Option<Date>,
        issue_date: Option<Date>,
        cashflows: Leg,
    ) -> Result<Self> {
        let mut bond = Self::empty(settlement_days, calendar, issue_date);
        if let Some(redemption) = cashflows.last().cloned() {
            bond.maturity_date = maturity_date.or_else(|| CashFlows::maturity_date(&cashflows));
            bond.cashflows = cashflows;
            let n = bond.cashflows.len();
            sort_by_date(&mut bond.cashflows[..n - 1]);
            check_issue_date(issue_date, &bond.cashflows)?;
            bond.notionals = vec![face_amount, 0.0];
            bond.notional_dates = bond.maturity_date.into_iter().collect();
            bond.redemptions = vec![redemption];
        }
        Ok(bond)
    }

    /// A bond paying `cashflows` as built, whose last flow is its
    /// redemption and whose notionals follow from the coupons (C++'s
    /// `calculateNotionalsFromCashflows` with the leg's last flow as the
    /// redemption, as `CPIBond` does).
    ///
    /// # Errors
    /// Returns "no coupons provided" if `cashflows` holds no coupon.
    pub fn with_final_redemption(
        settlement_days: Natural,
        calendar: Calendar,
        issue_date: Option<Date>,
        maturity_date: Date,
        cashflows: Leg,
    ) -> Result<Self> {
        let mut bond = Self::empty(settlement_days, calendar, issue_date);
        bond.maturity_date = Some(maturity_date);
        bond.redemptions = cashflows.last().cloned().into_iter().collect();
        bond.cashflows = cashflows;
        bond.calculate_notionals_from_cashflows()?;
        Ok(bond)
    }

    /// A bond paying `coupons` and the redemptions following from their
    /// notionals: at `redemptions[i]` percent for the `i`-th notional change
    /// (the last one repeating, 100 if none), with no issue-date check (the
    /// constructor C++'s bond classes use).
    ///
    /// # Errors
    /// Returns an error if `coupons` holds no coupon.
    pub fn from_coupons(
        settlement_days: Natural,
        calendar: Calendar,
        issue_date: Option<Date>,
        maturity_date: Date,
        coupons: Leg,
        redemptions: &[Real],
    ) -> Result<Self> {
        let mut bond = Self::empty(settlement_days, calendar, issue_date);
        bond.maturity_date = Some(maturity_date);
        bond.cashflows = coupons;
        bond.add_redemptions_to_cashflows(redemptions)?;
        Ok(bond)
    }

    /// A bond of `notional` paying `redemption` percent of it on `date`
    /// only.
    ///
    /// # Errors
    /// Returns an error if the redemption cannot be built.
    pub fn single_redemption(
        settlement_days: Natural,
        calendar: Calendar,
        issue_date: Option<Date>,
        maturity_date: Date,
        notional: Real,
        redemption: Real,
        date: Date,
    ) -> Result<Self> {
        let mut bond = Self::empty(settlement_days, calendar, issue_date);
        bond.maturity_date = Some(maturity_date);
        let flow: Arc<dyn CashFlow> =
            Arc::new(Redemption::new(notional * redemption / 100.0, date)?);
        bond.notionals = vec![notional, 0.0];
        bond.notional_dates = vec![date];
        bond.cashflows = vec![Arc::clone(&flow)];
        bond.redemptions = vec![flow];
        Ok(bond)
    }

    /// The notionals changing at each coupon whose nominal differs from the
    /// previous one (`calculateNotionalsFromCashflows`).
    fn calculate_notionals_from_cashflows(&mut self) -> Result<()> {
        self.notionals.clear();
        self.notional_dates.clear();
        let mut last_payment_date = None;
        for coupon in self.cashflows.iter().filter_map(|cf| cf.as_coupon()) {
            let nominal = coupon.nominal();
            let changed = self
                .notionals
                .last()
                .is_some_and(|&last| !close(nominal, last));
            if self.notionals.is_empty() || changed {
                if let (true, Some(date)) = (changed, last_payment_date) {
                    self.notional_dates.push(date);
                }
                self.notionals.push(nominal);
            }
            last_payment_date = Some(coupon.date());
        }
        let last_payment_date = last_payment_date
            .ok_or_else(|| QlError::InvalidArgument("no coupons provided".into()))?;
        self.notionals.push(0.0);
        self.notional_dates.push(last_payment_date);
        Ok(())
    }

    fn add_redemptions_to_cashflows(&mut self, redemptions: &[Real]) -> Result<()> {
        self.calculate_notionals_from_cashflows()?;
        self.redemptions.clear();
        let changes = self.notional_dates.len();
        for (i, &date) in (1..=changes).zip(&self.notional_dates) {
            // C++ skips the first of several redemptions
            let r = redemptions
                .get(i - 1)
                .or_else(|| redemptions.last())
                .copied()
                .unwrap_or(100.0);
            let amount = r / 100.0 * (self.notionals[i - 1] - self.notionals[i]);
            let payment: Arc<dyn CashFlow> = if i < changes {
                Arc::new(AmortizingPayment::new(amount, date)?)
            } else {
                Arc::new(Redemption::new(amount, date)?)
            };
            self.cashflows.push(Arc::clone(&payment));
            self.redemptions.push(payment);
        }
        sort_by_date(&mut self.cashflows);
        Ok(())
    }

    /// Settlement days.
    pub const fn settlement_days(&self) -> Natural {
        self.settlement_days
    }

    /// The calendar settlement is counted on.
    pub const fn calendar(&self) -> &Calendar {
        &self.calendar
    }

    /// All cash flows, redemptions included, in date order.
    pub fn cashflows(&self) -> &Leg {
        &self.cashflows
    }

    /// The notionals, the last of which is 0.
    pub fn notionals(&self) -> &[Real] {
        &self.notionals
    }

    /// The dates at which the notional changes.
    pub fn notional_dates(&self) -> &[Date] {
        &self.notional_dates
    }

    /// The redemption and amortizing payments.
    pub fn redemptions(&self) -> &Leg {
        &self.redemptions
    }

    /// The single redemption.
    ///
    /// # Errors
    /// Returns "multiple redemption cash flows given" unless there is
    /// exactly one.
    pub fn redemption(&self) -> Result<&Arc<dyn CashFlow>> {
        ql_require!(
            self.redemptions.len() == 1,
            "multiple redemption cash flows given"
        );
        Ok(&self.redemptions[0])
    }

    /// The issue date, if given.
    pub const fn issue_date(&self) -> Option<Date> {
        self.issue_date
    }

    /// The start of the first accrual.
    pub fn start_date(&self) -> Option<Date> {
        CashFlows::start_date(&self.cashflows)
    }

    /// The maturity: the given one, or the end of the last accrual.
    pub fn maturity_date(&self) -> Option<Date> {
        self.maturity_date
            .or_else(|| CashFlows::maturity_date(&self.cashflows))
    }

    /// The outstanding notional at `date`.
    pub fn notional(&self, date: Date) -> Real {
        let Some(&last) = self.notional_dates.last() else {
            return 0.0;
        };
        if date > last {
            return 0.0;
        }
        let i = self.notional_dates.partition_point(|&d| d < date);
        if date < self.notional_dates[i] {
            self.notionals[i]
        } else {
            self.notionals[i + 1]
        }
    }

    /// Whether the bond has notional outstanding at `settlement`.
    pub fn is_tradable(&self, settlement: Date) -> bool {
        self.notional(settlement) != 0.0
    }

    /// The settlement date for a trade on `date`: settlement days later,
    /// and not before issue.
    ///
    /// # Errors
    /// Returns an error if the date cannot be advanced.
    pub fn settlement_date(&self, date: Date) -> Result<Date> {
        let settlement = self.calendar.advance(
            date,
            self.settlement_days.try_into().unwrap_or(i32::MAX),
            TimeUnit::Days,
            BusinessDayConvention::Following,
            false,
        )?;
        Ok(self
            .issue_date
            .map_or(settlement, |issue| settlement.max(issue)))
    }

    /// The dirty price per 100 of the notional at settlement, from the
    /// engine's settlement value.
    ///
    /// # Errors
    /// Returns an error if the settlement date cannot be computed.
    pub fn dirty_price(&self, results: &BondResults, evaluation_date: Date) -> Result<Real> {
        let notional = self.notional(self.settlement_date(evaluation_date)?);
        Ok(if notional == 0.0 {
            0.0
        } else {
            results.settlement_value * 100.0 / notional
        })
    }

    /// The clean price per 100 of notional, from the engine's settlement
    /// value.
    ///
    /// # Errors
    /// Returns an error if a date or the accrued amount cannot be computed.
    pub fn clean_price(&self, results: &BondResults, evaluation_date: Date) -> Result<Real> {
        let settlement = self.settlement_date(evaluation_date)?;
        Ok(self.dirty_price(results, evaluation_date)?
            - self.accrued_amount(Some(settlement), evaluation_date)?)
    }

    /// The settlement value of a trade at `clean_price`.
    ///
    /// # Errors
    /// Returns an error if a date or the accrued amount cannot be computed.
    pub fn settlement_value_at(&self, clean_price: Real, evaluation_date: Date) -> Result<Real> {
        let settlement = self.settlement_date(evaluation_date)?;
        let dirty = clean_price + self.accrued_amount(Some(settlement), evaluation_date)?;
        Ok(dirty / 100.0 * self.notional(settlement))
    }

    /// The yield implied by the engine's price (C++'s `Bond::yield` with
    /// accuracy 1e-8, 100 evaluations and a 5% guess).
    ///
    /// # Errors
    /// Returns an error if the solver fails.
    pub fn yield_rate(
        &self,
        results: &BondResults,
        day_counter: &DayCounter,
        compounding: Compounding,
        frequency: Frequency,
        price_type: BondPriceType,
        evaluation_date: Date,
    ) -> Result<Rate> {
        let settlement = self.settlement_date(evaluation_date)?;
        if self.notional(settlement) == 0.0 {
            return Ok(0.0);
        }
        let amount = match price_type {
            BondPriceType::Dirty => self.dirty_price(results, evaluation_date)?,
            _ => self.clean_price(results, evaluation_date)?,
        };
        BondFunctions::yield_rate(
            self,
            BondPrice { amount, price_type },
            day_counter,
            compounding,
            frequency,
            Some(settlement),
            evaluation_date,
            YieldSolverOptions {
                accuracy: 1.0e-8,
                ..YieldSolverOptions::default()
            },
        )
    }

    /// The yield implied by `price` (C++'s accuracy 1e-8 unless `options`
    /// says otherwise); 0 if nothing is outstanding.
    ///
    /// # Errors
    /// Returns an error if the solver fails.
    #[expect(clippy::too_many_arguments, reason = "mirrors the C++ method")]
    pub fn yield_from_price(
        &self,
        price: BondPrice,
        day_counter: &DayCounter,
        compounding: Compounding,
        frequency: Frequency,
        settlement: Date,
        evaluation_date: Date,
        options: YieldSolverOptions,
    ) -> Result<Rate> {
        if self.notional(settlement) == 0.0 {
            return Ok(0.0);
        }
        BondFunctions::yield_rate(
            self,
            price,
            day_counter,
            compounding,
            frequency,
            Some(settlement),
            evaluation_date,
            options,
        )
    }

    /// The clean price at the yield `y`.
    ///
    /// # Errors
    /// See [`BondFunctions::clean_price`].
    pub fn clean_price_from_yield(
        &self,
        y: &InterestRate,
        settlement: Date,
        evaluation_date: Date,
    ) -> Result<Real> {
        BondFunctions::clean_price(self, y, Some(settlement), evaluation_date)
    }

    /// The dirty price at the yield `y`; 0 if nothing is outstanding.
    ///
    /// # Errors
    /// See [`BondFunctions::clean_price`].
    pub fn dirty_price_from_yield(
        &self,
        y: &InterestRate,
        settlement: Date,
        evaluation_date: Date,
    ) -> Result<Real> {
        if self.notional(settlement) == 0.0 {
            return Ok(0.0);
        }
        Ok(
            BondFunctions::clean_price(self, y, Some(settlement), evaluation_date)?
                + self.accrued_amount(Some(settlement), evaluation_date)?,
        )
    }

    /// The accrued amount per 100 of notional at `settlement` (default:
    /// the settlement date for the evaluation date); 0 if nothing is
    /// outstanding.
    ///
    /// # Errors
    /// Returns an error if a coupon cannot accrue.
    pub fn accrued_amount(&self, settlement: Option<Date>, evaluation_date: Date) -> Result<Real> {
        let settlement = match settlement {
            Some(date) => date,
            None => self.settlement_date(evaluation_date)?,
        };
        if self.notional(settlement) == 0.0 {
            return Ok(0.0);
        }
        let accrued = BondFunctions::accrued_amount(self, Some(settlement), evaluation_date)?;
        Ok(self
            .accrued_rounding
            .map_or(accrued, |rounding| rounding.round(accrued)))
    }

    /// The rate of the next coupon after `settlement`.
    ///
    /// # Errors
    /// See [`BondFunctions::next_coupon_rate`].
    pub fn next_coupon_rate(
        &self,
        settlement: Option<Date>,
        evaluation_date: Date,
    ) -> Result<Rate> {
        BondFunctions::next_coupon_rate(self, settlement, evaluation_date)
    }

    /// The rate of the last coupon paid by `settlement`.
    ///
    /// # Errors
    /// See [`BondFunctions::previous_coupon_rate`].
    pub fn previous_coupon_rate(
        &self,
        settlement: Option<Date>,
        evaluation_date: Date,
    ) -> Result<Rate> {
        BondFunctions::previous_coupon_rate(self, settlement, evaluation_date)
    }

    /// The date of the next cash flow after `settlement`.
    ///
    /// # Errors
    /// See [`BondFunctions::next_cash_flow_date`].
    pub fn next_cash_flow_date(
        &self,
        settlement: Option<Date>,
        evaluation_date: Date,
    ) -> Result<Option<Date>> {
        BondFunctions::next_cash_flow_date(self, settlement, evaluation_date)
    }

    /// The date of the last cash flow paid by `settlement`.
    ///
    /// # Errors
    /// See [`BondFunctions::previous_cash_flow_date`].
    pub fn previous_cash_flow_date(
        &self,
        settlement: Option<Date>,
        evaluation_date: Date,
    ) -> Result<Option<Date>> {
        BondFunctions::previous_cash_flow_date(self, settlement, evaluation_date)
    }
}

impl AsRef<Self> for Bond {
    fn as_ref(&self) -> &Self {
        self
    }
}

impl Instrument for Bond {
    fn is_expired(&self, evaluation_date: Date) -> Result<bool> {
        Ok(CashFlows::is_expired(
            &self.cashflows,
            false,
            evaluation_date,
            evaluation_date,
        ))
    }
}
