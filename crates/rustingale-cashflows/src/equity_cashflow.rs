//! Equity cash flows and quanto pricing (C++ `ql/cashflows/equitycashflow.hpp`).

use std::any::Any;
use std::sync::{Arc, RwLock};

use rustingale_core::{
    Compounding, DiscountFactor, Natural, QlError, Quote, Real, Result, SimpleQuote, Time,
    Volatility, ql_require,
};
use rustingale_indexes::{EquityIndex, Index};
use rustingale_math::interpolations::Extrapolator;
use rustingale_termstructures::{
    BlackVolTermStructure, FlatForward, TermStructure, YieldTermStructure,
};
use rustingale_time::{Calendar, Date, DayCounter, Frequency};

use crate::cashflow::CashFlow;

/// Quanto-adjusted yield term structure (C++ `ql/termstructures/yield/quantotermstructure.hpp`).
///
/// Computes the quanto-adjusted dividend/risk-free yield rate as:
/// $$r_{\text{quanto}} = r_d + r_{\text{ex}} - r_f + \rho \sigma_S \sigma_{\text{fx}}$$
/// using zero yields from the underlying, foreign, and FX risk-free curves and
/// forward volatilities from the underlying and FX volatility surfaces.
pub struct QuantoTermStructure {
    underlying_dividend_ts: Arc<dyn YieldTermStructure>,
    risk_free_ts: Arc<dyn YieldTermStructure>,
    foreign_risk_free_ts: Arc<dyn YieldTermStructure>,
    underlying_black_vol_ts: Arc<dyn BlackVolTermStructure>,
    exch_rate_black_vol_ts: Arc<dyn BlackVolTermStructure>,
    strike: Real,
    underlying_spot: Real,
    exch_rate_atm_level: Real,
    correlation: Real,
    allows_extrapolation: bool,
}

impl std::fmt::Debug for QuantoTermStructure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("QuantoTermStructure")
            .field("strike", &self.strike)
            .field("underlying_spot", &self.underlying_spot)
            .field("correlation", &self.correlation)
            .finish_non_exhaustive()
    }
}

impl QuantoTermStructure {
    /// Construct a new [`QuantoTermStructure`].
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors QuantLib C++ QuantoTermStructure constructor"
    )]
    pub fn new(
        underlying_dividend_ts: Arc<dyn YieldTermStructure>,
        risk_free_ts: Arc<dyn YieldTermStructure>,
        foreign_risk_free_ts: Arc<dyn YieldTermStructure>,
        underlying_black_vol_ts: Arc<dyn BlackVolTermStructure>,
        strike: Real,
        exch_rate_black_vol_ts: Arc<dyn BlackVolTermStructure>,
        exch_rate_atm_level: Real,
        correlation: Real,
        underlying_spot: Real,
    ) -> Self {
        Self {
            underlying_dividend_ts,
            risk_free_ts,
            foreign_risk_free_ts,
            underlying_black_vol_ts,
            exch_rate_black_vol_ts,
            strike,
            underlying_spot,
            exch_rate_atm_level,
            correlation,
            allows_extrapolation: false,
        }
    }

    fn zero_yield_impl(&self, t: Time) -> Result<Real> {
        let comp = Compounding::Continuous;
        let freq = Frequency::NoFrequency;

        let d_1 = self
            .underlying_dividend_ts
            .zero_rate_time(t, comp, freq, true)?
            .rate();
        let r_d = self
            .risk_free_ts
            .zero_rate_time(t, comp, freq, true)?
            .rate();
        let r_f = self
            .foreign_risk_free_ts
            .zero_rate_time(t, comp, freq, true)?
            .rate();

        let t_safe = t.max(1e-12);
        let sigma_s: Volatility = if t == 0.0 {
            self.underlying_black_vol_ts
                .black_vol_time(0.0, self.strike, true)?
        } else {
            let _expected_s = self.underlying_spot
                * (self.foreign_risk_free_ts.discount_time(t, true)?
                    / self.underlying_dividend_ts.discount_time(t, true)?)
                .max(1e-18);
            let var_s = self
                .underlying_black_vol_ts
                .black_variance_time(t, self.strike, true)?;
            (var_s / t_safe).max(0.0).sqrt()
        };

        let sigma_fx: Volatility = if t == 0.0 {
            self.exch_rate_black_vol_ts
                .black_vol_time(0.0, self.exch_rate_atm_level, true)?
        } else {
            let var_fx = self.exch_rate_black_vol_ts.black_variance_time(
                t,
                self.exch_rate_atm_level,
                true,
            )?;
            (var_fx / t_safe).max(0.0).sqrt()
        };

        Ok(d_1 + (r_d - r_f) + self.correlation * sigma_s * sigma_fx)
    }
}

impl Extrapolator for QuantoTermStructure {
    fn enable_extrapolation(&mut self) {
        self.allows_extrapolation = true;
    }

    fn disable_extrapolation(&mut self) {
        self.allows_extrapolation = false;
    }

    fn allows_extrapolation(&self) -> bool {
        self.allows_extrapolation
    }
}

impl TermStructure for QuantoTermStructure {
    fn day_counter(&self) -> &DayCounter {
        self.underlying_dividend_ts.day_counter()
    }

    fn reference_date(&self) -> Date {
        self.underlying_dividend_ts.reference_date()
    }

    fn max_date(&self) -> Date {
        let mut d = self.underlying_dividend_ts.max_date();
        d = d.min(self.risk_free_ts.max_date());
        d = d.min(self.foreign_risk_free_ts.max_date());
        d = d.min(self.underlying_black_vol_ts.max_date());
        d = d.min(self.exch_rate_black_vol_ts.max_date());
        d
    }

    fn calendar(&self) -> &Calendar {
        self.underlying_dividend_ts.calendar()
    }

    fn settlement_days(&self) -> Option<Natural> {
        self.underlying_dividend_ts.settlement_days()
    }
}

impl YieldTermStructure for QuantoTermStructure {
    fn discount_impl(&self, t: Time) -> Result<DiscountFactor> {
        if t == 0.0 {
            Ok(1.0)
        } else {
            Ok((-self.zero_yield_impl(t)? * t).exp())
        }
    }
}

/// Abstract pricer for [`EquityCashFlow`].
pub trait EquityCashFlowPricer: Send + Sync {
    /// Compute the cash flow amount for the given equity cash flow.
    fn price(&self, cashflow: &EquityCashFlow, eval_date: Date) -> Result<Real>;
}

/// Pricer for an [`EquityCashFlow`] with quanto adjustment
/// (C++ `ql/cashflows/equitycashflow.hpp`).
#[derive(Clone)]
pub struct EquityQuantoCashFlowPricer {
    quanto_currency_term_structure: Option<Arc<dyn YieldTermStructure>>,
    equity_vol: Option<Arc<dyn BlackVolTermStructure>>,
    fx_vol: Option<Arc<dyn BlackVolTermStructure>>,
    correlation: Option<Arc<dyn Quote>>,
}

impl std::fmt::Debug for EquityQuantoCashFlowPricer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EquityQuantoCashFlowPricer")
            .field(
                "has_quanto_ts",
                &self.quanto_currency_term_structure.is_some(),
            )
            .field("has_equity_vol", &self.equity_vol.is_some())
            .field("has_fx_vol", &self.fx_vol.is_some())
            .field(
                "correlation",
                &self.correlation.as_ref().and_then(|q| q.value().ok()),
            )
            .finish_non_exhaustive()
    }
}

impl EquityQuantoCashFlowPricer {
    /// Create a new [`EquityQuantoCashFlowPricer`].
    pub fn new(
        quanto_currency_term_structure: Arc<dyn YieldTermStructure>,
        equity_vol: Arc<dyn BlackVolTermStructure>,
        fx_vol: Arc<dyn BlackVolTermStructure>,
        correlation: Real,
    ) -> Self {
        Self {
            quanto_currency_term_structure: Some(quanto_currency_term_structure),
            equity_vol: Some(equity_vol),
            fx_vol: Some(fx_vol),
            correlation: Some(Arc::new(SimpleQuote::new(correlation))),
        }
    }

    /// Create an [`EquityQuantoCashFlowPricer`] from optional market data handles,
    /// validating completeness during pricing (mirroring C++ QuantLib handle validation).
    pub fn from_handles(
        quanto_currency_term_structure: Option<Arc<dyn YieldTermStructure>>,
        equity_vol: Option<Arc<dyn BlackVolTermStructure>>,
        fx_vol: Option<Arc<dyn BlackVolTermStructure>>,
        correlation: Option<Arc<dyn Quote>>,
    ) -> Self {
        Self {
            quanto_currency_term_structure,
            equity_vol,
            fx_vol,
            correlation,
        }
    }

    /// Return the quanto currency interest-rate term structure, if set.
    pub fn quanto_currency_term_structure(&self) -> Option<&Arc<dyn YieldTermStructure>> {
        self.quanto_currency_term_structure.as_ref()
    }

    /// Return the equity volatility term structure, if set.
    pub fn equity_vol(&self) -> Option<&Arc<dyn BlackVolTermStructure>> {
        self.equity_vol.as_ref()
    }

    /// Return the FX volatility term structure, if set.
    pub fn fx_vol(&self) -> Option<&Arc<dyn BlackVolTermStructure>> {
        self.fx_vol.as_ref()
    }

    /// Return the correlation quote, if set.
    pub fn correlation_quote(&self) -> Option<&Arc<dyn Quote>> {
        self.correlation.as_ref()
    }

    /// Return the correlation between equity and FX rate (or `0.0` if missing/invalid).
    pub fn correlation(&self) -> Real {
        self.correlation
            .as_ref()
            .and_then(|q| q.value().ok())
            .unwrap_or(0.0)
    }
}

impl EquityCashFlowPricer for EquityQuantoCashFlowPricer {
    fn price(&self, cashflow: &EquityCashFlow, eval_date: Date) -> Result<Real> {
        let quanto_ts = self
            .quanto_currency_term_structure
            .as_ref()
            .ok_or_else(|| {
                QlError::MissingData(
                    "Quanto currency term structure handle cannot be empty.".into(),
                )
            })?;
        let equity_vol = self.equity_vol.as_ref().ok_or_else(|| {
            QlError::MissingData("Equity volatility term structure handle cannot be empty.".into())
        })?;
        let fx_vol = self.fx_vol.as_ref().ok_or_else(|| {
            QlError::MissingData("FX volatility term structure handle cannot be empty.".into())
        })?;
        let correlation_quote = self
            .correlation
            .as_ref()
            .ok_or_else(|| QlError::MissingData("Correlation handle cannot be empty.".into()))?;

        ql_require!(
            quanto_ts.reference_date() == equity_vol.reference_date()
                && equity_vol.reference_date() == fx_vol.reference_date(),
            "Quanto currency term structure, equity and FX volatility need to have the same reference date."
        );

        let equity_index = cashflow.equity_index();
        let today = eval_date;

        if cashflow.fixing_date() <= today {
            return cashflow.plain_amount(eval_date);
        }

        let correlation_val = correlation_quote.value()?;
        let base_fixing = cashflow.base_fixing(eval_date)?;
        let spot_quote = equity_index.spot().ok_or_else(|| {
            QlError::MissingData("Equity index spot quote cannot be empty.".into())
        })?;
        let spot_val = spot_quote.value()?;
        ql_require!(
            spot_val.is_finite() && spot_val > 0.0,
            "Equity spot must be positive"
        );

        let foreign_rf = equity_index
            .equity_interest_rate_curve()
            .ok_or_else(|| {
                QlError::MissingData("Equity index interest rate curve cannot be empty.".into())
            })?
            .clone();

        let eq_div: Arc<dyn YieldTermStructure> = match equity_index.equity_dividend_curve() {
            Some(c) => Arc::clone(c),
            None => Arc::new(FlatForward::continuous(
                foreign_rf.reference_date(),
                0.0,
                foreign_rf.day_counter().clone(),
            )?),
        };

        let strike = if cashflow.base_date() > today {
            spot_val
        } else {
            base_fixing
        };

        let quanto_div_ts = Arc::new(QuantoTermStructure::new(
            eq_div,
            Arc::clone(quanto_ts),
            foreign_rf,
            Arc::clone(equity_vol),
            strike,
            Arc::clone(fx_vol),
            1.0,
            correlation_val,
            spot_val,
        ));

        let quanto_index = equity_index.clone_with(
            Some(Arc::clone(quanto_ts)),
            Some(quanto_div_ts),
            Some(Arc::clone(spot_quote)),
        );

        let fixing_date = cashflow.fixing_date();
        let i0 = base_fixing;
        let i1 = quanto_index.fixing(fixing_date, eval_date, false)?;
        let growth = if cashflow.growth_only() {
            i1 / i0 - 1.0
        } else {
            i1 / i0
        };
        Ok(cashflow.notional() * growth)
    }
}

/// Cash flow paying the return (or level) of an [`EquityIndex`]
/// (C++ `ql/cashflows/equitycashflow.hpp`).
pub struct EquityCashFlow {
    notional: Real,
    equity_index: Arc<EquityIndex>,
    base_date: Date,
    fixing_date: Date,
    payment_date: Date,
    growth_only: bool,
    pricer: RwLock<Option<Arc<dyn EquityCashFlowPricer>>>,
}

impl std::fmt::Debug for EquityCashFlow {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EquityCashFlow")
            .field("notional", &self.notional)
            .field("base_date", &self.base_date)
            .field("fixing_date", &self.fixing_date)
            .field("payment_date", &self.payment_date)
            .field("growth_only", &self.growth_only)
            .finish_non_exhaustive()
    }
}

impl EquityCashFlow {
    /// Create a new [`EquityCashFlow`].
    ///
    /// Matches C++ validation: `fixing_date` cannot fall before `base_date`.
    pub fn new(
        notional: Real,
        equity_index: Arc<EquityIndex>,
        base_date: Date,
        fixing_date: Date,
        payment_date: Date,
        growth_only: bool,
    ) -> Result<Self> {
        ql_require!(
            fixing_date >= base_date,
            "Fixing date cannot fall before base date."
        );
        Ok(Self {
            notional,
            equity_index,
            base_date,
            fixing_date,
            payment_date,
            growth_only,
            pricer: RwLock::new(None),
        })
    }

    /// Return the notional amount.
    pub fn notional(&self) -> Real {
        self.notional
    }

    /// Return the underlying [`EquityIndex`].
    pub fn equity_index(&self) -> &Arc<EquityIndex> {
        &self.equity_index
    }

    /// Return the base fixing date.
    pub fn base_date(&self) -> Date {
        self.base_date
    }

    /// Return the final fixing date.
    pub fn fixing_date(&self) -> Date {
        self.fixing_date
    }

    /// Return whether only growth (`I(T)/I(0) - 1`) is paid.
    pub fn growth_only(&self) -> bool {
        self.growth_only
    }

    /// Attach an [`EquityCashFlowPricer`].
    pub fn set_pricer(&self, pricer: Option<Arc<dyn EquityCashFlowPricer>>) {
        if let Ok(mut guard) = self.pricer.write() {
            *guard = pricer;
        }
    }

    /// Builder method attaching a pricer.
    pub fn with_pricer(self, pricer: Arc<dyn EquityCashFlowPricer>) -> Self {
        self.set_pricer(Some(pricer));
        self
    }

    /// Return the attached pricer, if any.
    pub fn pricer(&self) -> Option<Arc<dyn EquityCashFlowPricer>> {
        self.pricer.read().ok().and_then(|g| g.clone())
    }

    /// Return the base fixing.
    pub fn base_fixing(&self, eval_date: Date) -> Result<Real> {
        self.equity_index.fixing(self.base_date, eval_date, false)
    }

    /// Return the unadjusted (non-quanto) fixing at the fixing date.
    pub fn index_fixing(&self, eval_date: Date) -> Result<Real> {
        self.equity_index.fixing(self.fixing_date, eval_date, false)
    }

    /// Compute the cash flow amount without any attached pricer.
    pub fn plain_amount(&self, eval_date: Date) -> Result<Real> {
        let i0 = self.base_fixing(eval_date)?;
        let i1 = self.index_fixing(eval_date)?;
        ql_require!(i0 != 0.0, "base fixing cannot be zero");
        let growth = if self.growth_only {
            i1 / i0 - 1.0
        } else {
            i1 / i0
        };
        Ok(self.notional * growth)
    }
}

impl CashFlow for EquityCashFlow {
    fn date(&self) -> Date {
        self.payment_date
    }

    fn amount(&self, eval_date: Date) -> Result<Real> {
        let pricer = self.pricer();
        if let Some(p) = pricer {
            p.price(self, eval_date)
        } else {
            self.plain_amount(eval_date)
        }
    }

    fn as_equity_cashflow(&self) -> Option<&EquityCashFlow> {
        Some(self)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// Attach an [`EquityCashFlowPricer`] to every [`EquityCashFlow`] in `leg`.
#[expect(
    clippy::needless_pass_by_value,
    reason = "ergonomic shared pricer handle matching C++ ext::shared_ptr"
)]
pub fn set_equity_cashflow_pricer(
    leg: &[Arc<dyn CashFlow>],
    pricer: Arc<dyn EquityCashFlowPricer>,
) {
    for cf in leg {
        if let Some(eq) = cf.as_equity_cashflow() {
            eq.set_pricer(Some(Arc::clone(&pricer)));
        }
    }
}
