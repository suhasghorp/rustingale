//! Vanilla swaps with counterparty risk
//! (`ql/pricingengines/swap/cvaswapengine.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_cashflows::IborCoupon;
use rustingale_core::{QlError, Rate, Real, Result, Volatility, ql_require};
use rustingale_instruments::{
    Instrument, InstrumentResults, PricingEngine, SwapResults, SwapType, Swaption, SwaptionResults,
    VanillaSwap,
};
use rustingale_termstructures::YieldTermStructure;
use rustingale_termstructures::credit::DefaultProbabilityTermStructure;
use rustingale_time::daycounters::Actual365Fixed;
use rustingale_time::{Date, DayCounter, Exercise, Period, TimeUnit};

use super::{DiscountingSwapEngine, MakeVanillaSwap};
use crate::swaption::BlackSwaptionEngine;

/// A shared engine pricing swaptions.
pub type SwaptionEngine = Arc<dyn PricingEngine<Swaption, Results = SwaptionResults> + Send + Sync>;

/// A party that may default, and the fraction recovered from it.
#[derive(Clone)]
struct Party {
    curve: Arc<dyn DefaultProbabilityTermStructure>,
    recovery_rate: Real,
}

/// Values vanilla swaps with the credit-valuation adjustment for a
/// counterparty that may default and, if its curve is given, for the
/// investor (`QuantLib::CounterpartyAdjSwapEngine`).
///
/// The exposure over each fixed period is a European swaption into the rest
/// of the swap, priced with any swaption engine; default and exposure are
/// independent. See D. Brigo and M. Masetti, *A Formula for Interest Rate
/// Swaps Valuation under Counterparty Risk in presence of Netting
/// Agreements* (2005).
///
/// As in C++, the swaptions are struck at the riskless fair rate and not at
/// the swap's own, so that the fair rate with the adjustment needs no
/// iteration: the value is a good one only for a swap near its fair rate.
/// C++ leaves the swap's floating spread out of the swaptions, though not
/// out of that strike; here it is in both.
#[derive(Clone)]
pub struct CounterpartyAdjSwapEngine {
    discount_curve: Arc<dyn YieldTermStructure>,
    swaption_engine: SwaptionEngine,
    counterparty: Party,
    investor: Option<Party>,
    evaluation_date: Date,
}

impl std::fmt::Debug for CounterpartyAdjSwapEngine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CounterpartyAdjSwapEngine")
            .field(
                "counterparty_recovery_rate",
                &self.counterparty.recovery_rate,
            )
            .field(
                "investor_recovery_rate",
                &self.investor.as_ref().map(|p| p.recovery_rate),
            )
            .field("evaluation_date", &self.evaluation_date)
            .finish_non_exhaustive()
    }
}

/// The value of a swap with its counterparty-risk adjustments.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct CounterpartyAdjSwapResults {
    /// The value, with the adjustments.
    pub value: Real,
    /// The fixed rate making the swap worth zero, with the adjustments.
    pub fair_rate: Rate,
    /// What the counterparty's possible default takes off the value.
    pub credit_adjustment: Real,
    /// What the investor's own possible default adds to the value.
    pub debit_adjustment: Real,
    /// The swap without default risk.
    pub riskless: SwapResults,
}

impl InstrumentResults for CounterpartyAdjSwapResults {
    fn npv(&self) -> Real {
        self.value
    }
}

impl CounterpartyAdjSwapEngine {
    /// An engine with `swaption_engine` giving the exposures, for a
    /// counterparty defaulting on `curve` with `recovery_rate`.
    ///
    /// `swaption_engine` should discount on `discount_curve` too.
    pub fn new(
        discount_curve: Arc<dyn YieldTermStructure>,
        swaption_engine: SwaptionEngine,
        curve: Arc<dyn DefaultProbabilityTermStructure>,
        recovery_rate: Real,
        evaluation_date: Date,
    ) -> Self {
        Self {
            discount_curve,
            swaption_engine,
            counterparty: Party {
                curve,
                recovery_rate,
            },
            investor: None,
            evaluation_date,
        }
    }

    /// An engine with the exposures at a constant Black volatility.
    pub fn with_black_volatility(
        discount_curve: Arc<dyn YieldTermStructure>,
        volatility: Volatility,
        curve: Arc<dyn DefaultProbabilityTermStructure>,
        recovery_rate: Real,
        evaluation_date: Date,
    ) -> Self {
        let swaptions = BlackSwaptionEngine::new(
            Arc::clone(&discount_curve),
            volatility,
            DayCounter::new(Actual365Fixed::new()),
            0.0,
            evaluation_date,
        );
        Self::new(
            discount_curve,
            Arc::new(swaptions),
            curve,
            recovery_rate,
            evaluation_date,
        )
    }

    /// Takes the investor's own default into account too.
    #[must_use]
    pub fn with_investor(
        mut self,
        curve: Arc<dyn DefaultProbabilityTermStructure>,
        recovery_rate: Real,
    ) -> Self {
        self.investor = Some(Party {
            curve,
            recovery_rate,
        });
        self
    }
}

impl PricingEngine<VanillaSwap> for CounterpartyAdjSwapEngine {
    type Results = CounterpartyAdjSwapResults;

    fn calculate(&self, swap: &VanillaSwap) -> Result<CounterpartyAdjSwapResults> {
        if swap.is_expired(self.evaluation_date)? {
            return Ok(CounterpartyAdjSwapResults::default());
        }
        let terms = swap.fixed_vs_floating();
        let nominal = terms.nominal()?;
        let riskless =
            DiscountingSwapEngine::new(Arc::clone(&self.discount_curve), self.evaluation_date)
                .calculate(swap)?;
        let (fixed_npv, floating_npv) = (
            riskless.leg_npv.first().copied().unwrap_or_default(),
            riskless.leg_npv.get(1).copied().unwrap_or_default(),
        );
        ql_require!(fixed_npv != 0.0, "the fixed leg is worth nothing");
        let riskless_fair_rate = -terms.fixed_rate() * floating_npv / fixed_npv;

        let index = terms
            .floating_leg()
            .first()
            .and_then(|cf| cf.as_any().downcast_ref::<IborCoupon>())
            .map(IborCoupon::ibor_index)
            .ok_or_else(|| {
                QlError::InvalidArgument("the floating leg must have Ibor coupons".into())
            })?;
        let pay_dates: Vec<Date> = terms.fixed_leg().iter().map(|cf| cf.date()).collect();
        let last = *pay_dates
            .last()
            .ok_or_else(|| QlError::InvalidArgument("no coupons in the swap".into()))?;

        // the value of an option, on `start`, to enter the rest of the swap
        let exposure = |start: Date, swap_type: SwapType| -> Result<Real> {
            let tenor = Period::new(last - start, TimeUnit::Days);
            let rest = MakeVanillaSwap::new(tenor, Arc::clone(index), self.evaluation_date)
                .with_fixed_rate(riskless_fair_rate)
                .with_floating_leg_spread(terms.spread())
                .with_type(swap_type)
                .with_nominal(nominal)
                .with_effective_date(start)
                .with_termination_date(last)
                .build()?;
            let option = Swaption::physical(rest, Exercise::european(start));
            Ok(self.swaption_engine.calculate(&option)?.value)
        };
        let reversed = match terms.swap_type() {
            SwapType::Payer => SwapType::Receiver,
            SwapType::Receiver => SwapType::Payer,
        };

        let (mut credit_adjustment, mut debit_adjustment) = (0.0, 0.0);
        let mut start = self.counterparty.curve.reference_date();
        for &end in pay_dates
            .iter()
            .skip_while(|&&d| d < self.counterparty.curve.reference_date())
        {
            let loss = |party: &Party| -> Result<Real> {
                Ok((1.0 - party.recovery_rate)
                    * party.curve.default_probability_range(start, end, false)?)
            };
            credit_adjustment += loss(&self.counterparty)? * exposure(start, terms.swap_type())?;
            if let Some(investor) = &self.investor {
                debit_adjustment += loss(investor)? * exposure(start, reversed)?;
            }
            start = end;
        }

        let adjustment = debit_adjustment - credit_adjustment;
        Ok(CounterpartyAdjSwapResults {
            value: riskless.value + adjustment,
            fair_rate: -terms.fixed_rate() * (floating_npv + adjustment) / fixed_npv,
            credit_adjustment,
            debit_adjustment,
            riskless,
        })
    }
}
