//! Monte Carlo engine for cat bonds
//! (`ql/experimental/catbonds/montecarlocatbondengine.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_core::{DiscountFactor, Real, Result, Size, ql_require};
use rustingale_instruments::{BondResults, Instrument, PricingEngine};
use rustingale_termstructures::YieldTermStructure;
use rustingale_time::Date;

use super::{CatBond, CatBondResults, CatRisk, NotionalPath};

/// Averages the discounted cash flows of a [`CatBond`] over the scenarios of
/// a [`CatRisk`] (`QuantLib::MonteCarloCatBondEngine`).
///
/// Each flow is paid on the notional left on its date; a coupon is not
/// prorated when the notional falls during its accrual, as in C++. The
/// events simulated are those from the settlement, or the issue date if
/// later, to the last flow.
///
/// Cash flows on the valuation date are excluded unless
/// [`Self::with_include_settlement_date_flows`] says otherwise.
#[derive(Clone)]
pub struct MonteCarloCatBondEngine {
    cat_risk: Arc<dyn CatRisk>,
    discount_curve: Arc<dyn YieldTermStructure>,
    evaluation_date: Date,
    include_settlement_date_flows: bool,
    max_paths: Size,
}

impl std::fmt::Debug for MonteCarloCatBondEngine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MonteCarloCatBondEngine")
            .field("evaluation_date", &self.evaluation_date)
            .field(
                "include_settlement_date_flows",
                &self.include_settlement_date_flows,
            )
            .field("max_paths", &self.max_paths)
            .finish_non_exhaustive()
    }
}

/// Averages over the paths.
#[derive(Default)]
struct Averages {
    value: Real,
    loss_probability: Real,
    exhaustion_probability: Real,
    expected_loss: Real,
}

impl MonteCarloCatBondEngine {
    /// C++'s fixed number of paths.
    pub const DEFAULT_MAX_PATHS: Size = 10_000;

    /// Engine drawing events from `cat_risk` and discounting on
    /// `discount_curve`.
    pub fn new(
        cat_risk: Arc<dyn CatRisk>,
        discount_curve: Arc<dyn YieldTermStructure>,
        evaluation_date: Date,
    ) -> Self {
        Self {
            cat_risk,
            discount_curve,
            evaluation_date,
            include_settlement_date_flows: false,
            max_paths: Self::DEFAULT_MAX_PATHS,
        }
    }

    /// Whether cash flows on the valuation date count.
    #[must_use]
    pub const fn with_include_settlement_date_flows(mut self, include: bool) -> Self {
        self.include_settlement_date_flows = include;
        self
    }

    /// The number of paths, if the risk has as many (C++ always takes
    /// 10000).
    #[must_use]
    pub const fn with_max_paths(mut self, max_paths: Size) -> Self {
        self.max_paths = max_paths;
        self
    }

    /// The discount curve.
    pub const fn discount_curve(&self) -> &Arc<dyn YieldTermStructure> {
        &self.discount_curve
    }

    /// The averages of the flows after `settlement`, discounted to it.
    fn averages(&self, cat_bond: &CatBond, settlement: Date) -> Result<Averages> {
        let curve = self.discount_curve.as_ref();
        let flows = cat_bond
            .bond()
            .cashflows()
            .iter()
            .filter(|cf| {
                !cf.has_occurred_on(
                    settlement,
                    self.evaluation_date,
                    Some(self.include_settlement_date_flows),
                    None,
                )
            })
            .map(|cf| {
                let date = cf.date();
                let discount: DiscountFactor = curve.discount(date, false)?;
                Ok((date, cf.amount(self.evaluation_date)? * discount))
            })
            .collect::<Result<Vec<_>>>()?;
        let Some(&(maturity, _)) = flows.last() else {
            return Ok(Averages::default());
        };
        let start = cat_bond
            .bond()
            .issue_date()
            .map_or(settlement, |issue| issue.max(settlement));
        let path_value = |path: &NotionalPath| -> Real {
            flows
                .iter()
                .map(|&(date, value)| value * path.notional_rate(date))
                .sum()
        };
        let risk_free_value = path_value(&NotionalPath::new());

        let mut sums = Averages::default();
        let mut paths: Size = 0;
        for events in self
            .cat_risk
            .simulation(start, maturity)?
            .take(self.max_paths)
        {
            let path = cat_bond.notional_risk().notional_path(&events?)?;
            let loss = path.loss();
            if loss > 0.0 {
                sums.value += path_value(&path);
                sums.loss_probability += 1.0;
                if loss >= 1.0 {
                    sums.exhaustion_probability += 1.0;
                }
                sums.expected_loss += loss;
            } else {
                sums.value += risk_free_value;
            }
            paths += 1;
        }
        ql_require!(
            paths > 0,
            "no scenario available for the period from {start} to {maturity}"
        );
        let n = paths as Real;
        Ok(Averages {
            value: sums.value / (n * curve.discount(settlement, false)?),
            loss_probability: sums.loss_probability / n,
            exhaustion_probability: sums.exhaustion_probability / n,
            expected_loss: sums.expected_loss / n,
        })
    }
}

impl PricingEngine<CatBond> for MonteCarloCatBondEngine {
    type Results = CatBondResults;

    /// The value, settlement value and loss statistics, the latter for the
    /// events from the valuation date on.
    ///
    /// # Errors
    /// Returns an error if a flow cannot be valued, or the risk has no
    /// scenario for the life of the bond (C++ divides by zero).
    fn calculate(&self, cat_bond: &CatBond) -> Result<CatBondResults> {
        let valuation_date = self.discount_curve.reference_date();
        let (averages, settlement_value) = if cat_bond.is_expired(self.evaluation_date)? {
            (Averages::default(), 0.0)
        } else {
            let averages = self.averages(cat_bond, valuation_date)?;
            let settlement_date = cat_bond.bond().settlement_date(self.evaluation_date)?;
            let settlement_value = if valuation_date == settlement_date {
                averages.value
            } else {
                self.averages(cat_bond, settlement_date)?.value
            };
            (averages, settlement_value)
        };
        Ok(CatBondResults {
            bond: BondResults {
                value: averages.value,
                settlement_value,
                valuation_date,
            },
            loss_probability: averages.loss_probability,
            exhaustion_probability: averages.exhaustion_probability,
            expected_loss: averages.expected_loss,
        })
    }
}
