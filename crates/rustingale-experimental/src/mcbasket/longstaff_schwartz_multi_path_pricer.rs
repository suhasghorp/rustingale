//! Least-squares pricer of path-dependent payoffs with early exercise
//! (`ql/experimental/mcbasket/longstaffschwartzmultipathpricer.{hpp,cpp}`).

use rustingale_core::{Real, Result, Size, ql_require};
use rustingale_math::Array;
use rustingale_math::linear_least_squares::GeneralLinearLeastSquares;
use rustingale_methods::montecarlo::{
    BasisFunction, LsmBasisSystem, MultiPath, PathPricer, PolynomialType,
};

use super::{PathCashFlows, PayoffOnPaths};

/// When to exercise at one fixing, among the paths that can.
#[derive(Debug, Clone, PartialEq)]
enum ExerciseRule {
    Never,
    Always,
    /// When the exercise value is above both the least that continuing was
    /// worth on the calibration paths and the regressed value of continuing.
    Regression {
        lower_bound: Real,
        coefficients: Array,
    },
}

/// Prices paths of an option that can be exercised at its fixings, with the
/// rule regressed on calibration paths
/// (`QuantLib::LongstaffSchwartzMultiPathPricer`).
///
/// Exercising at a fixing cancels the later payments, not the one at the
/// fixing. Where always or never exercising was worth more on average than
/// the regression's choice, the pricer does that instead.
pub struct LongstaffSchwartzMultiPathPricer {
    payoff: PayoffOnPaths,
    basis: Vec<BasisFunction<Array>>,
    /// One for each fixing but the last, where exercising gives the exercise
    /// value if positive.
    rules: Vec<ExerciseRule>,
}

impl std::fmt::Debug for LongstaffSchwartzMultiPathPricer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LongstaffSchwartzMultiPathPricer")
            .field("payoff", &self.payoff)
            .field("basis", &self.basis.len())
            .field("rules", &self.rules)
            .finish()
    }
}

impl LongstaffSchwartzMultiPathPricer {
    /// Pricer of `payoff` calibrated on the paths `visit_paths` shows to the
    /// closure it is given, regressing on polynomials up to
    /// `polynomial_order`.
    ///
    /// C++ first collects the paths it is asked to price, then is told to
    /// calibrate.
    ///
    /// # Errors
    /// Returns an error if there are no calibration paths, the polynomials
    /// are not defined everywhere (Legendre and Chebyshev of the first kind),
    /// or the payoff or the regression fails.
    pub fn calibrated(
        payoff: PayoffOnPaths,
        polynomial_order: Size,
        polynomial_type: PolynomialType,
        visit_paths: impl FnOnce(&mut dyn FnMut(&MultiPath) -> Result<()>) -> Result<()>,
    ) -> Result<Self> {
        ql_require!(
            !matches!(
                polynomial_type,
                PolynomialType::Legendre | PolynomialType::Chebyshev
            ),
            "insufficient polynomial type"
        );
        let dimension = payoff.payoff.basis_system_dimension();
        let basis =
            LsmBasisSystem::multi_path_basis_system(dimension, polynomial_order, polynomial_type)?;
        let mut paths = Vec::new();
        visit_paths(&mut |path| {
            let cash_flows = payoff.cash_flows(path)?;
            ql_require!(
                cash_flows
                    .states
                    .iter()
                    .flatten()
                    .all(|s| s.len() == dimension),
                "invalid size of basis system"
            );
            paths.push(cash_flows);
            Ok(())
        })?;
        ql_require!(!paths.is_empty(), "no calibration paths");
        let rules = calibrate(&paths, &payoff.discounts, &basis)?;
        Ok(Self {
            payoff,
            basis,
            rules,
        })
    }
}

impl PathPricer<MultiPath> for LongstaffSchwartzMultiPathPricer {
    fn price(&self, path: &MultiPath) -> Result<Real> {
        let cash_flows = self.payoff.cash_flows(path)?;
        let discounts = &self.payoff.discounts;
        let mut price = last_value(&cash_flows);
        for (i, rule) in self.rules.iter().enumerate().rev() {
            price *= discounts[i + 1] / discounts[i];
            if let Some(state) = &cash_flows.states[i] {
                let exercise = cash_flows.exercises[i];
                let exercised = match rule {
                    ExerciseRule::Never => false,
                    ExerciseRule::Always => true,
                    ExerciseRule::Regression {
                        lower_bound,
                        coefficients,
                    } => {
                        exercise > *lower_bound
                            && regressed(&self.basis, coefficients, state) < exercise
                    }
                };
                if exercised {
                    price = exercise;
                }
            }
            price += cash_flows.payments[i];
        }
        Ok(price * discounts[0])
    }
}

/// Value at the last fixing, where nothing is left to wait for.
fn last_value(cash_flows: &PathCashFlows) -> Real {
    let last = cash_flows.payments.len() - 1;
    let exercise = if cash_flows.states[last].is_some() {
        cash_flows.exercises[last].max(0.0)
    } else {
        0.0
    };
    exercise + cash_flows.payments[last]
}

/// The regressed value of continuing in `state`.
fn regressed(basis: &[BasisFunction<Array>], coefficients: &Array, state: &Array) -> Real {
    basis
        .iter()
        .zip(coefficients.iter())
        .map(|(function, coefficient)| coefficient * function(state))
        .sum()
}

/// The rules at all the fixings but the last, regressed backwards on `paths`.
fn calibrate(
    paths: &[PathCashFlows],
    discounts: &[Real],
    basis: &[BasisFunction<Array>],
) -> Result<Vec<ExerciseRule>> {
    let mut prices: Vec<Real> = paths.iter().map(last_value).collect();
    let mut rules = Vec::with_capacity(discounts.len() - 1);
    for i in (0..discounts.len() - 1).rev() {
        let discount = discounts[i + 1] / discounts[i];
        for price in &mut prices {
            *price *= discount;
        }
        let rule = calibrate_fixing(paths, i, &mut prices, basis)?;
        rules.push(rule);
        for (price, path) in prices.iter_mut().zip(paths) {
            *price += path.payments[i];
        }
    }
    rules.reverse();
    Ok(rules)
}

/// The rule at fixing `i`, given the `prices` of continuing on each path,
/// which become those of following the rule.
fn calibrate_fixing(
    paths: &[PathCashFlows],
    i: Size,
    prices: &mut [Real],
    basis: &[BasisFunction<Array>],
) -> Result<ExerciseRule> {
    // No point in exercising for less than continuing can be worth.
    let lower_bound = prices.iter().copied().fold(Real::INFINITY, Real::min);
    let (states, continuation): (Vec<&Array>, Vec<Real>) = paths
        .iter()
        .zip(&*prices)
        .filter(|(path, _)| path.exercises[i] > lower_bound)
        .filter_map(|(path, &price)| path.states[i].as_ref().map(|state| (state, price)))
        .unzip();
    let coefficients = if basis.len() <= states.len() {
        let functions: Vec<_> = basis
            .iter()
            .map(|function| move |state: &&Array| function(state))
            .collect();
        Some(
            GeneralLinearLeastSquares::new(&states, &continuation, &functions)?
                .coefficients()
                .clone(),
        )
    } else {
        None
    };

    // What exercising gives, on the paths where the regression says to.
    let optimized: Vec<Option<Real>> = paths
        .iter()
        .map(|path| {
            let exercise = path.exercises[i];
            let state = path.states[i].as_ref()?;
            let coefficients = coefficients.as_ref()?;
            (exercise > lower_bound && regressed(basis, coefficients, state) < exercise)
                .then_some(exercise)
        })
        .collect();
    let always = |path: &PathCashFlows| path.states[i].as_ref().map(|_| path.exercises[i]);

    let (mut sum_optimized, mut sum_never, mut sum_always) = (0.0, 0.0, 0.0);
    for ((path, &price), choice) in paths.iter().zip(&*prices).zip(&optimized) {
        sum_never += price;
        sum_always += always(path).unwrap_or(price);
        sum_optimized += choice.unwrap_or(price);
    }
    if sum_optimized >= sum_never && sum_optimized >= sum_always {
        for (price, choice) in prices.iter_mut().zip(optimized) {
            *price = choice.unwrap_or(*price);
        }
        Ok(coefficients.map_or(ExerciseRule::Never, |coefficients| {
            ExerciseRule::Regression {
                lower_bound,
                coefficients,
            }
        }))
    } else if sum_always > sum_never {
        for (price, path) in prices.iter_mut().zip(paths) {
            *price = always(path).unwrap_or(*price);
        }
        Ok(ExerciseRule::Always)
    } else {
        Ok(ExerciseRule::Never)
    }
}
