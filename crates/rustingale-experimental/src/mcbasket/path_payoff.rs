//! Payoffs that depend on the paths of several assets
//! (`ql/experimental/mcbasket/{pathpayoff,adaptedpathpayoff}.{hpp,cpp}`).

use std::fmt::Debug;
use std::sync::Arc;

use rustingale_core::{Real, Result, Size, ql_require};
use rustingale_math::{Array, Matrix};
use rustingale_termstructures::YieldTermStructure;

/// What a payoff gives at each fixing of one path.
#[derive(Debug, Clone, PartialEq)]
pub struct PathCashFlows {
    /// The payment made at each fixing, whether or not the option is
    /// exercised there.
    pub payments: Vec<Real>,
    /// What exercising at each fixing gives. It cancels the later payments,
    /// not the one at the fixing itself.
    pub exercises: Vec<Real>,
    /// The variables the value of not exercising at each fixing is regressed
    /// on; `None` where the option cannot be exercised (C++ leaves the array
    /// empty).
    pub states: Vec<Option<Array>>,
}

impl PathCashFlows {
    /// No payment and no exercise at any of `fixings`.
    pub fn new(fixings: Size) -> Self {
        Self {
            payments: vec![0.0; fixings],
            exercises: vec![0.0; fixings],
            states: vec![None; fixings],
        }
    }
}

/// Payments and exercise values of an option on the paths of several assets
/// (`QuantLib::PathPayoff`).
///
/// Implement [`AdaptedPathPayoff`] instead to be stopped from looking into
/// the future.
pub trait PathPayoff: Debug + Send + Sync {
    /// Number of variables in each state, for early exercise.
    fn basis_system_dimension(&self) -> Size;

    /// Fills `cash_flows`, given the price of each asset (row) at each
    /// fixing (column) and the risk-free curve as it will be at each fixing.
    ///
    /// Amounts are as of their fixing, not discounted.
    ///
    /// # Errors
    /// Returns an error if the payoff cannot be computed on the path.
    fn evaluate(
        &self,
        prices: &Matrix,
        forward_curves: &[Arc<dyn YieldTermStructure>],
        cash_flows: &mut PathCashFlows,
    ) -> Result<()>;
}

/// A [`PathPayoff`] that only uses what is known at each fixing
/// (`QuantLib::AdaptedPathPayoff`).
///
/// # Examples
/// ```
/// use rustingale_core::{Result, Size};
/// use rustingale_experimental::{AdaptedPathPayoff, AdaptedValuation};
///
/// /// Pays the lowest of the assets at each fixing.
/// #[derive(Debug)]
/// struct Lowest;
///
/// impl AdaptedPathPayoff for Lowest {
///     fn basis_system_dimension(&self) -> Size {
///         1
///     }
///
///     fn evaluate_adapted(&self, data: &mut AdaptedValuation<'_>) -> Result<()> {
///         for fixing in 0..data.fixings() {
///             let lowest = (0..data.assets())
///                 .map(|asset| data.price(fixing, asset))
///                 .fold(f64::INFINITY, f64::min);
///             data.set_payment(fixing, lowest)?;
///         }
///         Ok(())
///     }
/// }
/// ```
pub trait AdaptedPathPayoff: Debug + Send + Sync {
    /// Number of variables in each state, for early exercise.
    fn basis_system_dimension(&self) -> Size;

    /// Reads the path and sets the cash flows through `data`, going forward
    /// in time.
    ///
    /// # Errors
    /// Returns an error if the payoff cannot be computed, or it sets a cash
    /// flow after having read a later fixing.
    fn evaluate_adapted(&self, data: &mut AdaptedValuation<'_>) -> Result<()>;
}

impl<T: AdaptedPathPayoff> PathPayoff for T {
    fn basis_system_dimension(&self) -> Size {
        AdaptedPathPayoff::basis_system_dimension(self)
    }

    fn evaluate(
        &self,
        prices: &Matrix,
        forward_curves: &[Arc<dyn YieldTermStructure>],
        cash_flows: &mut PathCashFlows,
    ) -> Result<()> {
        self.evaluate_adapted(&mut AdaptedValuation {
            prices,
            forward_curves,
            cash_flows,
            latest_read: 0,
        })
    }
}

/// A path being valued, which remembers how far it was read
/// (`QuantLib::AdaptedPathPayoff::ValuationData`).
pub struct AdaptedValuation<'a> {
    prices: &'a Matrix,
    forward_curves: &'a [Arc<dyn YieldTermStructure>],
    cash_flows: &'a mut PathCashFlows,
    latest_read: Size,
}

impl std::fmt::Debug for AdaptedValuation<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AdaptedValuation")
            .field("prices", &self.prices)
            .field("cash_flows", &self.cash_flows)
            .field("latest_read", &self.latest_read)
            .finish_non_exhaustive()
    }
}

impl AdaptedValuation<'_> {
    /// Number of fixings.
    pub fn fixings(&self) -> Size {
        self.prices.columns()
    }

    /// Number of assets.
    pub fn assets(&self) -> Size {
        self.prices.rows()
    }

    /// The price of `asset` at `fixing`.
    ///
    /// # Panics
    /// Panics if there is no such fixing or asset.
    pub fn price(&mut self, fixing: Size, asset: Size) -> Real {
        self.latest_read = self.latest_read.max(fixing);
        self.prices[(asset, fixing)]
    }

    /// The risk-free curve as it will be at `fixing`.
    ///
    /// # Panics
    /// Panics if there is no such fixing.
    pub fn forward_curve(&mut self, fixing: Size) -> &Arc<dyn YieldTermStructure> {
        self.latest_read = self.latest_read.max(fixing);
        &self.forward_curves[fixing]
    }

    /// Pays `value` at `fixing`.
    ///
    /// # Errors
    /// Returns an error if a later fixing was read, or there is no such
    /// fixing.
    pub fn set_payment(&mut self, fixing: Size, value: Real) -> Result<()> {
        self.check_adapted(fixing)?;
        self.cash_flows.payments[fixing] = value;
        Ok(())
    }

    /// Lets the option be exercised at `fixing` for `value`, with the `state`
    /// to regress the value of continuing on.
    ///
    /// # Errors
    /// Returns an error if a later fixing was read, or there is no such
    /// fixing.
    pub fn set_exercise(&mut self, fixing: Size, value: Real, state: Array) -> Result<()> {
        self.check_adapted(fixing)?;
        self.cash_flows.exercises[fixing] = value;
        self.cash_flows.states[fixing] = Some(state);
        Ok(())
    }

    fn check_adapted(&self, fixing: Size) -> Result<()> {
        ql_require!(
            fixing >= self.latest_read,
            "not adapted payoff: looking into the future"
        );
        ql_require!(fixing < self.fixings(), "no fixing number {fixing}");
        Ok(())
    }
}
