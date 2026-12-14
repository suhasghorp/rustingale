//! Generic traits connecting bootstrappable curves with bootstrap traits and solvers.

use crate::termstructure::TermStructure;
use rustingale_core::{Real, Result, Size, Time};
use rustingale_math::array::Array;
use rustingale_time::Date;

/// Curve interface required by [`IterativeBootstrap`](super::IterativeBootstrap),
/// [`LocalBootstrap`](super::LocalBootstrap), and [`GlobalBootstrap`](super::GlobalBootstrap).
///
/// Implementing this trait for yield, credit (default-probability), and inflation curves
/// allows the generic bootstrap algorithms in [`crate::bootstrap`] to be reused across all
/// term-structure domains.
pub trait BootstrappableCurve: TermStructure {
    /// Target trait-object type passed to [`BootstrapHelper::implied_quote`](super::BootstrapHelper::implied_quote)
    /// (for example `dyn YieldTermStructure`).
    type Target: ?Sized;

    /// Returns a view of this curve as `&Self::Target` for helper evaluation.
    fn as_target(&self) -> &Self::Target;

    /// Returns the bootstrap convergence accuracy configured on the curve.
    fn accuracy(&self) -> Real;

    /// Returns `true` if the underlying interpolator is global (depends on all nodes).
    fn interpolator_is_global(&self) -> bool;

    /// Returns the minimum number of nodes required by the underlying interpolator.
    fn interpolator_required_points(&self) -> Size;

    /// Returns the data-size adjustment for [`LocalBootstrap`](super::LocalBootstrap)
    /// (`1` for `ConvexMonotone`, `0` otherwise).
    fn interpolator_data_size_adjustment(&self) -> Size {
        0
    }

    /// Returns the current pillar dates.
    fn dates(&self) -> &[Date];

    /// Returns the current pillar times.
    fn times(&self) -> &[Time];

    /// Returns the current curve nodal values.
    fn data(&self) -> &[Real];

    /// Replaces the pillar dates, times, and nodal values on the curve.
    fn set_grid(&mut self, dates: Vec<Date>, times: Vec<Time>, data: Vec<Real>);

    /// Updates the nodal value at index `i` without rebuilding the grid.
    fn set_data_at(&mut self, i: usize, value: Real);

    /// Returns a mutable slice of the nodal values.
    fn data_mut(&mut self) -> &mut [Real];

    /// Sets the curve's maximum date.
    fn set_max_date(&mut self, max_date: Date);

    /// Initializes the interpolation on the first `len` points without calling `update`,
    /// falling back to `Linear` if `use_linear_fallback` is `true` and the curve's
    /// interpolator rejects the partial grid.
    fn setup_prefix_interpolation(&mut self, len: usize, use_linear_fallback: bool) -> Result<()>;

    /// Initializes local incremental interpolation on the first `len` points
    /// (used by [`LocalBootstrap`](super::LocalBootstrap)).
    fn setup_local_interpolation(
        &mut self,
        len: usize,
        localisation: Size,
        final_size: Size,
    ) -> Result<()> {
        let _ = (localisation, final_size);
        self.setup_prefix_interpolation(len, false)
    }

    /// Recomputes cached interpolation coefficients after nodal data updates.
    fn update_interpolation(&mut self) -> Result<()>;
}

/// Traits defining curve-specific initial values, guesses, bounds, and parameter
/// transforms for generic bootstrapping (`Discount`, `ZeroYield`, `ForwardRate`,
/// `SurvivalProbability`, `HazardRate`, `ZeroInflation`, etc.).
pub trait BootstrapTraits<C: BootstrappableCurve + ?Sized>: Send + Sync {
    /// Returns the initial pillar date (typically `curve.reference_date()` or base date).
    fn initial_date(&self, curve: &C) -> Date;

    /// Returns the initial nodal value at `dates[0]`.
    fn initial_value(&self, curve: &C) -> Real;

    /// Returns an initial guess for the `i`-th pillar (`i >= 1`).
    fn guess(
        &self,
        i: usize,
        curve: &C,
        valid_data: bool,
        first_alive_helper: usize,
    ) -> Result<Real>;

    /// Returns the lower bracket bound for the `i`-th pillar (`i >= 1`).
    fn min_value_after(
        &self,
        i: usize,
        curve: &C,
        valid_data: bool,
        first_alive_helper: usize,
    ) -> Real;

    /// Returns the upper bracket bound for the `i`-th pillar (`i >= 1`).
    fn max_value_after(
        &self,
        i: usize,
        curve: &C,
        valid_data: bool,
        first_alive_helper: usize,
    ) -> Real;

    /// Updates `data` at pillar `i` (and optionally `data[0]` when `i == 1`) with `value`.
    fn update_guess(&self, data: &mut [Real], value: Real, i: usize);

    /// Returns the maximum number of outer convergence iterations.
    fn max_iterations(&self) -> Size {
        100
    }

    /// Returns `true` if `GlobalBootstrap` should apply [`Self::transform_direct`] and
    /// [`Self::transform_inverse`] to map unconstrained optimizer parameters to curve values.
    fn has_transform(&self) -> bool {
        false
    }

    /// Maps an unconstrained optimizer coordinate `x` at pillar `i` to a curve value.
    fn transform_direct(&self, x: Real, _i: usize, _curve: &C) -> Real {
        x
    }

    /// Maps a curve value `x` at pillar `i` to an unconstrained optimizer coordinate.
    fn transform_inverse(&self, x: Real, _i: usize, _curve: &C) -> Result<Real> {
        Ok(x)
    }

    /// Computes an initial parameter vector `(guess, needs_transform)` for `GlobalBootstrap`.
    fn global_guess(&self, curve: &C, valid_data: bool) -> Result<(Array, bool)> {
        let n = curve.times().len().saturating_sub(1);
        let mut guess = Vec::with_capacity(n);
        let mut temp_data = curve.data().to_vec();
        for i in 1..=n {
            let g = self.guess(i, curve, valid_data, 0)?;
            self.update_guess(&mut temp_data, g, i);
            guess.push(temp_data[i]);
        }
        Ok((Array::from_vec(guess), true))
    }
}
