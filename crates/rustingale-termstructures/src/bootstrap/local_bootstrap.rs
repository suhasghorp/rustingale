//! Localized term-structure bootstrapper matching
//! `ql/termstructures/localbootstrap.hpp`.

use crate::bootstrap::helper::{BootstrapHelper, sort_helpers_by_pillar};
use crate::bootstrap::iterative_bootstrap::format_ordinal;
use crate::bootstrap::traits::{BootstrapTraits, BootstrappableCurve};
use rustingale_core::{QlError, Real, Result, Size, ql_require};
use rustingale_math::array::Array;
use rustingale_math::optimization::{
    Constraint, CostFunction, EndCriteria, LevenbergMarquardt, NoConstraint, OptimizationMethod,
    PositiveConstraint, Problem,
};
use std::sync::Mutex;

/// Localized term-structure bootstrapper (`QuantLib::LocalBootstrap`).
///
/// Fits overlapping local segments using Levenberg-Marquardt so that each helper's
/// risk stays localized even with smoother global interpolators such as [`ConvexMonotone`](rustingale_math::interpolations::ConvexMonotone).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LocalBootstrap {
    localisation: Size,
    force_positive: bool,
    accuracy: Option<Real>,
}

impl Default for LocalBootstrap {
    fn default() -> Self {
        Self {
            localisation: 2,
            force_positive: true,
            accuracy: None,
        }
    }
}

impl LocalBootstrap {
    /// Creates a `LocalBootstrap` with default settings (`localisation = 2`, `force_positive = true`).
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates a `LocalBootstrap` with explicit parameters.
    pub const fn with_params(
        localisation: Size,
        force_positive: bool,
        accuracy: Option<Real>,
    ) -> Self {
        Self {
            localisation,
            force_positive,
            accuracy,
        }
    }

    /// Sets the number of local instruments solved simultaneously in each step.
    #[must_use]
    pub const fn with_localisation(mut self, localisation: Size) -> Self {
        self.localisation = localisation;
        self
    }

    /// Controls whether nodal parameters are constrained to be strictly positive.
    #[must_use]
    pub const fn with_force_positive(mut self, force_positive: bool) -> Self {
        self.force_positive = force_positive;
        self
    }

    /// Sets the accuracy override for Levenberg-Marquardt convergence.
    #[must_use]
    pub const fn with_accuracy(mut self, accuracy: Real) -> Self {
        self.accuracy = Some(accuracy);
        self
    }

    /// Bootstraps `curve` against `helpers` using `traits`.
    pub fn bootstrap<C, T, H>(&self, curve: &mut C, traits: &T, helpers: &mut [H]) -> Result<()>
    where
        C: BootstrappableCurve + ?Sized,
        T: BootstrapTraits<C> + ?Sized,
        H: BootstrapHelper<C::Target>,
    {
        let n_insts = helpers.len();
        let required_points = curve.interpolator_required_points();
        ql_require!(
            n_insts >= required_points,
            "not enough instruments: {n_insts} provided, {required_points} required"
        );
        ql_require!(
            n_insts > self.localisation,
            "not enough instruments: {n_insts} provided, {} required",
            self.localisation
        );

        sort_helpers_by_pillar(helpers);

        for i in 1..n_insts {
            let m1 = helpers[i - 1].pillar_date();
            let m2 = helpers[i].pillar_date();
            ql_require!(m1 != m2, "two instruments have the same pillar date ({m1})");
        }

        for (i, helper) in helpers.iter().enumerate() {
            if !helper.is_valid_quote() {
                return Err(QlError::InvalidQuote(format!(
                    "{} instrument (maturity: {}, pillar: {}) has an invalid quote",
                    format_ordinal(i + 1),
                    helper.maturity_date(),
                    helper.pillar_date()
                )));
            }
        }

        let initial_date = traits.initial_date(curve);
        let initial_val = traits.initial_value(curve);

        let mut dates = Vec::with_capacity(n_insts + 1);
        let mut times = Vec::with_capacity(n_insts + 1);
        let data = vec![initial_val; n_insts + 1];

        dates.push(initial_date);
        times.push(curve.time_from_reference(initial_date));
        let mut max_date = initial_date;
        for helper in helpers.iter() {
            let pillar = helper.pillar_date();
            let latest_rel = helper.latest_relevant_date();
            max_date = max_date.max(pillar).max(latest_rel);
            dates.push(pillar);
            times.push(curve.time_from_reference(pillar));
        }

        curve.set_grid(dates, times, data);
        curve.set_max_date(max_date);

        let accuracy = self.accuracy.unwrap_or_else(|| curve.accuracy());
        let mut solver = LevenbergMarquardt::new(accuracy, accuracy, accuracy, false);
        let end_criteria = EndCriteria::with_all(100, 10, 0.0, accuracy, 0.0)?;
        let pos_constraint = PositiveConstraint;
        let no_constraint = NoConstraint;
        let constraint: &dyn Constraint = if self.force_positive {
            &pos_constraint
        } else {
            &no_constraint
        };

        let data_adjust = curve.interpolator_data_size_adjustment();
        let mut i_inst = self.localisation - 1;

        while i_inst < n_insts {
            let initial_data_pt = i_inst + 1 - self.localisation + data_adjust;
            let start_len = self.localisation + 1 - data_adjust;
            let mut start_vec = Vec::with_capacity(start_len);
            for j in 0..(start_len - 1) {
                start_vec.push(curve.data()[initial_data_pt + j]);
            }
            let last_guess = if i_inst >= self.localisation {
                traits.guess(i_inst, curve, false, 0)?
            } else {
                curve.data()[0]
            };
            start_vec.push(last_guess);
            let start_array = Array::from_vec(start_vec);

            curve.setup_local_interpolation(i_inst + 2, self.localisation, n_insts + 1)?;

            let helper_start = i_inst + 1 - self.localisation;
            let helper_end = i_inst + 1;
            let local_helpers = &helpers[helper_start..helper_end];

            let end_type = {
                let curve_mutex = Mutex::new(&mut *curve);
                let cost = LocalCostFunction {
                    curve: &curve_mutex,
                    traits,
                    helpers: local_helpers,
                    initial_data_pt,
                    localisation: self.localisation,
                };
                let mut problem = Problem::new(&cost, constraint, start_array);
                solver.minimize(&mut problem, &end_criteria)?
            };

            ql_require!(
                EndCriteria::succeeded(end_type),
                "unable to strip curve to required accuracy: {end_type}"
            );

            i_inst += 1;
        }

        Ok(())
    }
}

struct LocalCostFunction<'a, C: ?Sized, T: ?Sized, H> {
    curve: &'a Mutex<&'a mut C>,
    traits: &'a T,
    helpers: &'a [H],
    initial_data_pt: usize,
    localisation: usize,
}

impl<C, T, H> CostFunction for LocalCostFunction<'_, C, T, H>
where
    C: BootstrappableCurve + ?Sized,
    T: BootstrapTraits<C> + ?Sized,
    H: BootstrapHelper<C::Target>,
{
    fn values(&self, x: &Array) -> Result<Array> {
        let mut curve = self
            .curve
            .lock()
            .map_err(|_| QlError::InvalidOperation("local bootstrap mutex poisoned".into()))?;
        for i in 0..x.len() {
            self.traits
                .update_guess(curve.data_mut(), x[i], self.initial_data_pt + i);
        }
        curve.update_interpolation()?;
        let mut penalties = Vec::with_capacity(self.localisation);
        for helper in self.helpers {
            penalties.push(helper.quote_error(curve.as_target())?);
        }
        Ok(Array::from_vec(penalties))
    }
}
