//! Default-probability term-structure trait, jump adjustment data, and
//! survival/hazard/density adapter traits matching
//! `ql/termstructures/defaulttermstructure.{hpp,cpp}` and
//! `ql/termstructures/credit/{survivalprobability,hazardrate,defaultdensity}structure.{hpp,cpp}`.

use crate::bootstrap::BootstrapHelper;
use crate::termstructure::TermStructure;
use rustingale_core::{Probability, QlError, Quote, Rate, Real, Result, Time, ql_require};
use rustingale_math::integrals::GaussChebyshevIntegration;
use rustingale_time::{Date, DayCounter, Month};
use std::cell::RefCell;
use std::sync::{Arc, OnceLock};

/// Finite-difference time step used for numerical differentiation of survival
/// probability in [`survival_probability_default_density_impl`].
const FINITE_DIFF_DT: Time = 0.0001;

/// Shared handle to a default-probability bootstrap helper
/// (`QuantLib::DefaultProbabilityHelper`).
pub type DefaultProbabilityHelper = Arc<dyn BootstrapHelper<dyn DefaultProbabilityTermStructure>>;

/// Returns a cached 48-point Gauss-Chebyshev quadrature rule matching
/// QuantLib C++ `GaussChebyshevIntegration(48)`.
fn gauss_chebyshev_48() -> Result<&'static GaussChebyshevIntegration> {
    static QUAD: OnceLock<GaussChebyshevIntegration> = OnceLock::new();
    if let Some(q) = QUAD.get() {
        return Ok(q);
    }
    let q = GaussChebyshevIntegration::new(48)?;
    let _ = QUAD.set(q);
    QUAD.get()
        .ok_or_else(|| QlError::InvalidOperation("failed to initialize quadrature".into()))
}

/// Integrates a fallible function `f` over `[0, t]` using 48-point Gauss-Chebyshev
/// quadrature, remapping `[-1, 1]` to `[0, t]`.
fn integrate_0_to_t<F>(t: Time, f: F) -> Result<Real>
where
    F: Fn(Time) -> Result<Real>,
{
    let quad = gauss_chebyshev_48()?;
    let err_cell: RefCell<Option<QlError>> = RefCell::new(None);
    let raw = quad.integrate(|x| {
        if err_cell.borrow().is_some() {
            return 0.0;
        }
        let arg = (x + 1.0) * t / 2.0;
        match f(arg) {
            Ok(v) => v,
            Err(e) => {
                *err_cell.borrow_mut() = Some(e);
                0.0
            }
        }
    });
    if let Some(e) = err_cell.into_inner() {
        return Err(e);
    }
    Ok(raw * t / 2.0)
}

/// Shared jump-date adjustment storage for default-probability term structures.
///
/// Mirrors `DefaultProbabilityTermStructure::setJumps` and jump handling in
/// `ql/termstructures/defaulttermstructure.cpp`, enforcing `0.0 < jump <= 1.0`.
#[derive(Clone, Default)]
pub(crate) struct DefaultJumpData {
    jumps: Vec<Arc<dyn Quote>>,
    jump_dates: Vec<Date>,
    jump_times: Vec<Time>,
}

impl std::fmt::Debug for DefaultJumpData {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DefaultJumpData")
            .field("n_jumps", &self.jumps.len())
            .field("jump_dates", &self.jump_dates)
            .field("jump_times", &self.jump_times)
            .finish()
    }
}

impl DefaultJumpData {
    /// Constructs `DefaultJumpData`, generating turn-of-year dates when
    /// `jump_dates` is empty and `jumps` is non-empty.
    pub(crate) fn new(
        jumps: Vec<Arc<dyn Quote>>,
        mut jump_dates: Vec<Date>,
        reference_date: Date,
        day_counter: &DayCounter,
    ) -> Result<Self> {
        let n_jumps = jumps.len();
        if jump_dates.is_empty() && n_jumps > 0 {
            let y = reference_date.year();
            jump_dates.reserve(n_jumps);
            for i in 0..n_jumps {
                jump_dates.push(Date::new(31, Month::December, y + i as i32)?);
            }
        } else {
            ql_require!(
                jump_dates.len() == n_jumps,
                "mismatch between number of jumps ({n_jumps}) and jump dates ({})",
                jump_dates.len()
            );
        }
        let jump_times = jump_dates
            .iter()
            .map(|&d| day_counter.year_fraction(reference_date, d))
            .collect();
        Ok(Self {
            jumps,
            jump_dates,
            jump_times,
        })
    }

    #[inline]
    pub(crate) fn jump_dates(&self) -> &[Date] {
        &self.jump_dates
    }

    #[inline]
    pub(crate) fn jump_times(&self) -> &[Time] {
        &self.jump_times
    }

    /// Evaluates the multiplicative survival-probability jump factor at time `t`.
    pub(crate) fn jump_effect(&self, t: Time) -> Result<Probability> {
        if self.jumps.is_empty() {
            return Ok(1.0);
        }
        let mut effect = 1.0;
        for (i, (&jt, q)) in self.jump_times.iter().zip(self.jumps.iter()).enumerate() {
            if jt > 0.0 && jt < t {
                let this_jump = q.value()?;
                ql_require!(
                    this_jump > 0.0 && this_jump <= 1.0,
                    "invalid jump #{} value: {this_jump}",
                    i + 1
                );
                effect *= this_jump;
            }
        }
        Ok(effect)
    }
}

/// Default-probability term structure (`QuantLib::DefaultProbabilityTermStructure`).
///
/// Implementations provide [`Self::survival_probability_impl`] and
/// [`Self::default_density_impl`], and optionally override [`Self::hazard_rate_impl`]
/// and jump accessors.
pub trait DefaultProbabilityTermStructure: TermStructure {
    /// The dates between which the hazard rate is constant, for curves built
    /// that way (a flat hazard rate: none; flat hazard rates or log-linear
    /// survival probabilities: the pillars); `None` for other curves. C++'s
    /// `IsdaCdsEngine` finds them by downcasting to the curve types it
    /// accepts.
    fn flat_hazard_nodes(&self) -> Option<Vec<Date>> {
        None
    }

    /// An owned copy of this curve as it stands, for helpers that price an
    /// instrument on it while it is being bootstrapped (C++ links a handle
    /// to the curve itself instead). `None` (the default) when the curve
    /// cannot be copied.
    fn snapshot(&self) -> Option<Arc<dyn DefaultProbabilityTermStructure>> {
        None
    }

    /// Calculates the unadjusted survival probability at year fraction `t`.
    ///
    /// Range checking has already been performed by [`Self::survival_probability_time`];
    /// implementations should assume extrapolation is required when `t > max_time`.
    fn survival_probability_impl(&self, t: Time) -> Result<Probability>;

    /// Calculates the default density at year fraction `t`.
    ///
    /// Range checking has already been performed by [`Self::default_density_time`];
    /// implementations should assume extrapolation is required when `t > max_time`.
    fn default_density_impl(&self, t: Time) -> Result<Real>;

    /// Calculates the instantaneous continuously compounded hazard rate at year fraction `t`.
    ///
    /// Defaults to `default_density(t, true) / survival_probability(t, true)` (or `0.0` when
    /// survival probability is zero), matching QuantLib C++.
    fn hazard_rate_impl(&self, t: Time) -> Result<Rate> {
        let s = self.survival_probability_time(t, true)?;
        if s == 0.0 {
            Ok(0.0)
        } else {
            Ok(self.default_density_time(t, true)? / s)
        }
    }

    /// Returns jump dates configured on this curve (empty by default).
    fn jump_dates(&self) -> &[Date] {
        &[]
    }

    /// Returns jump times configured on this curve (empty by default).
    fn jump_times(&self) -> &[Time] {
        &[]
    }

    /// Returns the multiplicative survival-probability jump factor at time `t` (`1.0` by default).
    fn jump_effect(&self, _t: Time) -> Result<Probability> {
        Ok(1.0)
    }

    /// Returns the survival probability from `reference_date` until `d`.
    fn survival_probability(&self, d: Date, extrapolate: bool) -> Result<Probability> {
        self.survival_probability_time(self.time_from_reference(d), extrapolate)
    }

    /// Returns the survival probability from `reference_date` until year fraction `t`.
    fn survival_probability_time(&self, t: Time, extrapolate: bool) -> Result<Probability> {
        self.check_range_time(t, extrapolate)?;
        let effect = self.jump_effect(t)?;
        Ok(effect * self.survival_probability_impl(t)?)
    }

    /// Returns the cumulative default probability from `reference_date` until `d`.
    fn default_probability(&self, d: Date, extrapolate: bool) -> Result<Probability> {
        Ok(1.0 - self.survival_probability(d, extrapolate)?)
    }

    /// Returns the cumulative default probability from `reference_date` until year fraction `t`.
    fn default_probability_time(&self, t: Time, extrapolate: bool) -> Result<Probability> {
        Ok(1.0 - self.survival_probability_time(t, extrapolate)?)
    }

    /// Returns the default probability between dates `d1` and `d2`.
    ///
    /// If `d1 < reference_date()`, the default probability before the reference date is
    /// treated as zero, matching QuantLib C++.
    fn default_probability_range(
        &self,
        d1: Date,
        d2: Date,
        extrapolate: bool,
    ) -> Result<Probability> {
        ql_require!(d1 <= d2, "initial date ({d1}) later than final date ({d2})");
        let p1 = if d1 < self.reference_date() {
            0.0
        } else {
            self.default_probability(d1, extrapolate)?
        };
        let p2 = self.default_probability(d2, extrapolate)?;
        Ok(p2 - p1)
    }

    /// Returns the default probability between times `t1` and `t2`.
    ///
    /// If `t1 < 0.0`, the default probability before `t = 0.0` is treated as zero,
    /// matching QuantLib C++.
    fn default_probability_time_range(
        &self,
        t1: Time,
        t2: Time,
        extrapolate: bool,
    ) -> Result<Probability> {
        ql_require!(t1 <= t2, "initial time ({t1}) later than final time ({t2})");
        let p1 = if t1 < 0.0 {
            0.0
        } else {
            self.default_probability_time(t1, extrapolate)?
        };
        let p2 = self.default_probability_time(t2, extrapolate)?;
        Ok(p2 - p1)
    }

    /// Returns the default density at date `d`.
    fn default_density(&self, d: Date, extrapolate: bool) -> Result<Real> {
        self.default_density_time(self.time_from_reference(d), extrapolate)
    }

    /// Returns the default density at year fraction `t`.
    fn default_density_time(&self, t: Time, extrapolate: bool) -> Result<Real> {
        self.check_range_time(t, extrapolate)?;
        self.default_density_impl(t)
    }

    /// Returns the continuously compounded instantaneous hazard rate at date `d`.
    fn hazard_rate(&self, d: Date, extrapolate: bool) -> Result<Rate> {
        self.hazard_rate_time(self.time_from_reference(d), extrapolate)
    }

    /// Returns the continuously compounded instantaneous hazard rate at year fraction `t`.
    fn hazard_rate_time(&self, t: Time, extrapolate: bool) -> Result<Rate> {
        self.check_range_time(t, extrapolate)?;
        self.hazard_rate_impl(t)
    }
}

/// Adapter trait for default-probability curves defined in terms of survival probability
/// (`QuantLib::SurvivalProbabilityStructure`).
///
/// Curves implementing `survival_probability_impl` can delegate
/// [`DefaultProbabilityTermStructure::default_density_impl`] to
/// [`survival_probability_default_density_impl`].
pub trait SurvivalProbabilityStructure: DefaultProbabilityTermStructure {}

/// Central-difference default-density helper for [`SurvivalProbabilityStructure`] implementors,
/// matching `QuantLib::SurvivalProbabilityStructure::defaultDensityImpl`.
pub fn survival_probability_default_density_impl<T: DefaultProbabilityTermStructure + ?Sized>(
    curve: &T,
    t: Time,
) -> Result<Real> {
    let t1 = (t - FINITE_DIFF_DT).max(0.0);
    let t2 = t + FINITE_DIFF_DT;
    let p1 = curve.survival_probability_impl(t1)?;
    let p2 = curve.survival_probability_impl(t2)?;
    Ok((p1 - p2) / (t2 - t1))
}

/// Adapter trait for default-probability curves defined in terms of hazard rates
/// (`QuantLib::HazardRateStructure`).
///
/// Curves implementing `hazard_rate_impl` can delegate
/// `survival_probability_impl` and `default_density_impl` to
/// [`hazard_rate_survival_probability_impl`] and [`hazard_rate_default_density_impl`].
pub trait HazardRateStructure: DefaultProbabilityTermStructure {}

/// Numerical-quadrature survival-probability helper for [`HazardRateStructure`] implementors,
/// matching `QuantLib::HazardRateStructure::survivalProbabilityImpl`.
pub fn hazard_rate_survival_probability_impl<T: DefaultProbabilityTermStructure + ?Sized>(
    curve: &T,
    t: Time,
) -> Result<Probability> {
    if t == 0.0 {
        return Ok(1.0);
    }
    let integral = integrate_0_to_t(t, |tau| curve.hazard_rate_impl(tau))?;
    Ok((-integral).exp())
}

/// Default-density helper `h(t) * S(t)` for [`HazardRateStructure`] implementors,
/// matching `QuantLib::HazardRateStructure::defaultDensityImpl`.
#[inline]
pub fn hazard_rate_default_density_impl<T: DefaultProbabilityTermStructure + ?Sized>(
    curve: &T,
    t: Time,
) -> Result<Real> {
    Ok(curve.hazard_rate_impl(t)? * curve.survival_probability_impl(t)?)
}

/// Adapter trait for default-probability curves defined in terms of default density
/// (`QuantLib::DefaultDensityStructure`).
///
/// Curves implementing `default_density_impl` can delegate
/// `survival_probability_impl` to [`default_density_survival_probability_impl`].
pub trait DefaultDensityStructure: DefaultProbabilityTermStructure {}

/// Numerical-quadrature survival-probability helper for [`DefaultDensityStructure`] implementors,
/// matching `QuantLib::DefaultDensityStructure::survivalProbabilityImpl`.
pub fn default_density_survival_probability_impl<T: DefaultProbabilityTermStructure + ?Sized>(
    curve: &T,
    t: Time,
) -> Result<Probability> {
    if t == 0.0 {
        return Ok(1.0);
    }
    let integral = integrate_0_to_t(t, |tau| curve.default_density_impl(tau))?;
    Ok((1.0 - integral).max(0.0))
}
