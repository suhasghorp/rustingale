//! Black volatilities implied by a Heston model
//! (`ql/termstructures/volatility/equityfx/hestonblackvolsurface.{hpp,cpp}`).

use std::sync::{Arc, PoisonError, RwLock};

use rustingale_core::{OptionType, QL_MAX_REAL, Rate, Real, Result, Time, Volatility};
use rustingale_math::interpolations::Extrapolator;
use rustingale_math::solvers1d::Brent;
use rustingale_termstructures::TermStructure;
use rustingale_termstructures::black_formula::black_formula;
use rustingale_termstructures::volatility::{BlackVolTermStructure, VolatilityTermStructure};
use rustingale_time::calendars::null_calendar::NullCalendar;
use rustingale_time::{BusinessDayConvention, Calendar, Date, DayCounter};

use super::heston_model_helper::HestonOptionPricer;
use super::{AnalyticHestonPricer, ComplexLogFormula, FourierIntegration, HestonModel};

/// The Black volatilities that reprice a Heston model's out-of-the-money
/// options (`QuantLib::HestonBlackVolSurface`): each is solved for with
/// Brent's method from the model's analytic price, starting at the
/// long-run volatility, which is also the answer where the price is not
/// positive.
///
/// The defaults are C++'s: the angled-contour formula and 160-point
/// Gauss-Laguerre quadrature.
pub struct HestonBlackVolSurface {
    model: Arc<RwLock<HestonModel>>,
    pricer: AnalyticHestonPricer,
    reference_date: Date,
    day_counter: DayCounter,
    calendar: Calendar,
}

impl std::fmt::Debug for HestonBlackVolSurface {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HestonBlackVolSurface")
            .field("reference_date", &self.reference_date)
            .finish_non_exhaustive()
    }
}

impl HestonBlackVolSurface {
    /// The surface of `model`, on its risk-free curve's reference date and
    /// day counter.
    ///
    /// # Errors
    /// Returns an error if the pricer cannot be configured.
    pub fn new(model: Arc<RwLock<HestonModel>>) -> Result<Self> {
        let pricer = AnalyticHestonPricer::with_formula(
            Arc::clone(&model),
            ComplexLogFormula::AngledContour,
            FourierIntegration::GaussLaguerre(160),
            1e-25,
            -0.5,
        )?;
        Self::with_pricer(model, pricer)
    }

    /// The surface priced by `pricer` (C++'s complex-log formula and
    /// integration arguments).
    ///
    /// # Errors
    /// Never, for now; kept fallible like [`Self::new`].
    pub fn with_pricer(
        model: Arc<RwLock<HestonModel>>,
        pricer: AnalyticHestonPricer,
    ) -> Result<Self> {
        let (reference_date, day_counter) = {
            let guard = model.read().unwrap_or_else(PoisonError::into_inner);
            let r_ts = guard.process().risk_free_rate();
            (r_ts.reference_date(), r_ts.day_counter().clone())
        };
        Ok(Self {
            model,
            pricer,
            reference_date,
            day_counter,
            calendar: Calendar::new(NullCalendar::new()),
        })
    }

    /// The forward and the risk-free discount factor at `t`.
    fn forward_and_discount(&self, t: Time) -> Result<(Real, Real)> {
        let guard = self.model.read().unwrap_or_else(PoisonError::into_inner);
        let process = guard.process();
        let df = process.risk_free_rate().discount_time(t, true)?;
        let forward = process.s0().value()? * process.dividend_yield().discount_time(t, true)? / df;
        Ok((forward, df))
    }
}

impl Extrapolator for HestonBlackVolSurface {
    fn enable_extrapolation(&mut self) {}

    fn disable_extrapolation(&mut self) {}

    fn allows_extrapolation(&self) -> bool {
        false
    }
}

impl TermStructure for HestonBlackVolSurface {
    fn day_counter(&self) -> &DayCounter {
        &self.day_counter
    }

    fn reference_date(&self) -> Date {
        self.reference_date
    }

    fn max_date(&self) -> Date {
        Date::max_date()
    }

    fn calendar(&self) -> &Calendar {
        &self.calendar
    }
}

impl VolatilityTermStructure for HestonBlackVolSurface {
    fn business_day_convention(&self) -> BusinessDayConvention {
        BusinessDayConvention::Following
    }

    fn min_strike(&self) -> Rate {
        0.0
    }

    fn max_strike(&self) -> Rate {
        QL_MAX_REAL
    }
}

impl BlackVolTermStructure for HestonBlackVolSurface {
    /// The forward; `None` if a curve or the spot cannot be read.
    fn atm_level(&self, t: Time) -> Option<Real> {
        self.forward_and_discount(t)
            .ok()
            .map(|(forward, _)| forward)
    }

    fn black_variance_impl(&self, t: Time, strike: Real) -> Result<Real> {
        let vol = self.black_vol_impl(t, strike)?;
        Ok(vol * vol * t)
    }

    fn black_vol_impl(&self, t: Time, strike: Real) -> Result<Volatility> {
        let (forward, df) = self.forward_and_discount(t)?;
        let option_type = if forward > strike {
            OptionType::Put
        } else {
            OptionType::Call
        };
        let npv = self
            .pricer
            .npv(option_type, strike, self.reference_date, t)?;
        let theta = self
            .model
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .theta();
        let guess = theta.sqrt();
        if npv <= 0.0 {
            return Ok(guess);
        }
        let mut solver = Brent::new();
        solver.set_max_evaluations(10_000);
        solver.solve_with_step(
            |vol| {
                black_formula(
                    option_type,
                    strike,
                    forward,
                    vol.max(0.0) * t.sqrt(),
                    df,
                    0.0,
                )
                .map_or(Real::NAN, |price| price - npv)
            },
            Real::EPSILON,
            guess,
            0.01,
        )
    }
}
