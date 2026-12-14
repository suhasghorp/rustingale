//! Analytic European option pricers for equity models with a Hull-White short rate:
//! `ql/pricingengines/vanilla/analyticbsmhullwhiteengine.{hpp,cpp}`,
//! `analytichestonhullwhiteengine.{hpp,cpp}` and `analytich1hwengine.{hpp,cpp}`.

use std::sync::{Arc, PoisonError, RwLock};

use num_complex::Complex64;
use rustingale_core::{OptionType, QL_EPSILON, Real, Result, Size, Time, ql_require};
use rustingale_math::functions::GammaFunction;
use rustingale_methods::stochastic_process::StochasticProcess1D;
use rustingale_termstructures::YieldTermStructure;
use rustingale_termstructures::black_formula::black_formula;
use rustingale_time::Date;

use super::analytic_pricers::{
    ComplexLogFormula, FourierIntegration, JumpAddOn, price_heston_vanilla,
};
use super::heston_model::HestonModel;
use super::heston_model_helper::HestonOptionPricer;
use crate::processes::GeneralizedBlackScholesProcess;
use crate::shortrate::HullWhite;

/// Variance of $\int_0^t x(s)\,ds$ for the Hull-White state $x$ with mean reversion
/// `a` and volatility `sigma`, with its low-`a` series limit.
fn hull_white_integrated_variance(a: Real, sigma: Real, t: Time) -> Real {
    if a * t > QL_EPSILON.powf(0.25) {
        sigma * sigma / (a * a)
            * (t + 2.0 / a * (-a * t).exp()
                - 1.0 / (2.0 * a) * (-2.0 * a * t).exp()
                - 3.0 / (2.0 * a))
    } else {
        sigma * sigma * t * t * t * (1.0 / 3.0 - 0.25 * a * t + 7.0 / 60.0 * a * a * t * t)
    }
}

/// European options on a Black-Scholes-Merton equity with a Hull-White short rate
/// correlated by `rho` (`QuantLib::AnalyticBSMHullWhiteEngine`; Brigo & Mercurio).
///
/// The stochastic rate adds a variance offset to the Black variance; the price is
/// then the Black formula on the process's curves. C++ builds a shifted volatility
/// surface and runs `AnalyticEuropeanEngine` (Phase 6) on it, which also yields the
/// Greeks; here the price and the total variance are exposed.
#[derive(Debug, Clone)]
pub struct AnalyticBsmHullWhitePricer {
    rho: Real,
    process: Arc<GeneralizedBlackScholesProcess>,
    model: Arc<HullWhite>,
}

impl AnalyticBsmHullWhitePricer {
    /// Pricer for `process` with short rate `model` and equity/short-rate
    /// correlation `equity_short_rate_correlation`.
    #[must_use]
    pub const fn new(
        equity_short_rate_correlation: Real,
        process: Arc<GeneralizedBlackScholesProcess>,
        model: Arc<HullWhite>,
    ) -> Self {
        Self {
            rho: equity_short_rate_correlation,
            process,
            model,
        }
    }

    /// Variance added to the Black variance up to `t` for equity volatility `eta`.
    #[must_use]
    pub fn variance_offset(&self, t: Time, eta: Real) -> Real {
        let (a, sigma, rho) = (self.model.a(), self.model.sigma(), self.rho);
        let mu = if a * t > QL_EPSILON.powf(0.25) {
            2.0 * rho * sigma * eta / a * (t - 1.0 / a * (1.0 - (-a * t).exp()))
        } else {
            rho * sigma * eta * t * t * (1.0 - a * t / 3.0 + a * a * t * t / 12.0)
        };
        hull_white_integrated_variance(a, sigma, t) + mu
    }

    /// Total Black variance, Hull-White offset included, of an option at `strike`
    /// expiring on `maturity`.
    ///
    /// # Errors
    /// Returns an error if the volatility surface cannot be evaluated.
    pub fn total_variance(&self, strike: Real, maturity: Date) -> Result<Real> {
        let r_ts = self.process.risk_free_rate();
        let t = r_ts
            .day_counter()
            .year_fraction(r_ts.reference_date(), maturity);
        let vol_ts = self.process.black_volatility();
        let eta = vol_ts.black_vol(maturity, strike, false)?;
        Ok(vol_ts.black_variance(maturity, strike, true)? + self.variance_offset(t, eta))
    }

    /// Price of a European option.
    ///
    /// # Errors
    /// Returns an error if the spot is not positive, or a curve, the volatility or
    /// the Black formula fails.
    pub fn npv(&self, option_type: OptionType, strike: Real, maturity: Date) -> Result<Real> {
        let spot = self.process.x0();
        ql_require!(spot > 0.0, "negative or null underlying given");
        let dr = self.process.risk_free_rate().discount(maturity, false)?;
        let dq = self.process.dividend_yield().discount(maturity, false)?;
        let variance = self.total_variance(strike, maturity)?;
        black_formula(
            option_type,
            strike,
            spot * dq / dr,
            variance.sqrt(),
            dr,
            0.0,
        )
    }
}

/// Heston-Hull-White add-on: the uncorrelated Hull-White rate's contribution.
struct HullWhiteAddOn {
    /// Half the integrated Hull-White variance to maturity.
    m: Real,
}

impl JumpAddOn for HullWhiteAddOn {
    fn add_on_term(&self, u: Real, _t: Time, j: Size) -> Complex64 {
        let m = self.m;
        Complex64::new(-m * u * u, u * (m - 2.0 * m * (j as Real - 1.0)))
    }
}

/// European options on a Heston equity with an uncorrelated Hull-White short rate
/// (`QuantLib::AnalyticHestonHullWhiteEngine`; in't Hout, Bierkens, van der Ploeg,
/// in't Panhuis).
#[derive(Debug, Clone)]
pub struct AnalyticHestonHullWhitePricer {
    heston: Arc<RwLock<HestonModel>>,
    hull_white: Arc<HullWhite>,
    integration: FourierIntegration,
}

impl AnalyticHestonHullWhitePricer {
    /// Pricer with Gauss-Laguerre quadrature of `integration_order` points (C++
    /// default `144`).
    #[must_use]
    pub const fn new(
        heston: Arc<RwLock<HestonModel>>,
        hull_white: Arc<HullWhite>,
        integration_order: Size,
    ) -> Self {
        Self {
            heston,
            hull_white,
            integration: FourierIntegration::GaussLaguerre(integration_order),
        }
    }

    /// Pricer with adaptive Gauss-Lobatto quadrature.
    #[must_use]
    pub const fn with_gauss_lobatto(
        heston: Arc<RwLock<HestonModel>>,
        hull_white: Arc<HullWhite>,
        rel_tolerance: Real,
        max_evaluations: Size,
    ) -> Self {
        Self {
            heston,
            hull_white,
            integration: FourierIntegration::GaussLobatto {
                rel_tolerance: Some(rel_tolerance),
                abs_tolerance: None,
                max_evaluations,
            },
        }
    }

    fn add_on(&self, tau: Time) -> HullWhiteAddOn {
        HullWhiteAddOn {
            m: 0.5
                * hull_white_integrated_variance(self.hull_white.a(), self.hull_white.sigma(), tau),
        }
    }

    fn price(
        &self,
        option_type: OptionType,
        strike: Real,
        tau: Time,
        add_on: &dyn JumpAddOn,
    ) -> Result<Real> {
        let g = self.heston.read().unwrap_or_else(PoisonError::into_inner);
        let p = g.process();
        let dr = p.risk_free_rate().discount_time(tau, false)?;
        let dq = p.dividend_yield().discount_time(tau, false)?;
        price_heston_vanilla(
            g.kappa(),
            g.theta(),
            g.sigma(),
            g.rho(),
            g.v0(),
            p.s0().value()?,
            dr,
            dq,
            strike,
            tau,
            option_type,
            ComplexLogFormula::Gatheral,
            &self.integration,
            1e-25,
            -0.5,
            add_on,
        )
    }
}

impl HestonOptionPricer for AnalyticHestonHullWhitePricer {
    fn risk_free_rate(&self) -> Arc<dyn YieldTermStructure> {
        let model = self.heston.read().unwrap_or_else(PoisonError::into_inner);
        Arc::clone(model.process().risk_free_rate())
    }

    fn npv(
        &self,
        option_type: OptionType,
        strike: Real,
        _maturity_date: Date,
        tau: Time,
    ) -> Result<Real> {
        self.price(option_type, strike, tau, &self.add_on(tau))
    }
}

/// H1-HW add-on: the Hull-White term plus the equity/short-rate correlation term
/// of the H1-HW approximation (`AnalyticH1HWEngine::Fj_Helper`).
struct H1HwAddOn {
    hull_white: HullWhiteAddOn,
    /// Hull-White mean reversion and volatility.
    lambda: Real,
    eta: Real,
    rho_sr: Real,
    term: Time,
    /// Coefficients of the approximation $E[\sqrt{v_t}] \approx a + b e^{-ct}$.
    a: Real,
    b: Real,
    c: Real,
}

impl H1HwAddOn {
    fn new(heston: &HestonModel, hull_white: &HullWhite, rho_sr: Real, term: Time) -> Result<Self> {
        let (v0, kappa, theta, gamma) =
            (heston.v0(), heston.kappa(), heston.theta(), heston.sigma());
        let gamma2 = gamma * gamma;
        let d = 4.0 * kappa * theta / gamma2;
        let c_t = |t: Time| gamma2 / (4.0 * kappa) * (1.0 - (-kappa * t).exp());
        let lambda_t =
            |t: Time| 4.0 * kappa * v0 * (-kappa * t).exp() / (gamma2 * (1.0 - (-kappa * t).exp()));

        let (a, b, c) = if 8.0 * kappa * theta / gamma2 > 1.0 {
            let lambda_approx = (c_t(1.0) * (lambda_t(1.0) - 1.0)
                + c_t(1.0) * d * (1.0 + 1.0 / (2.0 * (d + lambda_t(1.0)))))
            .sqrt();
            let a = (theta - gamma2 / (8.0 * kappa)).sqrt();
            let b = v0.sqrt() - a;
            (a, b, -((lambda_approx - a) / b).ln())
        } else {
            let g = GammaFunction;
            let a = (gamma2 / (2.0 * kappa)).sqrt()
                * (g.log_value(Real::midpoint(d, 1.0))? - g.log_value(0.5 * d)?).exp();
            let (t1, t2) = (0.0, 1.0 / kappa);
            let lambda_t1 = v0.sqrt();
            let lambda_t2 = expected_sqrt_variance(d, c_t(t2), lambda_t(t2))?;
            let c = ((lambda_t2 - a) / (lambda_t1 - a)).ln() / (t1 - t2);
            (a, (c * t1).exp() * (lambda_t1 - a), c)
        };
        Ok(Self {
            hull_white: HullWhiteAddOn {
                m: 0.5 * hull_white_integrated_variance(hull_white.a(), hull_white.sigma(), term),
            },
            lambda: hull_white.a(),
            eta: hull_white.sigma(),
            rho_sr,
            term,
            a,
            b,
            c,
        })
    }
}

/// $E[\sqrt{v_t}]$ from the non-central chi-square series
/// (`AnalyticH1HWEngine::Fj_Helper::Lambda`).
fn expected_sqrt_variance(d: Real, c: Real, lambda: Real) -> Result<Real> {
    let g = GammaFunction;
    let max_iter = 1000;
    let mut sum = 0.0;
    let mut i = 0;
    loop {
        let k = Real::from(i);
        let s = (k * (0.5 * lambda).ln() + g.log_value(Real::midpoint(1.0, d) + k)?
            - g.log_value(k + 1.0)?
            - g.log_value(0.5 * d + k)?)
        .exp();
        sum += s;
        i += 1;
        if s <= Real::from(f32::EPSILON) || i >= max_iter {
            break;
        }
    }
    ql_require!(i < max_iter, "can not calculate Lambda");
    Ok(sum * (2.0 * c).sqrt() * (-0.5 * lambda).exp())
}

impl JumpAddOn for H1HwAddOn {
    fn add_on_term(&self, u: Real, t: Time, j: Size) -> Complex64 {
        let (a, b, c, lambda, term) = (self.a, self.b, self.c, self.lambda, self.term);
        let i4 = -1.0 / lambda
            * Complex64::new(u * u, if j == 1 { -u } else { u })
            * (b / c * (1.0 - (-c * term).exp())
                + a * term
                + a / lambda * ((-lambda * term).exp() - 1.0)
                + b / (c - lambda) * (-c * term).exp() * (1.0 - (-term * (lambda - c)).exp()));
        self.hull_white.add_on_term(u, t, j) + self.eta * self.rho_sr * i4
    }
}

/// European options on a Heston equity with a Hull-White short rate correlated with
/// the equity by `rho_sr >= 0`, in the H1-HW approximation
/// (`QuantLib::AnalyticH1HWEngine`; Grzelak & Oosterlee).
#[derive(Debug, Clone)]
pub struct AnalyticH1HwPricer {
    base: AnalyticHestonHullWhitePricer,
    rho_sr: Real,
}

impl AnalyticH1HwPricer {
    /// Pricer with Gauss-Laguerre quadrature of `integration_order` points (C++
    /// default `144`).
    ///
    /// # Errors
    /// Returns an error if `rho_sr` is negative, for which the Fourier integration
    /// is not stable.
    pub fn new(
        heston: Arc<RwLock<HestonModel>>,
        hull_white: Arc<HullWhite>,
        rho_sr: Real,
        integration_order: Size,
    ) -> Result<Self> {
        Self::checked(
            AnalyticHestonHullWhitePricer::new(heston, hull_white, integration_order),
            rho_sr,
        )
    }

    /// Pricer with adaptive Gauss-Lobatto quadrature.
    ///
    /// # Errors
    /// Returns an error if `rho_sr` is negative (C++ checks this only in the
    /// Gauss-Laguerre constructor).
    pub fn with_gauss_lobatto(
        heston: Arc<RwLock<HestonModel>>,
        hull_white: Arc<HullWhite>,
        rho_sr: Real,
        rel_tolerance: Real,
        max_evaluations: Size,
    ) -> Result<Self> {
        Self::checked(
            AnalyticHestonHullWhitePricer::with_gauss_lobatto(
                heston,
                hull_white,
                rel_tolerance,
                max_evaluations,
            ),
            rho_sr,
        )
    }

    fn checked(base: AnalyticHestonHullWhitePricer, rho_sr: Real) -> Result<Self> {
        ql_require!(
            rho_sr >= 0.0,
            "Fourier integration is not stable if the equity interest rate correlation is negative"
        );
        Ok(Self { base, rho_sr })
    }
}

impl HestonOptionPricer for AnalyticH1HwPricer {
    fn risk_free_rate(&self) -> Arc<dyn YieldTermStructure> {
        self.base.risk_free_rate()
    }

    fn npv(
        &self,
        option_type: OptionType,
        strike: Real,
        _maturity_date: Date,
        tau: Time,
    ) -> Result<Real> {
        let add_on = {
            let heston = self
                .base
                .heston
                .read()
                .unwrap_or_else(PoisonError::into_inner);
            H1HwAddOn::new(&heston, &self.base.hull_white, self.rho_sr, tau)?
        };
        self.base.price(option_type, strike, tau, &add_on)
    }
}
