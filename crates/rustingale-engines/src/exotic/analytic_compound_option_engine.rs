//! Analytic engine for compound options
//! (`ql/pricingengines/exotic/analyticcompoundoptionengine.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_core::{Compounding, Real, Result, StrikedTypePayoff, ql_require};
use rustingale_instruments::{CompoundOption, OptionResults, PricingEngine};
use rustingale_math::distributions::{
    BivariateCumulativeNormalDistributionDr78 as Bivariate, CumulativeNormalDistribution,
    NormalDistribution,
};
use rustingale_math::solvers1d::Brent;
use rustingale_methods::stochastic_process::StochasticProcess1D;
use rustingale_models::processes::GeneralizedBlackScholesProcess;
use rustingale_termstructures::black_formula;
use rustingale_time::Frequency;

use crate::vanilla::expired_results;

/// Accuracy of the search for the critical spot.
const ACCURACY: Real = 1.0e-6;

/// Function evaluations allowed in that search.
const MAX_EVALUATIONS: usize = 1000;

/// Prices European options on European options in closed form
/// (`QuantLib::AnalyticCompoundOptionEngine`; Geske, 1979, as in Wystup,
/// "Foreign Exchange Risk").
///
/// The critical spot, at which the daughter is worth the mother's strike
/// at the mother's expiry, is found by Brent's method between 1e-6 and
/// 1000 daughter strikes, starting at the daughter strike. Value, delta,
/// gamma, vega and theta are given.
///
/// As in C++, the times are the process's times to the two expiries; the
/// discounts and rates are read at those times, the critical spot's
/// market at the time from today to today plus the days between the
/// expiries, and the daughter's volatility at the daughter strike while
/// the mother's is at the mother strike. These only matter on term
/// structures that are not flat.
///
/// An option whose own expiry is before the risk-free curve's reference
/// date is expired and worth nothing (C++ `OneAssetOption::setupExpired`).
/// Deviation: C++'s formulas give NaN or infinities when the mother expires
/// today or with the daughter; here both are errors.
#[derive(Debug, Clone)]
pub struct AnalyticCompoundOptionEngine {
    process: Arc<GeneralizedBlackScholesProcess>,
}

impl AnalyticCompoundOptionEngine {
    /// Engine on `process`.
    pub const fn new(process: Arc<GeneralizedBlackScholesProcess>) -> Self {
        Self { process }
    }
}

impl PricingEngine<CompoundOption> for AnalyticCompoundOptionEngine {
    type Results = OptionResults;

    #[expect(clippy::too_many_lines, reason = "C++'s formula, kept in one piece")]
    fn calculate(&self, option: &CompoundOption) -> Result<OptionResults> {
        let process = &self.process;
        let today = process.risk_free_rate().reference_date();
        let maturity_mother = option.mother_exercise().last_date()?;
        if maturity_mother < today {
            return Ok(expired_results());
        }
        let maturity_daughter = option.daughter_exercise().last_date()?;
        let (mother, daughter) = (option.mother_payoff(), option.daughter_payoff());
        let strike_daughter = daughter.strike();
        let strike_mother = mother.strike();
        ql_require!(strike_daughter > 0.0, "Daughter strike must be positive");
        ql_require!(strike_mother > 0.0, "Mother strike must be positive");
        let s = process.x0();
        ql_require!(s > 0.0, "negative or null underlying given");
        let residual_time_mother = process.time(maturity_mother)?;
        let residual_time_daughter = process.time(maturity_daughter)?;
        ql_require!(
            residual_time_mother > 0.0,
            "the compound option expires today: its formula is undefined"
        );
        ql_require!(
            residual_time_daughter > residual_time_mother,
            "the underlying option expires with the compound option: the formula is undefined"
        );
        let volatility = process.black_volatility();
        let risk_free = process.risk_free_rate();
        let dividend = process.dividend_yield();

        // the critical spot
        let help_maturity = today + (maturity_daughter - maturity_mother);
        let help_time = process.time(help_maturity)?;
        let help_std_dev =
            volatility.black_vol(help_maturity, strike_daughter, false)? * help_time.sqrt();
        let help_dividend = dividend.discount(help_maturity, false)?;
        let help_risk_free = risk_free.discount(help_maturity, false)?;
        let critical_value = |spot: Real| {
            let forward = spot * help_dividend / help_risk_free;
            // the arguments are valid: spot, discounts and strike positive
            black_formula(
                daughter.option_type(),
                strike_daughter,
                forward,
                help_std_dev,
                help_risk_free,
                0.0,
            )
            .map_or(Real::NAN, |value| value - strike_mother)
        };
        let mut solver = Brent::default();
        solver.set_max_evaluations(MAX_EVALUATIONS);
        let s_solved = solver.solve_with_bracket(
            critical_value,
            ACCURACY,
            strike_daughter,
            1.0e-6,
            strike_daughter * 1000.0,
        )?;

        let vol_daughter = volatility.black_vol(maturity_daughter, strike_daughter, false)?;
        let vol_mother = volatility.black_vol(maturity_mother, strike_mother, false)?;
        let std_dev_daughter = vol_daughter * residual_time_daughter.sqrt();
        let std_dev_mother = vol_mother * residual_time_mother.sqrt();
        let residual_time_between = residual_time_daughter - residual_time_mother;
        let dd_daughter = dividend.discount_time(residual_time_daughter, false)?;
        let rd_daughter = risk_free.discount_time(residual_time_daughter, false)?;
        let dd_mother = dividend.discount_time(residual_time_mother, false)?;
        let rd_mother = risk_free.discount_time(residual_time_mother, false)?;
        let dd_between = dividend.discount_time(residual_time_between, false)?;
        let rd_between = risk_free.discount_time(residual_time_between, false)?;

        // the critical spot as a return, as in Wystup's book
        let x = ((rd_mother * s_solved / (s * dd_mother)).ln()
            + 0.5 * std_dev_mother * std_dev_mother)
            / std_dev_mother;
        let d_plus = (s * dd_daughter / rd_daughter / strike_daughter).ln() / std_dev_daughter
            + 0.5 * std_dev_daughter;
        let d_minus = d_plus - std_dev_daughter;
        let std_dev_between = vol_daughter * residual_time_between.sqrt();
        let d_plus_between = (s_solved * dd_between / rd_between / strike_daughter).ln()
            / std_dev_between
            + 0.5 * std_dev_between;
        let e = (x * residual_time_daughter.sqrt() + residual_time_mother.sqrt() * d_minus)
            / residual_time_between.sqrt();

        let phi = daughter.option_type().sign();
        let w = mother.option_type().sign();
        let rho = (residual_time_mother / residual_time_daughter).sqrt();
        let n2 = Bivariate::new(w * rho)?;
        let cum = CumulativeNormalDistribution::standard();
        let norm = NormalDistribution::standard();
        let r_daughter = risk_free
            .zero_rate_time(
                residual_time_daughter,
                Compounding::Continuous,
                Frequency::NoFrequency,
                false,
            )?
            .rate();
        let q_daughter = dividend
            .zero_rate_time(
                residual_time_daughter,
                Compounding::Continuous,
                Frequency::NoFrequency,
                false,
            )?
            .rate();

        let x_minus_sd = x - std_dev_mother;
        let n2_x_minus_sd = n2.value(-phi * w * x_minus_sd, phi * d_plus);
        let n2_x = n2.value(-phi * w * x, phi * d_minus);
        let n_e = cum.value(-phi * w * e);
        let n_x = cum.value(-phi * w * x);
        let n_between = cum.value(phi * d_plus_between);
        let density_d_plus = norm.value(d_plus);
        let density_x = norm.value(x_minus_sd);
        let inv_mother_time = 1.0 / residual_time_mother.sqrt();
        let inv_daughter_time = 1.0 / residual_time_daughter.sqrt();

        let value = phi * w * s * dd_daughter * n2_x_minus_sd
            - phi * w * strike_daughter * rd_daughter * n2_x
            - w * strike_mother * rd_mother * n_x;
        let delta = phi * w * dd_daughter * n2_x_minus_sd;
        let gamma = (dd_daughter / (vol_daughter * s))
            * (inv_mother_time * density_x * n_between
                + w * inv_daughter_time * density_d_plus * n_e);
        let vega = dd_daughter
            * s
            * ((1.0 / inv_mother_time) * density_x * n_between
                + w * (1.0 / inv_daughter_time) * density_d_plus * n_e);
        let theta = phi * w * q_daughter * s * dd_daughter * n2_x_minus_sd
            - phi * w * r_daughter * strike_daughter * rd_daughter * n2_x
            - w * r_daughter * strike_mother * rd_mother * n_x
            - 0.5
                * vol_daughter
                * s
                * dd_daughter
                * (inv_mother_time * density_x * n_between
                    + w * inv_daughter_time * density_d_plus * n_e);
        Ok(OptionResults {
            delta: Some(delta),
            gamma: Some(gamma),
            vega: Some(vega),
            theta: Some(theta),
            ..OptionResults::from_value(value)
        })
    }
}
