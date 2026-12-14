//! Analytic engine for writer-extensible options
//! (`ql/pricingengines/exotic/analyticwriterextensibleoptionengine.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_core::{Compounding, Real, Result, StrikedTypePayoff, ql_require};
use rustingale_instruments::{OptionResults, PricingEngine, WriterExtensibleOption};
use rustingale_math::distributions::BivariateCumulativeNormalDistributionWe04DP as Bivariate;
use rustingale_models::processes::GeneralizedBlackScholesProcess;
use rustingale_termstructures::black_formula;
use rustingale_termstructures::yields::YieldTermStructure;
use rustingale_time::{Date, ExerciseType, Frequency};

use crate::vanilla::expired_results;

/// Prices European options extended if out of the money, in closed form
/// (`QuantLib::AnalyticWriterExtensibleOptionEngine`; Haug, *Option Pricing
/// Formulas*). Only the value is given.
///
/// As in C++, the rates are the zero rates to the first expiry and the
/// volatility is the Black volatility at the first expiry and strike.
///
/// The evaluation date is the risk-free curve's reference date; an option
/// whose second expiry is before it is expired and worth nothing. Between
/// the two expiries the option has been either settled or extended, and
/// pricing it is an error (C++ gives NaN).
#[derive(Debug, Clone)]
pub struct AnalyticWriterExtensibleOptionEngine {
    process: Arc<GeneralizedBlackScholesProcess>,
}

impl AnalyticWriterExtensibleOptionEngine {
    /// Engine on `process`.
    pub const fn new(process: Arc<GeneralizedBlackScholesProcess>) -> Self {
        Self { process }
    }
}

fn zero_rate(curve: &dyn YieldTermStructure, maturity: Date) -> Result<Real> {
    Ok(curve
        .zero_rate(
            maturity,
            curve.day_counter(),
            Compounding::Continuous,
            Frequency::NoFrequency,
            false,
        )?
        .rate())
}

impl PricingEngine<WriterExtensibleOption> for AnalyticWriterExtensibleOptionEngine {
    type Results = OptionResults;

    fn calculate(&self, option: &WriterExtensibleOption) -> Result<OptionResults> {
        ql_require!(
            option.exercise().exercise_type() == ExerciseType::European
                && option.second_exercise().exercise_type() == ExerciseType::European,
            "not an European option"
        );
        let process = &self.process;
        let risk_free = process.risk_free_rate();
        let today = risk_free.reference_date();
        let maturity1 = option.exercise().last_date()?;
        let maturity2 = option.second_exercise().last_date()?;
        if maturity2 < today {
            return Ok(expired_results());
        }
        ql_require!(
            maturity1 > today,
            "the first expiry is not later than the evaluation date"
        );
        let (x1, x2) = (option.payoff().strike(), option.second_payoff().strike());
        let spot = process.state_variable().value()?;
        ql_require!(spot > 0.0, "negative or null underlying given");
        let r = zero_rate(risk_free.as_ref(), maturity1)?;
        let b = r - zero_rate(process.dividend_yield().as_ref(), maturity1)?;
        let day_counter = risk_free.day_counter();
        let t1 = day_counter.year_fraction(today, maturity1);
        let t2 = day_counter.year_fraction(today, maturity2);
        let vol = process.black_volatility().black_vol(maturity1, x1, false)?;
        ql_require!(vol > 0.0, "volatility must be positive");
        let (sd1, sd2) = (vol * t1.sqrt(), vol * t2.sqrt());

        let black = black_formula(
            option.option_type(),
            x1,
            spot * (b * t1).exp(),
            sd1,
            (-r * t1).exp(),
            0.0,
        )?;

        let w = option.option_type().sign();
        let drift = b + 0.5 * vol * vol;
        let z1 = ((spot / x2).ln() + drift * t2) / sd2;
        let z2 = ((spot / x1).ln() + drift * t1) / sd1;
        let bivariate = Bivariate::new(-(t1 / t2).sqrt())?;
        let extension = spot * ((b - r) * t2).exp() * bivariate.value(w * z1, -w * z2)
            - x2 * (-r * t2).exp() * bivariate.value(w * (z1 - sd2), -w * (z2 - sd1));
        Ok(OptionResults::from_value(black + w * extension))
    }
}
