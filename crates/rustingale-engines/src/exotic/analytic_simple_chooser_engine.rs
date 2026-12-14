//! Analytic engine for simple chooser options
//! (`ql/pricingengines/exotic/analyticsimplechooserengine.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_core::{Compounding, Result, ql_require};
use rustingale_instruments::{OptionResults, PricingEngine, SimpleChooserOption};
use rustingale_math::distributions::CumulativeNormalDistribution;
use rustingale_models::processes::GeneralizedBlackScholesProcess;
use rustingale_time::Frequency;

use crate::vanilla::expired_results;

/// Prices simple chooser options in closed form
/// (`QuantLib::AnalyticSimpleChooserEngine`; Rubinstein, 1991; Haug,
/// *Option Pricing Formulas*, section 2.7.1).
///
/// The risk-free curve, the dividend curve and the volatility must share a
/// day counter; the times run from the risk-free curve's reference date
/// (C++'s evaluation date), the rates are continuous zero rates to expiry
/// and the volatility is the Black volatility at expiry and at the strike.
/// Only the value is given. An option whose exercise date is before the
/// reference date is expired and worth nothing; one whose choosing date is
/// not after it is an error.
#[derive(Debug, Clone)]
pub struct AnalyticSimpleChooserEngine {
    process: Arc<GeneralizedBlackScholesProcess>,
}

impl AnalyticSimpleChooserEngine {
    /// Engine on `process`.
    pub const fn new(process: Arc<GeneralizedBlackScholesProcess>) -> Self {
        Self { process }
    }

    /// The process.
    pub const fn process(&self) -> &Arc<GeneralizedBlackScholesProcess> {
        &self.process
    }
}

impl PricingEngine<SimpleChooserOption> for AnalyticSimpleChooserEngine {
    type Results = OptionResults;

    fn calculate(&self, option: &SimpleChooserOption) -> Result<OptionResults> {
        let process = &self.process;
        let risk_free = process.risk_free_rate();
        let dividends = process.dividend_yield();
        let black_vol = process.black_volatility();
        let today = risk_free.reference_date();
        let maturity = option.exercise().last_date()?;
        if maturity < today {
            return Ok(expired_results());
        }
        let rfdc = risk_free.day_counter();
        let divdc = dividends.day_counter();
        ql_require!(
            rfdc == divdc,
            "Risk-free rate and dividend yield must have the same day counter"
        );
        ql_require!(
            rfdc == black_vol.day_counter(),
            "Risk-free rate and volatility must have the same day counter"
        );
        let spot = process.state_variable().value()?;
        let strike = option.strike();
        let volatility = black_vol.black_vol(maturity, strike, false)?;
        let time_to_maturity = rfdc.year_fraction(today, maturity);
        let time_to_choosing = rfdc.year_fraction(today, option.choosing_date());
        let dividend_rate = dividends
            .zero_rate(
                maturity,
                divdc,
                Compounding::Continuous,
                Frequency::NoFrequency,
                false,
            )?
            .rate();
        let risk_free_rate = risk_free
            .zero_rate(
                maturity,
                rfdc,
                Compounding::Continuous,
                Frequency::NoFrequency,
                false,
            )?
            .rate();

        ql_require!(spot > 0.0, "negative or null spot value");
        ql_require!(strike > 0.0, "negative or null strike value");
        ql_require!(volatility > 0.0, "negative or null volatility");
        ql_require!(
            time_to_choosing > 0.0,
            "choosing date earlier than or equal to evaluation date"
        );

        let carry = risk_free_rate - dividend_rate;
        let vol_squared = volatility * volatility;
        let d = ((spot / strike).ln() + (carry + vol_squared * 0.5) * time_to_maturity)
            / (volatility * time_to_maturity.sqrt());
        let y = ((spot / strike).ln()
            + carry * time_to_maturity
            + (vol_squared * time_to_choosing / 2.0))
            / (volatility * time_to_choosing.sqrt());

        let f = CumulativeNormalDistribution::standard();
        let dividend_discount = (-dividend_rate * time_to_maturity).exp();
        let risk_free_discount = (-risk_free_rate * time_to_maturity).exp();
        let value = spot * dividend_discount * f.value(d)
            - strike * risk_free_discount * f.value(d - volatility * time_to_maturity.sqrt())
            - spot * dividend_discount * f.value(-y)
            + strike * risk_free_discount * f.value(-y + volatility * time_to_choosing.sqrt());
        Ok(OptionResults::from_value(value))
    }
}
