//! Analytic engine for holder-extensible options
//! (`ql/pricingengines/exotic/analyticholderextensibleoptionengine.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_core::{
    DiscountFactor, OptionType, QlError, Real, Result, StrikedTypePayoff, Time, Volatility,
    ql_require,
};
use rustingale_instruments::{HolderExtensibleOption, OptionResults, PricingEngine};
use rustingale_math::distributions::{
    BivariateCumulativeNormalDistributionDr78 as Bivariate, CumulativeNormalDistribution,
};
use rustingale_methods::stochastic_process::StochasticProcess1D;
use rustingale_models::processes::GeneralizedBlackScholesProcess;
use rustingale_time::ExerciseType;

use crate::barrier::zero_rate;
use crate::black_calculator::BlackCalculator;
use crate::vanilla::expired_results;

/// Accuracy of the search for the critical spots, relative to the strike.
const ACCURACY: Real = 1.0e-12;

/// Newton steps allowed in that search.
const MAX_ITERATIONS: usize = 200;

/// Prices European options that their holder can extend, in closed form
/// (`QuantLib::AnalyticHolderExtensibleOptionEngine`; Longstaff, 1990, as in
/// Haug, *Option Pricing Formulas*). Only the value is given.
///
/// At the first expiry the option is extended if the spot is between two
/// critical spots: the one where the extended option is worth the premium,
/// and the one where it is worth the premium plus the exercise value. As in
/// C++, the rates are the zero rates to the first expiry and the volatility
/// is the Black volatility at the first expiry and strike; the extended
/// option is valued with the discounts from today to today plus the time
/// between the expiries. This only matters on term structures that are not
/// flat.
///
/// Deviations from C++, which:
/// - searches the put's lower critical spot with the wrong derivative, and
///   uses the correlation `ρ` where the put's terms need `-ρ`. Its put
///   values can be negative; these are right.
/// - takes a call's upper critical spot to be infinite whenever
///   `A < X1 - X2 exp(-r (T2 - t1))`, which only holds without dividends.
/// - has no case for an extension that is never worth its premium. The
///   option is then a vanilla one.
/// - stops the search within 1e-3 of the target value, and may not stop at
///   all. Here it starts from the first strike, from where Newton's method
///   on these convex functions cannot overshoot, and goes to full precision.
///
/// The evaluation date is the risk-free curve's reference date; an option
/// whose first expiry is before it is expired and worth nothing.
#[derive(Debug, Clone)]
pub struct AnalyticHolderExtensibleOptionEngine {
    process: Arc<GeneralizedBlackScholesProcess>,
}

impl AnalyticHolderExtensibleOptionEngine {
    /// Engine on `process`.
    pub const fn new(process: Arc<GeneralizedBlackScholesProcess>) -> Self {
        Self { process }
    }
}

/// The extended option, seen from the first expiry.
struct ExtendedOption {
    option_type: OptionType,
    first_strike: Real,
    strike: Real,
    premium: Real,
    std_dev: Real,
    dividend_discount: DiscountFactor,
    risk_free_discount: DiscountFactor,
}

impl ExtendedOption {
    /// Value less premium, and delta, at `spot`.
    fn value_and_delta(&self, spot: Real) -> Result<(Real, Real)> {
        let black = BlackCalculator::new(
            self.option_type,
            self.strike,
            spot * self.dividend_discount / self.risk_free_discount,
            self.std_dev,
            self.risk_free_discount,
        )?;
        Ok((black.value() - self.premium, black.delta(spot)?))
    }

    /// The spot where the extended option, less its premium and less
    /// `exercised` times the linear exercise value `ω (S - X1)`, is worth
    /// nothing.
    ///
    /// The function is convex, and positive at the first strike, where the
    /// search starts: Newton's method goes to the root from one side.
    fn critical_spot(&self, exercised: Real) -> Result<Real> {
        let slope = exercised * self.option_type.sign();
        let mut spot = self.first_strike;
        for _ in 0..MAX_ITERATIONS {
            let (excess, delta) = self.value_and_delta(spot)?;
            let step = (excess - slope * (spot - self.first_strike)) / (delta - slope);
            spot -= step;
            if !(spot.is_finite() && spot > 0.0) {
                break;
            }
            if step.abs() <= ACCURACY * spot {
                return Ok(spot);
            }
        }
        Err(QlError::InvalidOperation(
            "the critical spot of the holder-extensible option was not found".into(),
        ))
    }

    /// The range of spots where extending is worth its premium and more than
    /// exercising, or `None` if there is none.
    fn extension_range(&self) -> Result<Option<(Real, Real)>> {
        // extending is best when the first payoff is at the money
        if self.value_and_delta(self.first_strike)?.0 <= 0.0 {
            return Ok(None);
        }
        // with a higher forward than the spot the range may have a hole
        ql_require!(
            self.dividend_discount <= 1.0,
            "negative dividend yield not supported for holder-extensible options"
        );
        // what extending is worth deep in the money, over exercising
        let discounted_strike = self.strike * self.risk_free_discount;
        Ok(Some(match self.option_type {
            OptionType::Call => {
                let limit = self.first_strike - discounted_strike - self.premium;
                let upper = if self.dividend_discount >= 1.0 && limit >= 0.0 {
                    Real::INFINITY
                } else {
                    self.critical_spot(1.0)?
                };
                (self.critical_spot(0.0)?, upper)
            }
            OptionType::Put => {
                let limit = discounted_strike - self.premium - self.first_strike;
                let lower = if limit >= 0.0 {
                    0.0
                } else {
                    self.critical_spot(1.0)?
                };
                (lower, self.critical_spot(0.0)?)
            }
        }))
    }
}

/// `(ln(S / level) + (b + σ²/2) t) / (σ √t)`.
fn standardized(spot: Real, level: Real, b: Real, vol: Volatility, t: Time) -> Real {
    ((spot / level).ln() + (b + 0.5 * vol * vol) * t) / (vol * t.sqrt())
}

impl PricingEngine<HolderExtensibleOption> for AnalyticHolderExtensibleOptionEngine {
    type Results = OptionResults;

    fn calculate(&self, option: &HolderExtensibleOption) -> Result<OptionResults> {
        ql_require!(
            option.exercise().exercise_type() == ExerciseType::European,
            "not an European option"
        );
        let process = &self.process;
        let (risk_free, dividend) = (process.risk_free_rate(), process.dividend_yield());
        let maturity = option.exercise().last_date()?;
        if maturity < risk_free.reference_date() {
            return Ok(expired_results());
        }
        let payoff = option.payoff();
        let (option_type, x1, x2) = (
            payoff.option_type(),
            payoff.strike(),
            option.second_strike(),
        );
        let s = process.state_variable().value()?;
        ql_require!(s > 0.0, "negative or null underlying given");
        let t1 = process.time(maturity)?;
        let t2 = process.time(option.second_expiry_date())?;
        ql_require!(
            t1 > 0.0 && t2 > t1,
            "the option's expiries must be later than the evaluation date and than each other"
        );
        let vol = process.black_volatility().black_vol_time(t1, x1, false)?;
        ql_require!(vol > 0.0, "volatility must be positive");
        let (sd1, sd2) = (vol * t1.sqrt(), vol * t2.sqrt());

        let dividend_discount = dividend.discount_time(t1, false)?;
        let risk_free_discount = risk_free.discount_time(t1, false)?;
        let vanilla = BlackCalculator::new(
            option_type,
            x1,
            s * dividend_discount / risk_free_discount,
            sd1,
            risk_free_discount,
        )?
        .value();
        let extended = ExtendedOption {
            option_type,
            first_strike: x1,
            strike: x2,
            premium: option.premium(),
            std_dev: vol * (t2 - t1).sqrt(),
            dividend_discount: dividend.discount_time(t2 - t1, false)?,
            risk_free_discount: risk_free.discount_time(t2 - t1, false)?,
        };
        let Some((lower, upper)) = extended.extension_range()? else {
            return Ok(OptionResults::from_value(vanilla));
        };

        let r = zero_rate(risk_free.as_ref(), t1)?;
        let q = zero_rate(dividend.as_ref(), t1)?;
        let b = r - q;
        let y_upper = standardized(s, upper, b, vol, t1);
        let y_lower = standardized(s, lower, b, vol, t1);
        let z1 = standardized(s, x2, b, vol, t2);
        let z2 = standardized(s, x1, b, vol, t1);

        let w = option_type.sign();
        let bivariate = Bivariate::new(w * (t1 / t2).sqrt())?;
        let cum = CumulativeNormalDistribution::standard();
        // the probability of extending and then exercising, in the measure
        // of the stock (shifts of zero) or of the bond
        let extended_probability = |shift1: Real, shift2: Real| {
            let z = w * (z1 - shift2);
            bivariate.value(y_lower - shift1, z) - bivariate.value(y_upper - shift1, z)
        };
        // that of extending although the first payoff is in the money
        let in_the_money = match option_type {
            OptionType::Call => y_upper,
            OptionType::Put => y_lower,
        };
        let forgone_probability =
            |shift: Real| w * (cum.value(z2 - shift) - cum.value(in_the_money - shift));

        let extension_value = w
            * (s * (-q * t2).exp() * extended_probability(0.0, 0.0)
                - x2 * (-r * t2).exp() * extended_probability(sd1, sd2));
        let forgone_value = w
            * (s * (-q * t1).exp() * forgone_probability(0.0)
                - x1 * (-r * t1).exp() * forgone_probability(sd1));
        let premium = option.premium()
            * (-r * t1).exp()
            * (cum.value(y_lower - sd1) - cum.value(y_upper - sd1));
        Ok(OptionResults::from_value(
            vanilla + extension_value - forgone_value - premium,
        ))
    }
}
