//! Volatility smile section trait and flat smile section matching
//! `ql/termstructures/volatility/smilesection.{hpp,cpp}` and
//! `ql/termstructures/volatility/flatsmilesection.{hpp,cpp}`.

use crate::black_formula::{
    bachelier_black_formula, bachelier_black_formula_implied_vol, black_formula,
    black_formula_implied_std_dev, black_formula_implied_std_dev_chambers,
    black_formula_vol_derivative,
};
use crate::volatility::vol_term_structure::VolatilityType;
use rustingale_core::{
    OptionType, QL_EPSILON, QL_MAX_REAL, QL_MIN_REAL, QlError, Rate, Real, Result, Time,
    Volatility, close, ql_require,
};
use rustingale_time::{Date, DayCounter};

/// Interest-rate or equity volatility smile section (`QuantLib::SmileSection`).
pub trait SmileSection: Send + Sync {
    /// Returns the minimum strike of the smile domain.
    fn min_strike(&self) -> Rate;

    /// Returns the maximum strike of the smile domain.
    fn max_strike(&self) -> Rate;

    /// Returns the at-the-money forward level, if known.
    fn atm_level(&self) -> Option<Real>;

    /// Returns the exercise date, if constructed from a date.
    fn exercise_date(&self) -> Option<Date> {
        None
    }

    /// Returns the reference date, if available.
    fn reference_date(&self) -> Option<Date> {
        None
    }

    /// Returns the time to exercise.
    fn exercise_time(&self) -> Time;

    /// Returns the day counter used to compute exercise time.
    fn day_counter(&self) -> &DayCounter;

    /// Returns the volatility quoting convention.
    fn volatility_type(&self) -> VolatilityType {
        VolatilityType::ShiftedLognormal
    }

    /// Returns the displacement (shift) for shifted-lognormal smiles.
    fn shift(&self) -> Rate {
        0.0
    }

    /// Implements volatility lookup at `strike`.
    fn volatility_impl(&self, strike: Rate) -> Result<Volatility>;

    /// Implements variance lookup at `strike` (defaults to `vol^2 * exercise_time`).
    fn variance_impl(&self, strike: Rate) -> Result<Real> {
        let v = self.volatility_impl(strike)?;
        Ok(v * v * self.exercise_time())
    }

    /// Returns the volatility at `strike`.
    fn volatility(&self, strike: Rate) -> Result<Volatility> {
        self.volatility_impl(strike)
    }

    /// Returns the total variance at `strike`.
    fn variance(&self, strike: Rate) -> Result<Real> {
        self.variance_impl(strike)
    }

    /// Computes the undiscounted or discounted vanilla option price at `strike`.
    fn option_price(&self, strike: Rate, option_type: OptionType, discount: Real) -> Result<Real> {
        let atm = self.atm_level().ok_or_else(|| {
            QlError::MissingData(
                "smile section must provide atm level to compute option price".into(),
            )
        })?;
        match self.volatility_type() {
            VolatilityType::ShiftedLognormal => {
                let std_dev = if (strike + self.shift()).abs() < QL_EPSILON {
                    0.2
                } else {
                    self.variance(strike)?.sqrt()
                };
                black_formula(option_type, strike, atm, std_dev, discount, self.shift())
            }
            VolatilityType::Normal => {
                let std_dev = self.variance(strike)?.sqrt();
                bachelier_black_formula(option_type, strike, atm, std_dev, discount)
            }
            other => Err(QlError::InvalidOperation(format!(
                "unsupported volatility type: {other}"
            ))),
        }
    }

    /// Computes the digital option price at `strike` by central finite difference.
    fn digital_option_price(
        &self,
        strike: Rate,
        option_type: OptionType,
        discount: Real,
        gap: Real,
    ) -> Result<Real> {
        let m = if self.volatility_type() == VolatilityType::ShiftedLognormal {
            -self.shift()
        } else {
            -QL_MAX_REAL
        };
        let g = gap.max(strike.abs() * 1.0e-10);
        let kl = (strike - g / 2.0).max(m);
        let kr = kl + g;
        Ok(option_type.sign()
            * (self.option_price(kl, option_type, discount)?
                - self.option_price(kr, option_type, discount)?)
            / g)
    }

    /// Computes the risk-neutral density at `strike` by second difference.
    fn density(&self, strike: Rate, discount: Real, gap: Real) -> Result<Real> {
        let m = if self.volatility_type() == VolatilityType::ShiftedLognormal {
            -self.shift()
        } else {
            -QL_MAX_REAL
        };
        let g = gap.max(strike.abs() * 1.0e-6);
        let kl = (strike - g / 2.0).max(m);
        let kr = kl + g;
        Ok(
            (self.digital_option_price(kl, OptionType::Call, discount, g)?
                - self.digital_option_price(kr, OptionType::Call, discount, g)?)
                / g,
        )
    }

    /// Computes option vega (per 1% volatility move) at `strike`.
    fn vega(&self, strike: Rate, discount: Real) -> Result<Real> {
        let atm = self.atm_level().ok_or_else(|| {
            QlError::MissingData(
                "smile section must provide atm level to compute option vega".into(),
            )
        })?;
        match self.volatility_type() {
            VolatilityType::ShiftedLognormal => {
                let std_dev = self.variance(strike)?.sqrt();
                Ok(black_formula_vol_derivative(
                    strike,
                    atm,
                    std_dev,
                    self.exercise_time(),
                    discount,
                    self.shift(),
                )? * 0.01)
            }
            VolatilityType::Normal => Err(QlError::InvalidOperation(
                "vega for normal smilesection not yet implemented".into(),
            )),
            other => Err(QlError::InvalidOperation(format!(
                "unsupported volatility type: {other}"
            ))),
        }
    }

    /// Converts volatility at `strike` to the requested `vol_type` and `shift`.
    fn volatility_for_type(
        &self,
        strike: Rate,
        vol_type: VolatilityType,
        shift: Real,
    ) -> Result<Volatility> {
        if vol_type == self.volatility_type() && close(shift, self.shift()) {
            return self.volatility(strike);
        }
        let atm = self.atm_level().ok_or_else(|| {
            QlError::MissingData(
                "smile section must provide atm level to compute converted volatilities".into(),
            )
        })?;
        let option_type = if strike >= atm {
            OptionType::Call
        } else {
            OptionType::Put
        };
        let premium = self.option_price(strike, option_type, 1.0)?;
        let premium_atm = self.option_price(atm, option_type, 1.0)?;
        let sqrt_t = self.exercise_time().sqrt();
        match vol_type {
            VolatilityType::ShiftedLognormal => {
                if let Ok(std_dev) = black_formula_implied_std_dev(
                    option_type,
                    strike,
                    atm,
                    premium,
                    1.0,
                    shift,
                    None,
                    1.0e-6,
                    100,
                ) {
                    Ok(std_dev / sqrt_t)
                } else {
                    Ok(black_formula_implied_std_dev_chambers(
                        option_type,
                        strike,
                        atm,
                        premium,
                        premium_atm,
                        1.0,
                        shift,
                    )? / sqrt_t)
                }
            }
            VolatilityType::Normal => bachelier_black_formula_implied_vol(
                option_type,
                strike,
                atm,
                self.exercise_time(),
                premium,
                1.0,
            ),
            other => Err(QlError::InvalidOperation(format!(
                "unsupported volatility type: {other}"
            ))),
        }
    }
}

/// Flat (strike-independent) smile section (`QuantLib::FlatSmileSection`).
#[derive(Debug, Clone)]
pub struct FlatSmileSection {
    reference_date: Option<Date>,
    exercise_date: Option<Date>,
    dc: DayCounter,
    exercise_time: Time,
    vol: Volatility,
    atm_level: Option<Real>,
    volatility_type: VolatilityType,
    shift: Rate,
}

impl FlatSmileSection {
    /// Creates a `FlatSmileSection` from an exercise `date` and `reference_date`.
    pub fn from_date(
        exercise_date: Date,
        vol: Volatility,
        dc: DayCounter,
        reference_date: Date,
        atm_level: Option<Real>,
        volatility_type: VolatilityType,
        shift: Real,
    ) -> Result<Self> {
        ql_require!(
            exercise_date >= reference_date,
            "expiry date ({exercise_date}) must be greater than or equal to reference date ({reference_date})"
        );
        let exercise_time = dc.year_fraction(reference_date, exercise_date);
        Ok(Self {
            reference_date: Some(reference_date),
            exercise_date: Some(exercise_date),
            dc,
            exercise_time,
            vol,
            atm_level,
            volatility_type,
            shift,
        })
    }

    /// Creates a `FlatSmileSection` from a precomputed `exercise_time`.
    pub fn from_time(
        exercise_time: Time,
        vol: Volatility,
        dc: DayCounter,
        atm_level: Option<Real>,
        volatility_type: VolatilityType,
        shift: Real,
    ) -> Result<Self> {
        ql_require!(
            exercise_time >= 0.0,
            "expiry time must be non-negative: {exercise_time} not allowed"
        );
        Ok(Self {
            reference_date: None,
            exercise_date: None,
            dc,
            exercise_time,
            vol,
            atm_level,
            volatility_type,
            shift,
        })
    }
}

impl SmileSection for FlatSmileSection {
    fn min_strike(&self) -> Rate {
        QL_MIN_REAL - self.shift
    }

    fn max_strike(&self) -> Rate {
        QL_MAX_REAL
    }

    fn atm_level(&self) -> Option<Real> {
        self.atm_level
    }

    fn exercise_date(&self) -> Option<Date> {
        self.exercise_date
    }

    fn reference_date(&self) -> Option<Date> {
        self.reference_date
    }

    fn exercise_time(&self) -> Time {
        self.exercise_time
    }

    fn day_counter(&self) -> &DayCounter {
        &self.dc
    }

    fn volatility_type(&self) -> VolatilityType {
        self.volatility_type
    }

    fn shift(&self) -> Rate {
        self.shift
    }

    fn volatility_impl(&self, _strike: Rate) -> Result<Volatility> {
        Ok(self.vol)
    }
}
