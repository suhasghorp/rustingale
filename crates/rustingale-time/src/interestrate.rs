//! Interest rate compounding algebra matching `ql/interestrate.hpp` and `ql/interestrate.cpp`.

use crate::date::Date;
use crate::daycounter::DayCounter;
use crate::frequency::Frequency;
use rustingale_core::{Compounding, DiscountFactor, QlError, Rate, Real, Result, Time};
use std::fmt;

/// Concrete interest rate encapsulating day-counting, compounding, discount/compound
/// factor conversions, and implied/equivalent rate algebra (`QuantLib::InterestRate`).
#[derive(Debug, Clone)]
pub struct InterestRate {
    r: Rate,
    dc: DayCounter,
    comp: Compounding,
    freq: Frequency,
}

impl InterestRate {
    /// Constructs a new `InterestRate`.
    pub fn new(
        r: Rate,
        dc: impl Into<DayCounter>,
        comp: Compounding,
        freq: Frequency,
    ) -> Result<Self> {
        let freq_makes_sense = matches!(
            comp,
            Compounding::Compounded
                | Compounding::SimpleThenCompounded
                | Compounding::CompoundedThenSimple
        );
        let stored_freq = if freq_makes_sense {
            if matches!(
                freq,
                Frequency::Once | Frequency::NoFrequency | Frequency::OtherFrequency
            ) {
                return Err(QlError::InvalidArgument(format!(
                    "frequency {freq} not allowed for {comp} interest rate"
                )));
            }
            freq
        } else {
            Frequency::NoFrequency
        };

        Ok(Self {
            r,
            dc: dc.into(),
            comp,
            freq: stored_freq,
        })
    }

    /// Returns the numeric interest rate.
    #[inline]
    pub const fn rate(&self) -> Rate {
        self.r
    }

    /// Returns the day counter.
    #[inline]
    pub fn day_counter(&self) -> &DayCounter {
        &self.dc
    }

    /// Returns the compounding convention.
    #[inline]
    pub const fn compounding(&self) -> Compounding {
        self.comp
    }

    /// Returns the compounding frequency (`Frequency::NoFrequency` for `Simple` and `Continuous`).
    #[inline]
    pub const fn frequency(&self) -> Frequency {
        self.freq
    }

    /// Compound factor implied by this rate over year fraction `t`.
    pub fn compound_factor(&self, t: Time) -> Result<Real> {
        if t < 0.0 {
            return Err(QlError::InvalidArgument(format!(
                "negative time ({t}) not allowed"
            )));
        }
        match self.comp {
            Compounding::Simple => Ok(1.0 + self.r * t),
            Compounding::Compounded => {
                let freq = f64::from(self.freq.as_i32());
                Ok((1.0 + self.r / freq).powf(freq * t))
            }
            Compounding::Continuous => Ok((self.r * t).exp()),
            Compounding::SimpleThenCompounded | Compounding::CompoundedThenSimple => {
                Err(QlError::InvalidOperation(format!(
                    "{} is not supported for direct calculations: use the CashFlow methods",
                    self.comp
                )))
            }
        }
    }

    /// Compound factor implied by this rate between `d1` and `d2`.
    pub fn compound_factor_dates(
        &self,
        d1: Date,
        d2: Date,
        ref_start: Option<Date>,
        ref_end: Option<Date>,
    ) -> Result<Real> {
        if d2 < d1 {
            return Err(QlError::InvalidArgument(format!(
                "d1 ({d1}) later than d2 ({d2})"
            )));
        }
        let t = self.dc.year_fraction_with_ref(d1, d2, ref_start, ref_end);
        self.compound_factor(t)
    }

    /// Discount factor implied by this rate over year fraction `t`.
    pub fn discount_factor(&self, t: Time) -> Result<DiscountFactor> {
        Ok(1.0 / self.compound_factor(t)?)
    }

    /// Discount factor implied by this rate between `d1` and `d2`.
    pub fn discount_factor_dates(
        &self,
        d1: Date,
        d2: Date,
        ref_start: Option<Date>,
        ref_end: Option<Date>,
    ) -> Result<DiscountFactor> {
        Ok(1.0 / self.compound_factor_dates(d1, d2, ref_start, ref_end)?)
    }

    /// First derivative of the discount factor with respect to rate.
    pub fn discount_factor_first_derivative(&self, t: Time) -> Result<Real> {
        let discount = self.discount_factor(t)?;
        match self.comp {
            Compounding::Simple => Ok(-t * discount * discount),
            Compounding::Compounded => {
                let freq = f64::from(self.frequency().as_i32());
                let compound = 1.0 + self.r / freq;
                Ok(-t * discount / compound)
            }
            Compounding::Continuous => Ok(-t * discount),
            Compounding::SimpleThenCompounded | Compounding::CompoundedThenSimple => {
                Err(QlError::InvalidOperation(format!(
                    "{} is not supported for direct calculations: use the CashFlow methods",
                    self.comp
                )))
            }
        }
    }

    /// Second derivative of the discount factor with respect to rate.
    pub fn discount_factor_second_derivative(&self, t: Time) -> Result<Real> {
        let discount = self.discount_factor(t)?;
        match self.comp {
            Compounding::Simple => Ok(2.0 * t * t * discount * discount * discount),
            Compounding::Compounded => {
                let freq = f64::from(self.frequency().as_i32());
                let compound = 1.0 + self.r / freq;
                Ok(discount * t * (freq * t + 1.0) / (freq * compound * compound))
            }
            Compounding::Continuous => Ok(t * t * discount),
            Compounding::SimpleThenCompounded | Compounding::CompoundedThenSimple => {
                Err(QlError::InvalidOperation(format!(
                    "{} is not supported for direct calculations: use the CashFlow methods",
                    self.comp
                )))
            }
        }
    }

    /// Computes the implied interest rate for a given `compound` factor over time `t`.
    #[expect(
        clippy::float_cmp,
        reason = "exact sentinel or endpoint float comparison"
    )]
    pub fn implied_rate(
        compound: Real,
        result_dc: impl Into<DayCounter>,
        comp: Compounding,
        freq: Frequency,
        t: Time,
    ) -> Result<Self> {
        if compound <= 0.0 {
            return Err(QlError::InvalidArgument(
                "positive compound factor required".into(),
            ));
        }
        let r = if compound == 1.0 {
            if t < 0.0 {
                return Err(QlError::InvalidArgument(format!(
                    "non negative time ({t}) required"
                )));
            }
            0.0
        } else {
            if t <= 0.0 {
                return Err(QlError::InvalidArgument(format!(
                    "positive time ({t}) required"
                )));
            }
            match comp {
                Compounding::Simple => (compound - 1.0) / t,
                Compounding::Compounded => {
                    let f = f64::from(freq.as_i32());
                    (compound.powf(1.0 / (f * t)) - 1.0) * f
                }
                Compounding::Continuous => compound.ln() / t,
                Compounding::SimpleThenCompounded | Compounding::CompoundedThenSimple => {
                    return Err(QlError::InvalidOperation(format!(
                        "{comp} is not supported for direct calculations: use the CashFlow methods"
                    )));
                }
            }
        };
        Self::new(r, result_dc, comp, freq)
    }

    /// Computes the implied interest rate for a given `compound` factor between `d1` and `d2`.
    #[expect(clippy::too_many_arguments, reason = "mirrors QuantLib C++ signature")]
    pub fn implied_rate_dates(
        compound: Real,
        result_dc: impl Into<DayCounter>,
        comp: Compounding,
        freq: Frequency,
        d1: Date,
        d2: Date,
        ref_start: Option<Date>,
        ref_end: Option<Date>,
    ) -> Result<Self> {
        if d2 < d1 {
            return Err(QlError::InvalidArgument(format!(
                "d1 ({d1}) later than d2 ({d2})"
            )));
        }
        let dc = result_dc.into();
        let t = dc.year_fraction_with_ref(d1, d2, ref_start, ref_end);
        Self::implied_rate(compound, dc, comp, freq, t)
    }

    /// Computes the equivalent interest rate under another compounding/frequency over time `t`.
    pub fn equivalent_rate(&self, comp: Compounding, freq: Frequency, t: Time) -> Result<Self> {
        let cf = self.compound_factor(t)?;
        Self::implied_rate(cf, self.dc.clone(), comp, freq, t)
    }

    /// Computes the equivalent interest rate under another day counter, compounding, and frequency
    /// between `d1` and `d2`.
    #[expect(clippy::too_many_arguments, reason = "mirrors QuantLib C++ signature")]
    pub fn equivalent_rate_dates(
        &self,
        result_dc: impl Into<DayCounter>,
        comp: Compounding,
        freq: Frequency,
        d1: Date,
        d2: Date,
        ref_start: Option<Date>,
        ref_end: Option<Date>,
    ) -> Result<Self> {
        if d2 < d1 {
            return Err(QlError::InvalidArgument(format!(
                "d1 ({d1}) later than d2 ({d2})"
            )));
        }
        let dc2 = result_dc.into();
        let t1 = self.dc.year_fraction_with_ref(d1, d2, ref_start, ref_end);
        let t2 = dc2.year_fraction_with_ref(d1, d2, ref_start, ref_end);
        let cf = self.compound_factor(t1)?;
        Self::implied_rate(cf, dc2, comp, freq, t2)
    }
}

impl fmt::Display for InterestRate {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:.6} % {} ", self.r * 100.0, self.dc.name())?;
        match self.comp {
            Compounding::Simple => f.write_str("simple compounding"),
            Compounding::Compounded => write!(f, "{} compounding", self.frequency()),
            Compounding::Continuous => f.write_str("continuous compounding"),
            Compounding::SimpleThenCompounded => write!(
                f,
                "simple compounding up to {} months, then {} compounding",
                12 / self.frequency().as_i32(),
                self.frequency()
            ),
            Compounding::CompoundedThenSimple => write!(
                f,
                "compounding up to {} months, then {} simple compounding",
                12 / self.frequency().as_i32(),
                self.frequency()
            ),
        }
    }
}
