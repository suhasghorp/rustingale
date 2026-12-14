//! Inflation seasonality models matching `ql/termstructures/inflation/seasonality.hpp`
//! and `ql/termstructures/inflation/seasonality.cpp`.

use crate::inflation::inflation_term_structure::{InflationTermStructure, inflation_period};
use rustingale_core::{Integer, QlError, Rate, Real, Result, Size, ql_require};
use rustingale_time::{Date, DayCounter, Frequency, Period, TimeUnit};

/// Transformation of inflation rates to model seasonal effects (`QuantLib::Seasonality`).
pub trait Seasonality: Send + Sync {
    /// Applies seasonality correction to a zero-coupon inflation rate `r` at date `d`.
    fn correct_zero_rate(
        &self,
        d: Date,
        r: Rate,
        i_ts: &dyn InflationTermStructure,
    ) -> Result<Rate>;

    /// Applies seasonality correction to a year-on-year inflation rate `r` at date `d`.
    fn correct_yoy_rate(&self, d: Date, r: Rate, i_ts: &dyn InflationTermStructure)
    -> Result<Rate>;

    /// Checks whether this seasonality specification is consistent with `i_ts`.
    fn is_consistent(&self, _i_ts: &dyn InflationTermStructure) -> Result<bool> {
        Ok(true)
    }
}

/// Multiplicative seasonality in the price index (`QuantLib::MultiplicativePriceSeasonality`).
#[derive(Debug, Clone, PartialEq)]
pub struct MultiplicativePriceSeasonality {
    seasonality_base_date: Date,
    frequency: Frequency,
    seasonality_factors: Vec<Rate>,
}

impl MultiplicativePriceSeasonality {
    /// Creates and validates a `MultiplicativePriceSeasonality`.
    pub fn new(
        seasonality_base_date: Date,
        frequency: Frequency,
        seasonality_factors: Vec<Rate>,
    ) -> Result<Self> {
        let instance = Self {
            seasonality_base_date,
            frequency,
            seasonality_factors,
        };
        instance.validate()?;
        Ok(instance)
    }

    fn validate(&self) -> Result<()> {
        match self.frequency {
            Frequency::Semiannual
            | Frequency::EveryFourthMonth
            | Frequency::Quarterly
            | Frequency::Bimonthly
            | Frequency::Monthly
            | Frequency::Biweekly
            | Frequency::Weekly
            | Frequency::Daily => {
                ql_require!(
                    !self.seasonality_factors.is_empty(),
                    "no seasonality factors given"
                );
                let freq = self.frequency.as_i32() as Size;
                ql_require!(
                    self.seasonality_factors.len() % freq == 0,
                    "for frequency {} require multiple of {freq} factors, {} were given",
                    self.frequency,
                    self.seasonality_factors.len()
                );
                Ok(())
            }
            other => Err(QlError::InvalidArgument(format!(
                "bad frequency specified: {other}, only semi-annual through daily permitted"
            ))),
        }
    }

    /// Returns the seasonality base date.
    #[inline]
    pub const fn seasonality_base_date(&self) -> Date {
        self.seasonality_base_date
    }

    /// Returns the seasonality factor frequency.
    #[inline]
    pub const fn frequency(&self) -> Frequency {
        self.frequency
    }

    /// Returns the raw seasonality factors.
    #[inline]
    pub fn seasonality_factors(&self) -> &[Rate] {
        &self.seasonality_factors
    }

    /// Returns the unnormalized seasonality factor for date `to`.
    pub fn seasonality_factor(&self, to: Date) -> Result<Rate> {
        let from = self.seasonality_base_date;
        let factor_frequency = self.frequency;
        let n_factors = self.seasonality_factors.len();
        let factor_period = Period::from_frequency(factor_frequency)?;

        let which = if from == to {
            0
        } else {
            let diff_days = (to - from).abs();
            let dir: Integer = if from > to { -1 } else { 1 };
            let diff: Integer = match factor_period.units() {
                TimeUnit::Days => dir * diff_days,
                TimeUnit::Weeks => dir * (diff_days / 7),
                TimeUnit::Months => {
                    let lim = inflation_period(to, factor_frequency)?;
                    let mut d_count = diff_days / (31 * factor_period.length());
                    let mut go = from.checked_add_period(factor_period * (dir * d_count))?;
                    while !(lim.0 <= go && go <= lim.1) {
                        go = go.checked_add_period(factor_period * dir)?;
                        d_count += 1;
                    }
                    dir * d_count
                }
                TimeUnit::Years => {
                    return Err(QlError::InvalidArgument(
                        "seasonality period time unit is not allowed to be Years".into(),
                    ));
                }
                other => {
                    return Err(QlError::InvalidArgument(format!(
                        "unknown time unit: {other}"
                    )));
                }
            };

            if dir == 1 {
                (diff as Size) % n_factors
            } else {
                let abs_diff = (-diff) as Size;
                (n_factors - (abs_diff % n_factors)) % n_factors
            }
        };

        Ok(self.seasonality_factors[which])
    }

    fn seasonality_correction(
        &self,
        rate: Rate,
        at_date: Date,
        dc: &DayCounter,
        curve_base_date: Date,
        is_zero_rate: bool,
    ) -> Result<Rate> {
        let factor_at = self.seasonality_factor(at_date)?;
        let f = if is_zero_rate {
            let factor_base = self.seasonality_factor(curve_base_date)?;
            let seasonality_at = factor_at / factor_base;
            let p = inflation_period(at_date, self.frequency)?;
            let time_from_curve_base = dc.year_fraction(curve_base_date, p.0);
            seasonality_at.powf(1.0 / time_from_curve_base)
        } else {
            let one_year_before = at_date.checked_sub_period(Period::new(1, TimeUnit::Years))?;
            let factor_1y_before = self.seasonality_factor(one_year_before)?;
            factor_at / factor_1y_before
        };
        Ok((rate + 1.0) * f - 1.0)
    }
}

impl Seasonality for MultiplicativePriceSeasonality {
    fn correct_zero_rate(
        &self,
        d: Date,
        r: Rate,
        i_ts: &dyn InflationTermStructure,
    ) -> Result<Rate> {
        let curve_base_date = i_ts.base_date();
        let effective_fixing_date = inflation_period(d, i_ts.frequency())?.0;
        self.seasonality_correction(
            r,
            effective_fixing_date,
            i_ts.day_counter(),
            curve_base_date,
            true,
        )
    }

    fn correct_yoy_rate(
        &self,
        d: Date,
        r: Rate,
        i_ts: &dyn InflationTermStructure,
    ) -> Result<Rate> {
        let lim = inflation_period(i_ts.base_date(), i_ts.frequency())?;
        let curve_base_date = lim.1;
        self.seasonality_correction(r, d, i_ts.day_counter(), curve_base_date, false)
    }

    fn is_consistent(&self, i_ts: &dyn InflationTermStructure) -> Result<bool> {
        if self.frequency == Frequency::Daily {
            return Ok(true);
        }
        let freq = self.frequency.as_i32() as Size;
        if freq == self.seasonality_factors.len() {
            return Ok(true);
        }

        let n_test = self.seasonality_factors.len() / freq;
        let lim = inflation_period(i_ts.base_date(), i_ts.frequency())?;
        let curve_base_date = lim.1;
        let factor_base = self.seasonality_factor(curve_base_date)?;
        let eps = 0.00001;
        for i in 1..n_test {
            let d =
                curve_base_date.checked_add_period(Period::new(i as Integer, TimeUnit::Years))?;
            let factor_at = self.seasonality_factor(d)?;
            ql_require!(
                (factor_at - factor_base).abs() < eps,
                "seasonality is inconsistent with inflation term structure, factors {factor_base} and {factor_at}, {i} years later from base date {curve_base_date}"
            );
        }
        Ok(true)
    }
}

/// Kerkhof monthly multiplicative seasonality (`QuantLib::KerkhofSeasonality`).
#[derive(Debug, Clone, PartialEq)]
pub struct KerkhofSeasonality {
    inner: MultiplicativePriceSeasonality,
}

impl KerkhofSeasonality {
    /// Creates a `KerkhofSeasonality` from 12 monthly seasonal factors.
    pub fn new(seasonality_base_date: Date, seasonality_factors: Vec<Rate>) -> Result<Self> {
        ql_require!(
            seasonality_factors.len() == 12,
            "12 monthly seasonal factors needed for Kerkhof Seasonality: got {}",
            seasonality_factors.len()
        );
        let inner = MultiplicativePriceSeasonality::new(
            seasonality_base_date,
            Frequency::Monthly,
            seasonality_factors,
        )?;
        Ok(Self { inner })
    }

    /// Returns the underlying seasonality base date.
    #[inline]
    pub const fn seasonality_base_date(&self) -> Date {
        self.inner.seasonality_base_date()
    }

    /// Returns the monthly seasonality factors.
    #[inline]
    pub fn seasonality_factors(&self) -> &[Rate] {
        self.inner.seasonality_factors()
    }

    /// Returns the cumulative Kerkhof seasonal factor up to date `to`.
    pub fn seasonality_factor(&self, to: Date) -> Result<Real> {
        let mut from_month = self.inner.seasonality_base_date().month().number() as Size;
        let mut to_month = to.month().number() as Size;
        let mut dir = 1_i32;
        if to_month < from_month {
            std::mem::swap(&mut from_month, &mut to_month);
            dir = 0;
        }
        let factors = self.inner.seasonality_factors();
        let mut seasonal_correction = 1.0;
        for &f in &factors[from_month..to_month] {
            seasonal_correction *= f;
        }
        if dir == 0 {
            seasonal_correction = 1.0 / seasonal_correction;
        }
        Ok(seasonal_correction)
    }
}

impl Seasonality for KerkhofSeasonality {
    fn correct_zero_rate(
        &self,
        d: Date,
        r: Rate,
        i_ts: &dyn InflationTermStructure,
    ) -> Result<Rate> {
        let effective_fixing_date = inflation_period(d, i_ts.frequency())?.0;
        let index_factor = self.seasonality_factor(effective_fixing_date)?;
        let lim = inflation_period(i_ts.base_date(), Frequency::Monthly)?;
        let time_from_curve_base = i_ts
            .day_counter()
            .year_fraction(lim.0, effective_fixing_date);
        let f = index_factor.powf(1.0 / time_from_curve_base);
        Ok((r + 1.0) * f - 1.0)
    }

    fn correct_yoy_rate(
        &self,
        _d: Date,
        _r: Rate,
        _i_ts: &dyn InflationTermStructure,
    ) -> Result<Rate> {
        Err(QlError::InvalidOperation(
            "Seasonal Kerkhof model is not defined on YoY rates".into(),
        ))
    }

    fn is_consistent(&self, i_ts: &dyn InflationTermStructure) -> Result<bool> {
        self.inner.is_consistent(i_ts)
    }
}
