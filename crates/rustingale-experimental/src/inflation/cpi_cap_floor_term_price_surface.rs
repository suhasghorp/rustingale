//! Quoted prices of zero-inflation caps and floors, matching
//! `ql/experimental/inflation/cpicapfloortermpricesurface.{hpp,cpp}`.

use rustingale_core::{QlError, Rate, Real, Result, Time, close_enough, ql_require};
use rustingale_indexes::{Cpi, CpiInterpolationType, InflationIndex, ZeroInflationIndex};
use rustingale_math::Matrix;
use rustingale_math::interpolations::{Extrapolator, Interpolation2D, Interpolator2D};
use rustingale_termstructures::{TermStructureHeader, YieldTermStructure, inflation_year_fraction};
use rustingale_time::{BusinessDayConvention, Calendar, Date, DayCounter, Period, TimeUnit};
use std::fmt;
use std::sync::Arc;

/// Cap strikes this close to the highest floor strike are the same strike.
const STRIKE_TOLERANCE: Real = 1.0e-7;

/// The quotes behind a [`CPICapFloorTermPriceSurface`] and their conventions.
#[derive(Clone)]
pub struct CPICapFloorPriceQuotes {
    /// The nominal for which the prices are quoted.
    pub nominal: Real,
    /// The inflation rate used for maturities without any inflation period.
    pub base_rate: Rate,
    /// The observation lag of the quoted options.
    pub observation_lag: Period,
    /// Adjusts the maturities.
    pub calendar: Calendar,
    /// Adjusts the maturities.
    pub convention: BusinessDayConvention,
    /// Measures times on the surface.
    pub day_counter: DayCounter,
    /// The index; it needs a zero-inflation curve.
    pub index: Arc<ZeroInflationIndex>,
    /// How the index is observed.
    pub observation_interpolation: CpiInterpolationType,
    /// The nominal discount curve.
    pub nominal_term_structure: Arc<dyn YieldTermStructure>,
    /// The cap strikes, increasing, as yearly inflation rates.
    pub cap_strikes: Vec<Rate>,
    /// The floor strikes, increasing, as yearly inflation rates.
    pub floor_strikes: Vec<Rate>,
    /// The maturities, increasing, in whole years or months.
    pub maturities: Vec<Period>,
    /// The cap prices; one row per strike, one column per maturity.
    pub cap_prices: Matrix,
    /// The floor prices; one row per strike, one column per maturity.
    pub floor_prices: Matrix,
}

impl fmt::Debug for CPICapFloorPriceQuotes {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CPICapFloorPriceQuotes")
            .field("nominal", &self.nominal)
            .field("observation_lag", &self.observation_lag)
            .field("index", &self.index)
            .field("cap_strikes", &self.cap_strikes)
            .field("floor_strikes", &self.floor_strikes)
            .field("maturities", &self.maturities)
            .finish_non_exhaustive()
    }
}

impl CPICapFloorPriceQuotes {
    fn validate(&self) -> Result<()> {
        ql_require!(
            self.nominal > 0.0 && self.nominal.is_finite(),
            "nominal ({}) must be positive",
            self.nominal
        );
        ql_require!(
            self.index.zero_inflation_term_structure().is_some(),
            "zero-inflation term structure missing from index"
        );
        ql_require!(self.floor_strikes.len() > 1, "not enough floor strikes");
        ql_require!(self.cap_strikes.len() > 1, "not enough cap strikes");
        ql_require!(self.maturities.len() > 1, "not enough maturities");
        for (what, strikes, prices) in [
            ("floor", &self.floor_strikes, &self.floor_prices),
            ("cap", &self.cap_strikes, &self.cap_prices),
        ] {
            ql_require!(
                prices.rows() == strikes.len() && prices.columns() == self.maturities.len(),
                "{what} price matrix ({}x{}) does not match {} strikes and {} maturities",
                prices.rows(),
                prices.columns(),
                strikes.len(),
                self.maturities.len()
            );
        }
        ql_require!(
            self.maturities[0].length() > 0,
            "non-positive maturity ({})",
            self.maturities[0]
        );
        for w in self.maturities.windows(2) {
            ql_require!(
                w[1] > w[0],
                "non-increasing maturities ({}, {})",
                w[0],
                w[1]
            );
        }
        for j in 0..self.maturities.len() {
            check_prices("floor", &self.floor_prices, j, |next, previous| {
                next >= previous
            })?;
            check_prices("cap", &self.cap_prices, j, |next, previous| {
                next <= previous
            })?;
        }
        Ok(())
    }

    /// The floor strikes, followed by the cap strikes above them.
    fn all_strikes(&self) -> Result<Vec<Rate>> {
        let highest_floor = self.floor_strikes[self.floor_strikes.len() - 1];
        let mut strikes = self.floor_strikes.clone();
        strikes.extend(
            self.cap_strikes
                .iter()
                .filter(|&&k| k > highest_floor + STRIKE_TOLERANCE),
        );
        ql_require!(strikes.len() > 2, "overall not enough strikes");
        for w in strikes.windows(2) {
            ql_require!(w[1] > w[0], "non-increasing strikes ({}, {})", w[0], w[1]);
        }
        Ok(strikes)
    }
}

fn check_prices(
    what: &str,
    prices: &Matrix,
    maturity: usize,
    ordered: impl Fn(Real, Real) -> bool,
) -> Result<()> {
    for i in 0..prices.rows() {
        let price = prices[(i, maturity)];
        ql_require!(price > 0.0, "non-positive {what} price: {price}");
        if i > 0 {
            let previous = prices[(i - 1, maturity)];
            ql_require!(
                ordered(price, previous),
                "{what} prices not monotonic in the strike: {previous} then {price}"
            );
        }
    }
    Ok(())
}

/// A maturity in years, as used by the quoting convention of the strikes.
fn maturity_years(maturity: Period) -> Result<Time> {
    match maturity.units() {
        TimeUnit::Years => Ok(Real::from(maturity.length())),
        TimeUnit::Months => Ok(Real::from(maturity.length()) / 12.0),
        _ => Err(QlError::InvalidArgument(format!(
            "maturity ({maturity}) must be given in months or years"
        ))),
    }
}

/// Prices of zero-inflation caps and floors for all strikes
/// (`QuantLib::InterpolatedCPICapFloorTermPriceSurface`).
///
/// Quotes exist for high cap strikes and low floor strikes. As these options
/// have a single payment, put/call parity with the forward inflation of the
/// index gives the missing prices, and both tables are then interpolated; they
/// are also extrapolated without limits.
///
/// # Deviations from C++
///
/// - C++ raises growth factors to the *number* in the maturity whatever its
///   unit, so 18 months count as 18 years. Here they count as 1.5 years;
///   maturities in days or weeks are rejected.
/// - C++ applies put/call parity per unit of nominal even if the prices are
///   quoted for another nominal. Here parity is applied to the quoted nominal.
/// - The evaluation date is passed in, and the abstract base class is gone.
#[derive(Debug, Clone)]
pub struct CPICapFloorTermPriceSurface {
    quotes: CPICapFloorPriceQuotes,
    header: TermStructureHeader,
    evaluation_date: Date,
    strikes: Vec<Rate>,
    cap_prices: Interpolation2D,
    floor_prices: Interpolation2D,
}

impl CPICapFloorTermPriceSurface {
    /// The surface through `quotes`, interpolated by `interpolator` with times
    /// as `x` and strikes as `y`.
    ///
    /// # Errors
    ///
    /// Returns an error if the index has no curve, there are fewer than two
    /// strikes or maturities, the sizes do not match, strikes or maturities
    /// are not increasing, or prices are not positive and monotonic in the
    /// strike.
    pub fn new(
        evaluation_date: Date,
        quotes: CPICapFloorPriceQuotes,
        interpolator: &impl Interpolator2D,
    ) -> Result<Self> {
        quotes.validate()?;
        let strikes = quotes.all_strikes()?;
        let header = TermStructureHeader::from_settlement_days(
            evaluation_date,
            0,
            quotes.calendar.clone(),
            quotes.day_counter.clone(),
        )?;
        let market = Market {
            quotes: &quotes,
            reference_date: header.reference_date(),
            evaluation_date,
        };
        let (caps, floors) = market.complete_prices(&strikes)?;
        let times = quotes
            .maturities
            .iter()
            .map(|&m| {
                Ok(quotes
                    .day_counter
                    .year_fraction(market.reference_date, market.option_date(m)?))
            })
            .collect::<Result<Vec<Time>>>()?;
        let interpolate = |prices| -> Result<Interpolation2D> {
            let mut surface = interpolator.interpolate(times.clone(), strikes.clone(), prices)?;
            surface.enable_extrapolation();
            Ok(surface)
        };
        let (cap_prices, floor_prices) = (interpolate(caps)?, interpolate(floors)?);
        Ok(Self {
            quotes,
            header,
            evaluation_date,
            strikes,
            cap_prices,
            floor_prices,
        })
    }

    const fn market(&self) -> Market<'_> {
        Market {
            quotes: &self.quotes,
            reference_date: self.header.reference_date(),
            evaluation_date: self.evaluation_date,
        }
    }

    /// The quotes the surface was built from.
    #[must_use]
    pub const fn quotes(&self) -> &CPICapFloorPriceQuotes {
        &self.quotes
    }

    /// The date from which times are measured.
    #[must_use]
    pub const fn reference_date(&self) -> Date {
        self.header.reference_date()
    }

    /// The strikes of the surface: those of the floors and, above them, those
    /// of the caps.
    #[must_use]
    pub fn strikes(&self) -> &[Rate] {
        &self.strikes
    }

    /// The payment date of an option with the given maturity.
    ///
    /// # Errors
    ///
    /// Returns an error if the date is out of range.
    pub fn option_date_from_tenor(&self, maturity: Period) -> Result<Date> {
        self.market().option_date(maturity)
    }

    /// The yearly inflation rate up to `maturity` forecast by the index.
    ///
    /// # Errors
    ///
    /// Returns an error if a fixing is missing or cannot be forecast.
    pub fn atm_rate(&self, maturity: Date) -> Result<Rate> {
        self.market().atm_rate(maturity)
    }

    /// The price of the out-of-the-money option: a cap for strikes above the
    /// at-the-money rate, otherwise a floor.
    ///
    /// # Errors
    ///
    /// Returns an error if the at-the-money rate is not available.
    pub fn price(&self, maturity: Date, strike: Rate) -> Result<Real> {
        if strike > self.atm_rate(maturity)? {
            self.cap_price(maturity, strike)
        } else {
            self.floor_price(maturity, strike)
        }
    }

    /// The price of a cap for the quoted nominal.
    ///
    /// # Errors
    ///
    /// Returns an error if the interpolation fails.
    pub fn cap_price(&self, maturity: Date, strike: Rate) -> Result<Real> {
        self.cap_prices.value(self.time(maturity), strike)
    }

    /// The price of a floor for the quoted nominal.
    ///
    /// # Errors
    ///
    /// Returns an error if the interpolation fails.
    pub fn floor_price(&self, maturity: Date, strike: Rate) -> Result<Real> {
        self.floor_prices.value(self.time(maturity), strike)
    }

    fn time(&self, date: Date) -> Time {
        self.quotes
            .day_counter
            .year_fraction(self.reference_date(), date)
    }
}

/// Market data needed while the surface is being built.
struct Market<'a> {
    quotes: &'a CPICapFloorPriceQuotes,
    reference_date: Date,
    evaluation_date: Date,
}

impl Market<'_> {
    fn option_date(&self, maturity: Period) -> Result<Date> {
        let date = self.reference_date.checked_add_period(maturity)?;
        Ok(self.quotes.calendar.adjust(date, self.quotes.convention))
    }

    fn atm_rate(&self, maturity: Date) -> Result<Rate> {
        let q = self.quotes;
        let fixing = |date| {
            Cpi::lagged_fixing(
                &q.index,
                date,
                self.evaluation_date,
                q.observation_lag,
                q.observation_interpolation,
            )
        };
        let growth = fixing(maturity)? / fixing(self.reference_date)?;
        let time = inflation_year_fraction(
            q.index.frequency(),
            q.observation_interpolation == CpiInterpolationType::Linear,
            &q.day_counter,
            self.reference_date.checked_sub_period(q.observation_lag)?,
            maturity.checked_sub_period(q.observation_lag)?,
        )?;
        Ok(if time > 0.0 {
            growth.powf(1.0 / time) - 1.0
        } else {
            q.base_rate
        })
    }

    /// Cap and floor prices for all `strikes`, by put/call parity where there
    /// is no quote.
    fn complete_prices(&self, strikes: &[Rate]) -> Result<(Matrix, Matrix)> {
        let q = self.quotes;
        let mut caps = Matrix::zeros(strikes.len(), q.maturities.len());
        let mut floors = caps.clone();
        for (j, &maturity) in q.maturities.iter().enumerate() {
            let date = self.option_date(maturity)?;
            let years = maturity_years(maturity)?;
            let discount = q.nominal * q.nominal_term_structure.discount(date, false)?;
            let forward = (1.0 + self.atm_rate(date)?).powf(years);
            for (i, &strike) in strikes.iter().enumerate() {
                let quoted = |quoted_strikes: &[Rate], prices: &Matrix| {
                    quoted_strikes
                        .iter()
                        .position(|&k| close_enough(k, strike))
                        .map(|row| prices[(row, j)])
                };
                let parity = discount * (forward - (1.0 + strike).powf(years));
                let cap = quoted(&q.cap_strikes, &q.cap_prices);
                let floor = quoted(&q.floor_strikes, &q.floor_prices);
                let (cap, floor) = match (cap, floor) {
                    (Some(cap), Some(floor)) => (cap, floor),
                    (Some(cap), None) => (cap, cap - parity),
                    (None, Some(floor)) => (floor + parity, floor),
                    (None, None) => {
                        return Err(QlError::InvalidOperation(format!(
                            "no price for strike {strike}"
                        )));
                    }
                };
                caps[(i, j)] = cap;
                floors[(i, j)] = floor;
            }
        }
        Ok((caps, floors))
    }
}
