//! Year-on-year inflation cap/floor price surfaces and optionlet volatility strippers
//! matching `ql/experimental/inflation/{yoycapfloortermpricesurface,
//! yoyinflationoptionletvolatilitystructure2,piecewiseyoyoptionletvolatility,
//! yoyoptionlethelpers,yoyoptionletstripper,interpolatedyoyoptionletstripper,
//! kinterpolatedyoyoptionletvolatilitysurface}.{hpp,cpp}`.

use crate::bootstrap::{BootstrapHelper, BootstrapTraits, BootstrappableCurve, IterativeBootstrap};
use crate::inflation::inflation_term_structure::{YoYInflationTermStructure, inflation_period};
use crate::inflation::piecewise::PiecewiseYoYInflationCurve;
use crate::termstructure::{TermStructure, TermStructureHeader};
use crate::volatility::inflation_vol::YoYOptionletVolatilitySurface;
use crate::volatility::vol_term_structure::{VolatilityTermStructure, VolatilityType};
use crate::yields::YieldTermStructure;
use rustingale_core::{
    Natural, QlError, Rate, Real, Result, Size, Time, Volatility, close_enough, ql_require,
};
use rustingale_math::interpolations::{
    Extrapolator, Interpolation, Interpolation2D, Interpolator, Interpolator2D, Linear,
};
use rustingale_math::matrix::Matrix;
use rustingale_math::solvers1d::Brent;
use rustingale_time::calendars::Target;
use rustingale_time::daycounters::Actual365Fixed;
use rustingale_time::{
    BusinessDayConvention, Calendar, Date, DayCounter, Frequency, Period, TimeUnit,
};
use std::sync::{Arc, RwLock};

fn lock_err() -> QlError {
    QlError::InvalidOperation("rwlock poisoned".into())
}

// ---------------------------------------------------------------------------
// Decoupled YoY Pricing Provider
// ---------------------------------------------------------------------------

/// Decoupled pricing and instrument-building provider for YoY inflation
/// price surfaces and optionlet strippers.
///
/// Implemented in tests and downstream crates using `rustingale-indexes` (`YoYInflationIndex`)
/// and `rustingale-cashflows` (`YoYInflationLeg`, `BlackYoYInflationCouponPricer`,
/// `UnitDisplacedBlackYoYInflationCouponPricer`, `BachelierYoYInflationCouponPricer`)
/// so `rustingale-termstructures` remains free of index/cashflow crate dependencies.
pub trait YoYCapFloorPricingProvider: Send + Sync {
    /// Returns the inflation index frequency.
    fn frequency(&self) -> Frequency;

    /// Builds year-on-year inflation swap bootstrap helpers for the ATM YoY curve.
    #[expect(clippy::too_many_arguments, reason = "swap helper construction inputs")]
    fn make_yoy_swap_helpers(
        &self,
        nominal_ts: &Arc<dyn YieldTermStructure>,
        observation_lag: Period,
        index_is_interpolated: bool,
        calendar: &Calendar,
        bdc: BusinessDayConvention,
        day_counter: &DayCounter,
        maturities: &[Date],
        swap_rates: &[Rate],
    ) -> Result<Vec<Arc<dyn BootstrapHelper<dyn YoYInflationTermStructure>>>>;

    /// Returns `(earliest_fixing_date, latest_fixing_date)` for an `n_years` YoY cap/floor leg.
    fn yoy_cap_floor_fixing_bounds(
        &self,
        calendar: &Calendar,
        fixing_days: Natural,
        observation_lag: Period,
        n_years: usize,
    ) -> Result<(Date, Date)>;

    /// Prices an `n_years` YoY cap (`is_cap = true`) or floor (`is_cap = false`)
    /// with `notional` and `strike` under `yoy_ts` and `vol_surface`.
    #[expect(clippy::too_many_arguments, reason = "YoY cap/floor pricing inputs")]
    fn price_yoy_cap_floor(
        &self,
        is_cap: bool,
        notional: Real,
        strike: Rate,
        calendar: &Calendar,
        fixing_days: Natural,
        observation_lag: Period,
        n_years: usize,
        yoy_ts: &Arc<dyn YoYInflationTermStructure>,
        vol_surface: &dyn YoYOptionletVolatilitySurface,
    ) -> Result<Real>;
}

// ---------------------------------------------------------------------------
// YoYCapFloorTermPriceSurface
// ---------------------------------------------------------------------------

/// Abstract base interface for year-on-year inflation cap and floor term-price
/// surfaces (`QuantLib::YoYCapFloorTermPriceSurface`).
pub trait YoYCapFloorTermPriceSurface: TermStructure {
    /// Returns `true` if the underlying YoY index is interpolated.
    fn index_is_interpolated(&self) -> bool;

    /// Returns the observation lag.
    fn observation_lag(&self) -> Period;

    /// Returns the inflation index frequency.
    fn frequency(&self) -> Frequency;

    /// Returns the business day convention.
    fn business_day_convention(&self) -> BusinessDayConvention;

    /// Returns the fixing days.
    fn fixing_days(&self) -> Natural;

    /// Returns the base date of the derived YoY inflation term structure.
    fn base_date(&self) -> Date;

    /// Returns `(times, rates)` for the ATM YoY swap curve implied by put-call parity.
    fn atm_yoy_swap_time_rates(&self) -> (&[Time], &[Rate]);

    /// Returns `(dates, rates)` for the ATM YoY swap curve implied by put-call parity.
    fn atm_yoy_swap_date_rates(&self) -> (&[Date], &[Rate]);

    /// Returns the derived YoY inflation term structure.
    fn yoy_ts(&self) -> &Arc<dyn YoYInflationTermStructure>;

    /// Returns the cap or floor price at maturity date `d` and strike `k`.
    fn price(&self, d: Date, k: Rate) -> Result<Real>;

    /// Returns the cap price at maturity date `d` and strike `k`.
    fn cap_price(&self, d: Date, k: Rate) -> Result<Real>;

    /// Returns the floor price at maturity date `d` and strike `k`.
    fn floor_price(&self, d: Date, k: Rate) -> Result<Real>;

    /// Returns the ATM YoY swap rate at maturity date `d`.
    fn atm_yoy_swap_rate(&self, d: Date, extrapolate: bool) -> Result<Rate>;

    /// Returns the ATM forward YoY rate at date `d` with observation lag `obs_lag`
    /// (pass `Period::new(-1, TimeUnit::Days)` to use the surface's default lag).
    fn atm_yoy_rate(&self, d: Date, obs_lag: Period, extrapolate: bool) -> Result<Rate>;

    /// Returns all merged strikes (floors then caps above `max_floor_strike`).
    fn strikes(&self) -> &[Rate];

    /// Returns cap strikes.
    fn cap_strikes(&self) -> &[Rate];

    /// Returns floor strikes.
    fn floor_strikes(&self) -> &[Rate];

    /// Returns option maturities as tenors.
    fn maturities(&self) -> &[Period];

    /// Converts an option tenor `p` into a date (`reference_date + p`).
    fn yoy_option_date_from_tenor(&self, p: Period) -> Result<Date> {
        self.reference_date().checked_add_period(p)
    }

    /// Returns the minimum strike.
    fn min_strike(&self) -> Rate {
        self.strikes()[0]
    }

    /// Returns the maximum strike.
    fn max_strike(&self) -> Rate {
        let s = self.strikes();
        s[s.len() - 1]
    }

    /// Returns the minimum maturity date.
    fn min_maturity(&self) -> Result<Date> {
        self.yoy_option_date_from_tenor(self.maturities()[0])
    }

    /// Returns the maximum maturity date.
    fn max_maturity(&self) -> Result<Date> {
        let m = self.maturities();
        self.yoy_option_date_from_tenor(m[m.len() - 1])
    }

    /// Returns the cap or floor price at option tenor `d` and strike `k`.
    fn price_tenor(&self, d: Period, k: Rate) -> Result<Real> {
        self.price(self.yoy_option_date_from_tenor(d)?, k)
    }

    /// Returns the cap price at option tenor `d` and strike `k`.
    fn cap_price_tenor(&self, d: Period, k: Rate) -> Result<Real> {
        self.cap_price(self.yoy_option_date_from_tenor(d)?, k)
    }

    /// Returns the floor price at option tenor `d` and strike `k`.
    fn floor_price_tenor(&self, d: Period, k: Rate) -> Result<Real> {
        self.floor_price(self.yoy_option_date_from_tenor(d)?, k)
    }

    /// Returns the ATM YoY swap rate at option tenor `d`.
    fn atm_yoy_swap_rate_tenor(&self, d: Period, extrapolate: bool) -> Result<Rate> {
        self.atm_yoy_swap_rate(self.yoy_option_date_from_tenor(d)?, extrapolate)
    }

    /// Returns the ATM forward YoY rate at option tenor `d`.
    fn atm_yoy_rate_tenor(&self, d: Period, obs_lag: Period, extrapolate: bool) -> Result<Rate> {
        self.atm_yoy_rate(self.yoy_option_date_from_tenor(d)?, obs_lag, extrapolate)
    }
}

// ---------------------------------------------------------------------------
// InterpolatedYoYCapFloorTermPriceSurface
// ---------------------------------------------------------------------------

/// Interpolated year-on-year cap/floor term-price surface
/// (`QuantLib::InterpolatedYoYCapFloorTermPriceSurface`).
#[derive(Clone)]
pub struct InterpolatedYoYCapFloorTermPriceSurface {
    header: TermStructureHeader,
    fixing_days: Natural,
    bdc: BusinessDayConvention,
    observation_lag: Period,
    frequency: Frequency,
    index_is_interpolated: bool,
    c_strikes: Vec<Rate>,
    f_strikes: Vec<Rate>,
    cf_strikes: Vec<Rate>,
    cf_maturities: Vec<Period>,
    cap_price_interp: Interpolation2D,
    floor_price_interp: Interpolation2D,
    atm_yoy_swap_time_rates: (Vec<Time>, Vec<Rate>),
    atm_yoy_swap_date_rates: (Vec<Date>, Vec<Rate>),
    atm_yoy_swap_rate_curve: Interpolation,
    yoy_ts: Arc<dyn YoYInflationTermStructure>,
}

impl std::fmt::Debug for InterpolatedYoYCapFloorTermPriceSurface {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("InterpolatedYoYCapFloorTermPriceSurface")
            .field("reference_date", &self.header.reference_date())
            .field("observation_lag", &self.observation_lag)
            .field("frequency", &self.frequency)
            .field("index_is_interpolated", &self.index_is_interpolated)
            .field("n_strikes", &self.cf_strikes.len())
            .field("n_maturities", &self.cf_maturities.len())
            .finish_non_exhaustive()
    }
}

impl InterpolatedYoYCapFloorTermPriceSurface {
    /// Creates an `InterpolatedYoYCapFloorTermPriceSurface`, finds the ATM YoY swap curve
    /// by put-call parity intersection, and bootstraps the implied [`YoYInflationTermStructure`].
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors QuantLib C++ constructor"
    )]
    #[expect(
        clippy::too_many_lines,
        reason = "mirrors QuantLib InterpolatedYoYCapFloorTermPriceSurface constructor"
    )]
    pub fn new<I2D: Interpolator2D, I1D: Interpolator>(
        eval_date: Date,
        fixing_days: Natural,
        yy_lag: Period,
        provider: &dyn YoYCapFloorPricingProvider,
        index_is_interpolated: bool,
        nominal_ts: &Arc<dyn YieldTermStructure>,
        day_counter: DayCounter,
        calendar: Calendar,
        bdc: BusinessDayConvention,
        c_strikes: &[Rate],
        f_strikes: &[Rate],
        cf_maturities: &[Period],
        c_price: &Matrix,
        f_price: &Matrix,
        interpolator_2d: &I2D,
        interpolator_1d: &I1D,
    ) -> Result<Self> {
        ql_require!(f_strikes.len() > 1, "not enough floor strikes");
        ql_require!(c_strikes.len() > 1, "not enough cap strikes");
        ql_require!(cf_maturities.len() > 1, "not enough maturities");
        ql_require!(
            f_strikes.len() == f_price.rows(),
            "floor strikes vs floor price rows not equal"
        );
        ql_require!(
            c_strikes.len() == c_price.rows(),
            "cap strikes vs cap price rows not equal"
        );
        ql_require!(
            cf_maturities.len() == f_price.columns(),
            "maturities vs floor price columns not equal"
        );
        ql_require!(
            cf_maturities.len() == c_price.columns(),
            "maturities vs cap price columns not equal"
        );

        for j in 0..cf_maturities.len() {
            ql_require!(
                cf_maturities[j] > Period::new(0, TimeUnit::Days),
                "non-positive maturities"
            );
            if j > 0 {
                ql_require!(
                    cf_maturities[j] > cf_maturities[j - 1],
                    "non-increasing maturities"
                );
            }
            for i in 0..f_price.rows() {
                ql_require!(
                    f_price[(i, j)] > 0.0,
                    "non-positive floor price: {}",
                    f_price[(i, j)]
                );
                if i > 0 {
                    ql_require!(
                        f_price[(i, j)] >= f_price[(i - 1, j)],
                        "non-increasing floor prices"
                    );
                }
            }
            for i in 0..c_price.rows() {
                ql_require!(
                    c_price[(i, j)] > 0.0,
                    "non-positive cap price: {}",
                    c_price[(i, j)]
                );
                if i > 0 {
                    ql_require!(
                        c_price[(i, j)] <= c_price[(i - 1, j)],
                        "non-decreasing cap prices"
                    );
                }
            }
        }

        let mut cf_strikes = f_strikes.to_vec();
        let eps = 1.0e-7;
        let max_f_strike = f_strikes[f_strikes.len() - 1];
        for &k in c_strikes {
            if k > max_f_strike + eps {
                cf_strikes.push(k);
            }
        }
        ql_require!(cf_strikes.len() > 2, "overall not enough strikes");
        for i in 1..cf_strikes.len() {
            ql_require!(
                cf_strikes[i] > cf_strikes[i - 1],
                "cf_strikes not increasing"
            );
        }

        let header =
            TermStructureHeader::from_settlement_days(eval_date, 0, calendar, day_counter)?;
        let ref_date = header.reference_date();
        let dc = header.day_counter();

        let mut cf_maturity_times = Vec::with_capacity(cf_maturities.len());
        for &p in cf_maturities {
            let d = ref_date.checked_add_period(p)?;
            cf_maturity_times.push(dc.year_fraction(ref_date, d));
        }

        let mut cap_price_interp = interpolator_2d.interpolate(
            cf_maturity_times.clone(),
            c_strikes.to_vec(),
            c_price.clone(),
        )?;
        cap_price_interp.enable_extrapolation();

        let mut floor_price_interp = interpolator_2d.interpolate(
            cf_maturity_times.clone(),
            f_strikes.to_vec(),
            f_price.clone(),
        )?;
        floor_price_interp.enable_extrapolation();

        let (atm_yoy_swap_time_rates, atm_yoy_swap_date_rates) = Self::intersect(
            ref_date,
            nominal_ts,
            c_strikes,
            f_strikes,
            cf_maturities,
            &cf_maturity_times,
            &cap_price_interp,
            &floor_price_interp,
        )?;

        let atm_yoy_swap_rate_curve = interpolator_1d.interpolate(
            atm_yoy_swap_time_rates.0.clone(),
            atm_yoy_swap_time_rates.1.clone(),
        )?;

        let frequency = provider.frequency();
        let yoy_ts = Self::calculate_yoy_term_structure(
            ref_date,
            header.calendar(),
            bdc,
            dc,
            yy_lag,
            frequency,
            index_is_interpolated,
            nominal_ts,
            cf_maturities,
            &atm_yoy_swap_rate_curve,
            provider,
        )?;

        Ok(Self {
            header,
            fixing_days,
            bdc,
            observation_lag: yy_lag,
            frequency,
            index_is_interpolated,
            c_strikes: c_strikes.to_vec(),
            f_strikes: f_strikes.to_vec(),
            cf_strikes,
            cf_maturities: cf_maturities.to_vec(),
            cap_price_interp,
            floor_price_interp,
            atm_yoy_swap_time_rates,
            atm_yoy_swap_date_rates,
            atm_yoy_swap_rate_curve,
            yoy_ts,
        })
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "put-call parity intersection helper"
    )]
    #[expect(
        clippy::type_complexity,
        reason = "returns matching (time-rate, date-rate) pairs"
    )]
    #[expect(
        clippy::too_many_lines,
        reason = "faithful port of QuantLib InterpolatedYoYCapFloorTermPriceSurface::intersect"
    )]
    fn intersect(
        ref_date: Date,
        nominal_ts: &Arc<dyn YieldTermStructure>,
        c_strikes: &[Rate],
        f_strikes: &[Rate],
        cf_maturities: &[Period],
        cf_maturity_times: &[Time],
        cap_price_interp: &Interpolation2D,
        floor_price_interp: &Interpolation2D,
    ) -> Result<((Vec<Time>, Vec<Rate>), (Vec<Date>, Vec<Rate>))> {
        const MAX_SEARCH_RANGE: Real = 0.0201;
        const MAX_EXTRAPOLATION_MATURITY: Real = 5.01;
        const SEARCH_STEP: Real = 0.0050;
        const INTRINSIC_VALUE_ADD_ON: Real = 0.001;

        let n = cf_maturities.len();
        let mut valid_maturity = vec![false; n];
        let mut min_swap_rate_intersection = vec![0.0; n];
        let mut max_swap_rate_intersection = vec![0.0; n];
        let mut tmp_swap_maturities = Vec::new();
        let mut tmp_swap_rates = Vec::new();

        let solver = Brent::new();
        let solver_tolerance = 1.0e-7;
        let last_f_strike = f_strikes[f_strikes.len() - 1];

        for (i, &t) in cf_maturity_times.iter().enumerate() {
            let num_years = t.round() as usize;
            let mut sum_discount = 0.0;
            for j in 0..num_years {
                sum_discount += nominal_ts.discount_time((j + 1) as Real, false)?;
            }

            let mut tmp_min = -1.0e10;
            let mut tmp_max = 1.0e10;
            for &fk in f_strikes {
                let price = floor_price_interp.value_with_extrapolation(t, fk, true)?;
                let min_swap = fk - price / (sum_discount * 10000.0);
                if min_swap > tmp_min {
                    tmp_min = min_swap;
                }
            }
            for &ck in c_strikes {
                let price = cap_price_interp.value_with_extrapolation(t, ck, true)?;
                let max_swap = ck + price / (sum_discount * 10000.0);
                if max_swap < tmp_max {
                    tmp_max = max_swap;
                }
            }
            min_swap_rate_intersection[i] = tmp_min;
            max_swap_rate_intersection[i] = tmp_max;

            let num_trials = (MAX_SEARCH_RANGE / SEARCH_STEP) as usize;
            let mut trials_exceeded = false;
            let f_at_end = floor_price_interp.value_with_extrapolation(t, last_f_strike, true)?;
            let c_at_end = cap_price_interp.value_with_extrapolation(t, last_f_strike, true)?;

            let (lo, hi) = if f_at_end > c_at_end {
                let mut counter = 1usize;
                let mut strike;
                loop {
                    strike = last_f_strike - (counter as Real) * SEARCH_STEP;
                    let fp = floor_price_interp.value_with_extrapolation(t, strike, true)?;
                    let cp = cap_price_interp.value_with_extrapolation(t, strike, true)?;
                    if fp < cp {
                        break;
                    }
                    counter += 1;
                    if counter == num_trials + 1 {
                        trials_exceeded = true;
                        break;
                    }
                }
                (strike, strike + SEARCH_STEP)
            } else {
                let mut counter = 1usize;
                let mut strike;
                loop {
                    strike = last_f_strike + (counter as Real) * SEARCH_STEP;
                    let fp = floor_price_interp.value_with_extrapolation(t, strike, true)?;
                    let cp = cap_price_interp.value_with_extrapolation(t, strike, true)?;
                    if fp > cp {
                        break;
                    }
                    counter += 1;
                    if counter == num_trials + 1 {
                        trials_exceeded = true;
                        break;
                    }
                }
                (strike - SEARCH_STEP, strike)
            };

            let guess = f64::midpoint(lo, hi);
            if trials_exceeded {
                ql_require!(
                    t <= MAX_EXTRAPOLATION_MATURITY,
                    "cap/floor intersection finding failed at t = {t}: no intersection found inside admissible range"
                );
            } else {
                let last_err: std::cell::Cell<Option<QlError>> = std::cell::Cell::new(None);
                let k_i = solver.solve_with_bracket(
                    |k_guess: Real| -> Real {
                        match (
                            cap_price_interp.value_with_extrapolation(t, k_guess, true),
                            floor_price_interp.value_with_extrapolation(t, k_guess, true),
                        ) {
                            (Ok(cp), Ok(fp)) => cp - fp,
                            (Err(e), _) | (_, Err(e)) => {
                                last_err.set(Some(e));
                                Real::NAN
                            }
                        }
                    },
                    solver_tolerance,
                    guess,
                    lo,
                    hi,
                )?;
                if let Some(err) = last_err.take() {
                    return Err(err);
                }
                if k_i <= min_swap_rate_intersection[i] {
                    ql_require!(
                        t <= MAX_EXTRAPOLATION_MATURITY,
                        "cap/floor intersection finding failed at t = {t}: intersection {k_i} is below arbitrage-free lower bound {}",
                        min_swap_rate_intersection[i]
                    );
                } else {
                    tmp_swap_maturities.push(t);
                    tmp_swap_rates.push(k_i);
                    valid_maturity[i] = true;
                }
            }
        }

        let mut time_out_t = Vec::with_capacity(n);
        let mut time_out_r = Vec::with_capacity(n);
        let mut date_out_d = Vec::with_capacity(n);
        let mut date_out_r = Vec::with_capacity(n);
        let mut counter = 0usize;

        for i in 0..n {
            if valid_maturity[i] {
                let d = ref_date.checked_add_period(cf_maturities[counter])?;
                time_out_t.push(tmp_swap_maturities[counter]);
                time_out_r.push(tmp_swap_rates[counter]);
                date_out_d.push(d);
                date_out_r.push(tmp_swap_rates[counter]);
                counter += 1;
            } else {
                let d = ref_date.checked_add_period(cf_maturities[i])?;
                time_out_t.push(cf_maturity_times[i]);
                date_out_d.push(d);
                let mut new_swap_rate = min_swap_rate_intersection[i] + INTRINSIC_VALUE_ADD_ON;
                if new_swap_rate > max_swap_rate_intersection[i] {
                    new_swap_rate =
                        f64::midpoint(min_swap_rate_intersection[i], max_swap_rate_intersection[i]);
                }
                time_out_r.push(new_swap_rate);
                date_out_r.push(new_swap_rate);
            }
        }

        Ok(((time_out_t, time_out_r), (date_out_d, date_out_r)))
    }

    #[expect(clippy::too_many_arguments, reason = "YoY curve bootstrap inputs")]
    fn calculate_yoy_term_structure(
        ref_date: Date,
        calendar: &Calendar,
        bdc: BusinessDayConvention,
        day_counter: &DayCounter,
        observation_lag: Period,
        frequency: Frequency,
        index_is_interpolated: bool,
        nominal_ts: &Arc<dyn YieldTermStructure>,
        cf_maturities: &[Period],
        atm_yoy_swap_rate_curve: &Interpolation,
        provider: &dyn YoYCapFloorPricingProvider,
    ) -> Result<Arc<dyn YoYInflationTermStructure>> {
        const EPS: Real = 1.0e-5;
        let last_maturity_date =
            ref_date.checked_add_period(cf_maturities[cf_maturities.len() - 1])?;
        let n_years = day_counter
            .year_fraction(ref_date, last_maturity_date)
            .round() as usize;

        let nom_ref = nominal_ts.reference_date();
        let mut maturities = Vec::with_capacity(n_years);
        let mut swap_rates = Vec::with_capacity(n_years);
        for i in 1..=n_years {
            let maturity = nom_ref.checked_add_period(Period::new(i as i32, TimeUnit::Years))?;
            let t = day_counter.year_fraction(ref_date, maturity);
            let rate = atm_yoy_swap_rate_curve.value_with_extrapolation(t, true)?;
            maturities.push(maturity);
            swap_rates.push(rate);
        }

        let helpers = provider.make_yoy_swap_helpers(
            nominal_ts,
            observation_lag,
            index_is_interpolated,
            calendar,
            bdc,
            day_counter,
            &maturities,
            &swap_rates,
        )?;

        let lagged_nom_ref = nom_ref.checked_sub_period(observation_lag)?;
        let base_date = inflation_period(lagged_nom_ref, frequency)?.0;
        let base_yoy_rate = atm_yoy_swap_rate_curve.value_with_extrapolation(0.0, true)?;

        let curve = PiecewiseYoYInflationCurve::<Linear>::new(
            nom_ref,
            base_date,
            base_yoy_rate,
            frequency,
            day_counter.clone(),
            helpers.clone(),
            None,
            Linear,
        )?;

        for (i, helper) in helpers.iter().enumerate() {
            let mat = ref_date.checked_add_period(Period::new((i + 1) as i32, TimeUnit::Years))?;
            let t = day_counter.year_fraction(ref_date, mat);
            let original = atm_yoy_swap_rate_curve.value_with_extrapolation(t, true)?;
            let implied = helper.implied_quote(&curve)?;
            ql_require!(
                (implied - original).abs() < EPS,
                "could not reprice helper {i}, data {original}, implied quote {implied}"
            );
        }

        Ok(Arc::new(curve))
    }
}

impl Extrapolator for InterpolatedYoYCapFloorTermPriceSurface {
    fn enable_extrapolation(&mut self) {
        self.header.enable_extrapolation();
    }

    fn disable_extrapolation(&mut self) {
        self.header.disable_extrapolation();
    }

    fn allows_extrapolation(&self) -> bool {
        self.header.allows_extrapolation()
    }
}

impl TermStructure for InterpolatedYoYCapFloorTermPriceSurface {
    fn day_counter(&self) -> &DayCounter {
        self.header.day_counter()
    }

    fn reference_date(&self) -> Date {
        self.header.reference_date()
    }

    fn max_date(&self) -> Date {
        self.yoy_ts.max_date()
    }

    fn calendar(&self) -> &Calendar {
        self.header.calendar()
    }

    fn settlement_days(&self) -> Option<Natural> {
        self.header.settlement_days()
    }
}

impl YoYCapFloorTermPriceSurface for InterpolatedYoYCapFloorTermPriceSurface {
    fn index_is_interpolated(&self) -> bool {
        self.index_is_interpolated
    }

    fn observation_lag(&self) -> Period {
        self.observation_lag
    }

    fn frequency(&self) -> Frequency {
        self.frequency
    }

    fn business_day_convention(&self) -> BusinessDayConvention {
        self.bdc
    }

    fn fixing_days(&self) -> Natural {
        self.fixing_days
    }

    fn base_date(&self) -> Date {
        self.yoy_ts.base_date()
    }

    fn atm_yoy_swap_time_rates(&self) -> (&[Time], &[Rate]) {
        (
            &self.atm_yoy_swap_time_rates.0,
            &self.atm_yoy_swap_time_rates.1,
        )
    }

    fn atm_yoy_swap_date_rates(&self) -> (&[Date], &[Rate]) {
        (
            &self.atm_yoy_swap_date_rates.0,
            &self.atm_yoy_swap_date_rates.1,
        )
    }

    fn yoy_ts(&self) -> &Arc<dyn YoYInflationTermStructure> {
        &self.yoy_ts
    }

    fn price(&self, d: Date, k: Rate) -> Result<Real> {
        let atm = self.atm_yoy_swap_rate(d, true)?;
        if k > atm {
            self.cap_price(d, k)
        } else {
            self.floor_price(d, k)
        }
    }

    fn cap_price(&self, d: Date, k: Rate) -> Result<Real> {
        let t = self.time_from_reference(d);
        self.cap_price_interp.value_with_extrapolation(t, k, true)
    }

    fn floor_price(&self, d: Date, k: Rate) -> Result<Real> {
        let t = self.time_from_reference(d);
        self.floor_price_interp.value_with_extrapolation(t, k, true)
    }

    fn atm_yoy_swap_rate(&self, d: Date, extrapolate: bool) -> Result<Rate> {
        let t = self.time_from_reference(d);
        self.atm_yoy_swap_rate_curve
            .value_with_extrapolation(t, extrapolate)
    }

    fn atm_yoy_rate(&self, d: Date, obs_lag: Period, extrapolate: bool) -> Result<Rate> {
        let p = if obs_lag == Period::new(-1, TimeUnit::Days) {
            self.observation_lag
        } else {
            obs_lag
        };
        let lagged = d.checked_sub_period(p)?;
        self.yoy_ts.yoy_rate(lagged, extrapolate)
    }

    fn strikes(&self) -> &[Rate] {
        &self.cf_strikes
    }

    fn cap_strikes(&self) -> &[Rate] {
        &self.c_strikes
    }

    fn floor_strikes(&self) -> &[Rate] {
        &self.f_strikes
    }

    fn maturities(&self) -> &[Period] {
        &self.cf_maturities
    }
}

// ---------------------------------------------------------------------------
// InterpolatedYoYOptionletVolatilityCurve & PiecewiseYoYOptionletVolatilityCurve
// ---------------------------------------------------------------------------

/// Interpolated flat-smile YoY optionlet volatility curve
/// (`QuantLib::InterpolatedYoYOptionletVolatilityCurve`).
#[derive(Clone)]
pub struct InterpolatedYoYOptionletVolatilityCurve<I1D: Interpolator + Clone + 'static = Linear> {
    header: TermStructureHeader,
    bdc: BusinessDayConvention,
    observation_lag: Period,
    frequency: Frequency,
    index_is_interpolated: bool,
    min_strike: Rate,
    max_strike: Rate,
    base_level: Volatility,
    dates: Vec<Date>,
    times: Vec<Time>,
    data: Vec<Volatility>,
    interpolation: Interpolation,
    max_date: Date,
    _interpolator: std::marker::PhantomData<I1D>,
}

impl<I1D: Interpolator + Clone + 'static> std::fmt::Debug
    for InterpolatedYoYOptionletVolatilityCurve<I1D>
{
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("InterpolatedYoYOptionletVolatilityCurve")
            .field("reference_date", &self.header.reference_date())
            .field("observation_lag", &self.observation_lag)
            .field("frequency", &self.frequency)
            .field("index_is_interpolated", &self.index_is_interpolated)
            .field("n_dates", &self.dates.len())
            .finish_non_exhaustive()
    }
}

impl<I1D: Interpolator + Clone + 'static> InterpolatedYoYOptionletVolatilityCurve<I1D> {
    /// Creates an `InterpolatedYoYOptionletVolatilityCurve`.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors QuantLib C++ constructor"
    )]
    pub fn new(
        eval_date: Date,
        settlement_days: Natural,
        calendar: Calendar,
        bdc: BusinessDayConvention,
        day_counter: DayCounter,
        observation_lag: Period,
        frequency: Frequency,
        index_is_interpolated: bool,
        dates: &[Date],
        vols: &[Volatility],
        min_strike: Rate,
        max_strike: Rate,
        interpolator: &I1D,
    ) -> Result<Self> {
        ql_require!(
            dates.len() == vols.len(),
            "must have same number of dates and vols: {} vs {}",
            dates.len(),
            vols.len()
        );
        ql_require!(
            dates.len() > 1,
            "must have at least two dates: {}",
            dates.len()
        );
        let header = TermStructureHeader::from_settlement_days(
            eval_date,
            settlement_days,
            calendar,
            day_counter,
        )?;
        let ref_date = header.reference_date();
        let dc = header.day_counter();
        let times: Vec<Time> = dates
            .iter()
            .map(|&d| dc.year_fraction(ref_date, d))
            .collect();
        let interpolation = interpolator.interpolate(times.clone(), vols.to_vec())?;

        let lagged = ref_date.checked_sub_period(observation_lag)?;
        let base_date = if index_is_interpolated {
            lagged
        } else {
            inflation_period(lagged, frequency)?.0
        };
        let base_time = dc.year_fraction(ref_date, base_date);
        let base_level = interpolation.value_with_extrapolation(base_time, true)?;
        let x_max = interpolation.x_max();
        let max_date = header.calendar().advance_period(
            ref_date,
            Period::new(x_max.ceil() as i32, TimeUnit::Years),
            bdc,
            false,
        )?;

        Ok(Self {
            header,
            bdc,
            observation_lag,
            frequency,
            index_is_interpolated,
            min_strike,
            max_strike,
            base_level,
            dates: dates.to_vec(),
            times,
            data: vols.to_vec(),
            interpolation,
            max_date,
            _interpolator: std::marker::PhantomData,
        })
    }

    /// Returns the pillar dates.
    #[inline]
    pub fn dates(&self) -> &[Date] {
        &self.dates
    }

    /// Returns the pillar times.
    #[inline]
    pub fn times(&self) -> &[Time] {
        &self.times
    }

    /// Returns the volatility values at the pillar dates.
    #[inline]
    pub fn data(&self) -> &[Volatility] {
        &self.data
    }
}

impl<I1D: Interpolator + Clone + 'static> Extrapolator
    for InterpolatedYoYOptionletVolatilityCurve<I1D>
{
    fn enable_extrapolation(&mut self) {
        self.header.enable_extrapolation();
    }

    fn disable_extrapolation(&mut self) {
        self.header.disable_extrapolation();
    }

    fn allows_extrapolation(&self) -> bool {
        self.header.allows_extrapolation()
    }
}

impl<I1D: Interpolator + Clone + 'static> TermStructure
    for InterpolatedYoYOptionletVolatilityCurve<I1D>
{
    fn day_counter(&self) -> &DayCounter {
        self.header.day_counter()
    }

    fn reference_date(&self) -> Date {
        self.header.reference_date()
    }

    fn max_date(&self) -> Date {
        self.max_date
    }

    fn calendar(&self) -> &Calendar {
        self.header.calendar()
    }

    fn settlement_days(&self) -> Option<Natural> {
        self.header.settlement_days()
    }
}

impl<I1D: Interpolator + Clone + 'static> VolatilityTermStructure
    for InterpolatedYoYOptionletVolatilityCurve<I1D>
{
    fn business_day_convention(&self) -> BusinessDayConvention {
        self.bdc
    }

    fn min_strike(&self) -> Rate {
        self.min_strike
    }

    fn max_strike(&self) -> Rate {
        self.max_strike
    }
}

impl<I1D: Interpolator + Clone + 'static> YoYOptionletVolatilitySurface
    for InterpolatedYoYOptionletVolatilityCurve<I1D>
{
    fn volatility_impl(&self, length: Time, _strike: Rate) -> Result<Volatility> {
        self.interpolation.value_with_extrapolation(length, true)
    }

    fn observation_lag(&self) -> Period {
        self.observation_lag
    }

    fn frequency(&self) -> Frequency {
        self.frequency
    }

    fn index_is_interpolated(&self) -> bool {
        self.index_is_interpolated
    }

    fn base_level(&self) -> Result<Volatility> {
        Ok(self.base_level)
    }
}

/// Bootstrap traits for [`PiecewiseYoYOptionletVolatilityCurve`]
/// (`QuantLib::YoYInflationVolatilityTraits`).
#[derive(Debug, Clone, Copy, Default)]
pub struct YoYInflationVolatilityTraits;

impl<C> BootstrapTraits<C> for YoYInflationVolatilityTraits
where
    C: BootstrappableCurve + YoYOptionletVolatilitySurface + ?Sized,
{
    fn initial_date(&self, curve: &C) -> Date {
        curve.base_date().unwrap_or_else(|_| curve.reference_date())
    }

    fn initial_value(&self, curve: &C) -> Real {
        curve.base_level().unwrap_or(0.005)
    }

    fn guess(
        &self,
        i: usize,
        curve: &C,
        valid_data: bool,
        _first_alive_helper: usize,
    ) -> Result<Real> {
        if valid_data {
            Ok(BootstrappableCurve::data(curve)[i])
        } else if i == 1 {
            Ok(0.005)
        } else {
            Ok(0.002)
        }
    }

    fn min_value_after(
        &self,
        i: usize,
        curve: &C,
        _valid_data: bool,
        _first_alive_helper: usize,
    ) -> Real {
        (BootstrappableCurve::data(curve)[i - 1] - 0.02).max(0.0)
    }

    fn max_value_after(
        &self,
        i: usize,
        curve: &C,
        _valid_data: bool,
        _first_alive_helper: usize,
    ) -> Real {
        BootstrappableCurve::data(curve)[i - 1] + 0.02
    }

    fn update_guess(&self, vols: &mut [Real], level: Real, i: usize) {
        vols[i] = level;
    }

    fn max_iterations(&self) -> Size {
        25
    }
}

/// Piecewise bootstrapped year-on-year optionlet volatility curve
/// (`QuantLib::PiecewiseYoYOptionletVolatilityCurve`).
#[derive(Clone)]
pub struct PiecewiseYoYOptionletVolatilityCurve<I1D: Interpolator + Clone + 'static = Linear> {
    header: TermStructureHeader,
    bdc: BusinessDayConvention,
    observation_lag: Period,
    frequency: Frequency,
    index_is_interpolated: bool,
    min_strike: Rate,
    max_strike: Rate,
    base_level: Volatility,
    interpolator: I1D,
    dates: Vec<Date>,
    times: Vec<Time>,
    data: Vec<Real>,
    max_date: Date,
    interpolation: Option<Interpolation>,
    accuracy: Real,
}

impl<I1D: Interpolator + Clone + std::fmt::Debug + 'static> std::fmt::Debug
    for PiecewiseYoYOptionletVolatilityCurve<I1D>
{
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PiecewiseYoYOptionletVolatilityCurve")
            .field("reference_date", &self.header.reference_date())
            .field("observation_lag", &self.observation_lag)
            .field("frequency", &self.frequency)
            .field("index_is_interpolated", &self.index_is_interpolated)
            .field("n_pillars", &self.dates.len())
            .finish_non_exhaustive()
    }
}

impl<I1D: Interpolator + Clone + 'static> PiecewiseYoYOptionletVolatilityCurve<I1D> {
    /// Bootstraps a `PiecewiseYoYOptionletVolatilityCurve` from YoY optionlet helpers.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors QuantLib C++ constructor"
    )]
    pub fn new(
        eval_date: Date,
        settlement_days: Natural,
        calendar: Calendar,
        bdc: BusinessDayConvention,
        day_counter: DayCounter,
        observation_lag: Period,
        frequency: Frequency,
        index_is_interpolated: bool,
        min_strike: Rate,
        max_strike: Rate,
        base_yoy_volatility: Volatility,
        mut helpers: Vec<Arc<dyn BootstrapHelper<dyn YoYOptionletVolatilitySurface>>>,
        accuracy: Real,
        interpolator: I1D,
    ) -> Result<Self> {
        let header = TermStructureHeader::from_settlement_days(
            eval_date,
            settlement_days,
            calendar,
            day_counter,
        )?;
        let ref_date = header.reference_date();
        let mut curve = Self {
            header,
            bdc,
            observation_lag,
            frequency,
            index_is_interpolated,
            min_strike,
            max_strike,
            base_level: base_yoy_volatility,
            interpolator,
            dates: Vec::new(),
            times: Vec::new(),
            data: Vec::new(),
            max_date: ref_date,
            interpolation: None,
            accuracy,
        };
        IterativeBootstrap::new().bootstrap(
            &mut curve,
            &YoYInflationVolatilityTraits,
            &mut helpers,
        )?;
        if let Some(ref interp) = curve.interpolation {
            let x_max = interp.x_max();
            curve.max_date = curve.header.calendar().advance_period(
                ref_date,
                Period::new(x_max.ceil() as i32, TimeUnit::Years),
                curve.bdc,
                false,
            )?;
        }
        Ok(curve)
    }

    /// Returns the pillar dates.
    #[inline]
    pub fn dates(&self) -> &[Date] {
        &self.dates
    }

    /// Returns the pillar times.
    #[inline]
    pub fn times(&self) -> &[Time] {
        &self.times
    }

    /// Returns the bootstrapped volatility values.
    #[inline]
    pub fn data(&self) -> &[Real] {
        &self.data
    }
}

impl<I1D: Interpolator + Clone + 'static> Extrapolator
    for PiecewiseYoYOptionletVolatilityCurve<I1D>
{
    fn enable_extrapolation(&mut self) {
        self.header.enable_extrapolation();
    }

    fn disable_extrapolation(&mut self) {
        self.header.disable_extrapolation();
    }

    fn allows_extrapolation(&self) -> bool {
        self.header.allows_extrapolation()
    }
}

impl<I1D: Interpolator + Clone + 'static> TermStructure
    for PiecewiseYoYOptionletVolatilityCurve<I1D>
{
    fn day_counter(&self) -> &DayCounter {
        self.header.day_counter()
    }

    fn reference_date(&self) -> Date {
        self.header.reference_date()
    }

    fn max_date(&self) -> Date {
        self.max_date
    }

    fn calendar(&self) -> &Calendar {
        self.header.calendar()
    }

    fn settlement_days(&self) -> Option<Natural> {
        self.header.settlement_days()
    }
}

impl<I1D: Interpolator + Clone + 'static> VolatilityTermStructure
    for PiecewiseYoYOptionletVolatilityCurve<I1D>
{
    fn business_day_convention(&self) -> BusinessDayConvention {
        self.bdc
    }

    fn min_strike(&self) -> Rate {
        self.min_strike
    }

    fn max_strike(&self) -> Rate {
        self.max_strike
    }
}

impl<I1D: Interpolator + Clone + 'static> YoYOptionletVolatilitySurface
    for PiecewiseYoYOptionletVolatilityCurve<I1D>
{
    fn volatility_impl(&self, length: Time, _strike: Rate) -> Result<Volatility> {
        let interp = self.interpolation.as_ref().ok_or_else(|| {
            QlError::InvalidOperation("YoY optionlet vol interpolation not initialized".into())
        })?;
        interp.value_with_extrapolation(length, true)
    }

    fn observation_lag(&self) -> Period {
        self.observation_lag
    }

    fn frequency(&self) -> Frequency {
        self.frequency
    }

    fn index_is_interpolated(&self) -> bool {
        self.index_is_interpolated
    }

    fn base_level(&self) -> Result<Volatility> {
        Ok(self.base_level)
    }
}

impl<I1D: Interpolator + Clone + 'static> BootstrappableCurve
    for PiecewiseYoYOptionletVolatilityCurve<I1D>
{
    type Target = dyn YoYOptionletVolatilitySurface;

    fn as_target(&self) -> &Self::Target {
        self
    }

    fn accuracy(&self) -> Real {
        self.accuracy
    }

    fn interpolator_is_global(&self) -> bool {
        self.interpolator.is_global()
    }

    fn interpolator_required_points(&self) -> Size {
        self.interpolator.required_points()
    }

    fn dates(&self) -> &[Date] {
        &self.dates
    }

    fn times(&self) -> &[Time] {
        &self.times
    }

    fn data(&self) -> &[Real] {
        &self.data
    }

    fn set_grid(&mut self, dates: Vec<Date>, times: Vec<Time>, data: Vec<Real>) {
        self.dates = dates;
        self.times = times;
        self.data = data;
    }

    fn set_data_at(&mut self, i: usize, value: Real) {
        self.data[i] = value;
    }

    fn data_mut(&mut self) -> &mut [Real] {
        &mut self.data
    }

    fn set_max_date(&mut self, max_date: Date) {
        self.max_date = max_date;
    }

    fn setup_prefix_interpolation(&mut self, len: usize, use_linear_fallback: bool) -> Result<()> {
        let x = self.times[..len].to_vec();
        let y = self.data[..len].to_vec();
        let interp = if use_linear_fallback {
            Linear.interpolate_without_update(x, y)?
        } else {
            self.interpolator.interpolate_without_update(x, y)?
        };
        self.interpolation = Some(interp);
        Ok(())
    }

    fn update_interpolation(&mut self) -> Result<()> {
        let interp = self
            .interpolation
            .as_mut()
            .ok_or_else(|| QlError::InvalidOperation("interpolation not initialized".into()))?;
        let len = interp.x_values().len();
        interp.set_y_values(self.data[..len].to_vec())?;
        interp.update()
    }
}

struct YoYOptionletBootstrapHelper {
    quote: Real,
    is_cap: bool,
    notional: Real,
    strike: Rate,
    calendar: Calendar,
    fixing_days: Natural,
    observation_lag: Period,
    n_years: usize,
    earliest_date: Date,
    latest_date: Date,
    yoy_ts: Arc<dyn YoYInflationTermStructure>,
    provider: Arc<dyn YoYCapFloorPricingProvider>,
}

impl BootstrapHelper<dyn YoYOptionletVolatilitySurface> for YoYOptionletBootstrapHelper {
    fn quote(&self) -> Result<Real> {
        Ok(self.quote)
    }

    fn implied_quote(&self, ts: &dyn YoYOptionletVolatilitySurface) -> Result<Real> {
        self.provider.price_yoy_cap_floor(
            self.is_cap,
            self.notional,
            self.strike,
            &self.calendar,
            self.fixing_days,
            self.observation_lag,
            self.n_years,
            &self.yoy_ts,
            ts,
        )
    }

    fn earliest_date(&self) -> Date {
        self.earliest_date
    }

    fn pillar_date(&self) -> Date {
        self.latest_date
    }
}

// ---------------------------------------------------------------------------
// YoYOptionletStripper & InterpolatedYoYOptionletStripper
// ---------------------------------------------------------------------------

/// Interface for year-on-year inflation cap/floor stripping from price surfaces
/// (`QuantLib::YoYOptionletStripper`).
pub trait YoYOptionletStripper: Send + Sync {
    /// Initializes and strips along each strike slice of `surface`.
    fn initialize(
        &self,
        surface: Arc<dyn YoYCapFloorTermPriceSurface>,
        provider: Arc<dyn YoYCapFloorPricingProvider>,
        slope: Real,
    ) -> Result<()>;

    /// Returns the minimum strike of the stripped surface.
    fn min_strike(&self) -> Result<Rate>;

    /// Returns the maximum strike of the stripped surface.
    fn max_strike(&self) -> Result<Rate>;

    /// Returns the stripped strike grid.
    fn strikes(&self) -> Result<Vec<Rate>>;

    /// Returns `(strikes, volatilities)` at maturity date `d`.
    fn slice(&self, d: Date) -> Result<(Vec<Rate>, Vec<Volatility>)>;
}

#[derive(Default)]
struct InterpolatedYoYStripperState {
    surface: Option<Arc<dyn YoYCapFloorTermPriceSurface>>,
    vol_curves: Vec<Arc<dyn YoYOptionletVolatilitySurface>>,
}

/// Year-on-year optionlet stripper interpolating along each strike `K`
/// (`QuantLib::InterpolatedYoYOptionletStripper`).
pub struct InterpolatedYoYOptionletStripper<I1D: Interpolator + Clone + 'static = Linear> {
    interpolator: I1D,
    state: RwLock<InterpolatedYoYStripperState>,
}

impl<I1D: Interpolator + Clone + std::fmt::Debug + 'static> std::fmt::Debug
    for InterpolatedYoYOptionletStripper<I1D>
{
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("InterpolatedYoYOptionletStripper")
            .field("interpolator", &self.interpolator)
            .finish_non_exhaustive()
    }
}

impl<I1D: Interpolator + Clone + Default + 'static> Default
    for InterpolatedYoYOptionletStripper<I1D>
{
    fn default() -> Self {
        Self::new(I1D::default())
    }
}

impl<I1D: Interpolator + Clone + 'static> InterpolatedYoYOptionletStripper<I1D> {
    /// Creates an `InterpolatedYoYOptionletStripper` using `interpolator` in the time direction.
    pub const fn new(interpolator: I1D) -> Self {
        Self {
            interpolator,
            state: RwLock::new(InterpolatedYoYStripperState {
                surface: None,
                vol_curves: Vec::new(),
            }),
        }
    }
}

impl<I1D: Interpolator + Clone + 'static> YoYOptionletStripper
    for InterpolatedYoYOptionletStripper<I1D>
{
    #[expect(
        clippy::too_many_lines,
        reason = "faithful port of QuantLib InterpolatedYoYOptionletStripper::initialize"
    )]
    fn initialize(
        &self,
        surface: Arc<dyn YoYCapFloorTermPriceSurface>,
        provider: Arc<dyn YoYCapFloorPricingProvider>,
        slope: Real,
    ) -> Result<()> {
        let lag = surface.observation_lag();
        let frequency = surface.frequency();
        let index_is_interpolated = surface.index_is_interpolated();
        let fixing_days = surface.fixing_days();
        let settlement_days: Natural = 0;
        let cal = surface.calendar().clone();
        let bdc = surface.business_day_convention();
        let dc = surface.day_counter().clone();
        let ref_date = surface.reference_date();

        let floor_strikes = surface.floor_strikes();
        let max_floor = floor_strikes[floor_strikes.len() - 1];
        let maturities = surface.maturities();
        let tp_min = maturities[0];
        let min_maturity = surface.min_maturity()?;
        let n_min = (surface.time_from_reference(min_maturity) + 0.5).floor() as usize;
        ql_require!(
            n_min > 0,
            "first maturity in price surface not > 0: {n_min}"
        );

        let dvec = [surface.base_date(), min_maturity.checked_add_days(7)?];
        let tvec = [
            dc.year_fraction(ref_date, dvec[0]),
            dc.year_fraction(ref_date, dvec[1]),
        ];

        let yoy_ts = Arc::clone(surface.yoy_ts());
        let strikes = surface.strikes();
        let mut vol_curves: Vec<Arc<dyn YoYOptionletVolatilitySurface>> =
            Vec::with_capacity(strikes.len());

        let solver = Brent::new();
        let solver_tolerance = 1.0e-7;
        let lo = 0.00001;
        let hi = 0.08;
        let guess = f64::midpoint(lo, hi);
        let notional = 10_000.0;
        let obj_cal = Calendar::new(Target::new());
        let obj_dc = DayCounter::new(Actual365Fixed::new());

        for &k in strikes {
            let is_cap = k > max_floor;
            let price_to_match = if is_cap {
                surface.cap_price_tenor(tp_min, k)?
            } else {
                surface.floor_price_tenor(tp_min, k)?
            };

            let last_err: std::cell::Cell<Option<QlError>> = std::cell::Cell::new(None);
            let found = solver.solve_with_bracket(
                |vol_guess: Volatility| -> Real {
                    let vvec = [
                        vol_guess - slope * (tvec[1] - tvec[0]) * vol_guess,
                        vol_guess,
                    ];
                    let v_curve = match InterpolatedYoYOptionletVolatilityCurve::new(
                        ref_date,
                        0,
                        obj_cal.clone(),
                        BusinessDayConvention::ModifiedFollowing,
                        obj_dc.clone(),
                        lag,
                        frequency,
                        false,
                        &dvec,
                        &vvec,
                        -1.0,
                        3.0,
                        &Linear,
                    ) {
                        Ok(c) => c,
                        Err(e) => {
                            last_err.set(Some(e));
                            return Real::NAN;
                        }
                    };
                    match provider.price_yoy_cap_floor(
                        is_cap,
                        notional,
                        k,
                        &cal,
                        fixing_days,
                        lag,
                        n_min,
                        &yoy_ts,
                        &v_curve,
                    ) {
                        Ok(px) => price_to_match - px,
                        Err(e) => {
                            last_err.set(Some(e));
                            Real::NAN
                        }
                    }
                },
                solver_tolerance,
                guess,
                lo,
                hi,
            )?;
            if let Some(err) = last_err.take() {
                return Err(err);
            }

            let mut helpers: Vec<Arc<dyn BootstrapHelper<dyn YoYOptionletVolatilitySurface>>> =
                Vec::with_capacity(maturities.len());
            for &tp in maturities {
                let next_price = if is_cap {
                    surface.cap_price_tenor(tp, k)?
                } else {
                    surface.floor_price_tenor(tp, k)?
                };
                let opt_date = surface.yoy_option_date_from_tenor(tp)?;
                let n_t = (surface.time_from_reference(opt_date) + 0.5).floor() as usize;
                let (earliest_date, latest_date) =
                    provider.yoy_cap_floor_fixing_bounds(&cal, fixing_days, lag, n_t)?;
                helpers.push(Arc::new(YoYOptionletBootstrapHelper {
                    quote: next_price,
                    is_cap,
                    notional,
                    strike: k,
                    calendar: cal.clone(),
                    fixing_days,
                    observation_lag: lag,
                    n_years: n_t,
                    earliest_date,
                    latest_date,
                    yoy_ts: Arc::clone(&yoy_ts),
                    provider: Arc::clone(&provider),
                }));
            }

            let t_min = surface.time_from_reference(surface.yoy_option_date_from_tenor(tp_min)?);
            let base_yoy_volatility = found - slope * t_min * found;
            let eps = k.max(0.02) / 1000.0;
            let min_strike = k - eps;
            let max_strike = k + eps;

            let pw_curve = PiecewiseYoYOptionletVolatilityCurve::new(
                ref_date,
                settlement_days,
                cal.clone(),
                bdc,
                dc.clone(),
                lag,
                frequency,
                index_is_interpolated,
                min_strike,
                max_strike,
                base_yoy_volatility,
                helpers,
                1.0e-12,
                self.interpolator.clone(),
            )?;
            vol_curves.push(Arc::new(pw_curve));
        }

        let mut guard = self.state.write().map_err(|_| lock_err())?;
        guard.surface = Some(surface);
        guard.vol_curves = vol_curves;
        Ok(())
    }

    fn min_strike(&self) -> Result<Rate> {
        let guard = self.state.read().map_err(|_| lock_err())?;
        let surf = guard
            .surface
            .as_ref()
            .ok_or_else(|| QlError::InvalidOperation("stripper not initialized".into()))?;
        Ok(surf.min_strike())
    }

    fn max_strike(&self) -> Result<Rate> {
        let guard = self.state.read().map_err(|_| lock_err())?;
        let surf = guard
            .surface
            .as_ref()
            .ok_or_else(|| QlError::InvalidOperation("stripper not initialized".into()))?;
        Ok(surf.max_strike())
    }

    fn strikes(&self) -> Result<Vec<Rate>> {
        let guard = self.state.read().map_err(|_| lock_err())?;
        let surf = guard
            .surface
            .as_ref()
            .ok_or_else(|| QlError::InvalidOperation("stripper not initialized".into()))?;
        Ok(surf.strikes().to_vec())
    }

    fn slice(&self, d: Date) -> Result<(Vec<Rate>, Vec<Volatility>)> {
        let guard = self.state.read().map_err(|_| lock_err())?;
        let surf = guard
            .surface
            .as_ref()
            .ok_or_else(|| QlError::InvalidOperation("stripper not initialized".into()))?;
        let ks = surf.strikes();
        let mut vols = Vec::with_capacity(ks.len());
        let default_lag = Period::new(-1, TimeUnit::Days);
        for (i, &k) in ks.iter().enumerate() {
            vols.push(guard.vol_curves[i].volatility(d, k, default_lag, false)?);
        }
        Ok((ks.to_vec(), vols))
    }
}

// ---------------------------------------------------------------------------
// KInterpolatedYoYOptionletVolatilitySurface
// ---------------------------------------------------------------------------

#[derive(Default)]
struct KSliceCache {
    last_date: Option<Date>,
    slice: (Vec<Rate>, Vec<Volatility>),
    interp: Option<Interpolation>,
}

/// K-interpolated year-on-year optionlet volatility surface
/// (`QuantLib::KInterpolatedYoYOptionletVolatilitySurface`).
pub struct KInterpolatedYoYOptionletVolatilitySurface<I1D: Interpolator + Clone + 'static = Linear>
{
    header: TermStructureHeader,
    bdc: BusinessDayConvention,
    observation_lag: Period,
    frequency: Frequency,
    vol_type: VolatilityType,
    displacement: Real,
    cap_floor_prices: Arc<dyn YoYCapFloorTermPriceSurface>,
    yoy_optionlet_stripper: Arc<dyn YoYOptionletStripper>,
    interpolator: I1D,
    max_date: Date,
    min_strike: Rate,
    max_strike: Rate,
    slice_cache: RwLock<KSliceCache>,
}

impl<I1D: Interpolator + Clone + std::fmt::Debug + 'static> std::fmt::Debug
    for KInterpolatedYoYOptionletVolatilitySurface<I1D>
{
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("KInterpolatedYoYOptionletVolatilitySurface")
            .field("reference_date", &self.header.reference_date())
            .field("observation_lag", &self.observation_lag)
            .field("frequency", &self.frequency)
            .field("vol_type", &self.vol_type)
            .field("displacement", &self.displacement)
            .field("interpolator", &self.interpolator)
            .finish_non_exhaustive()
    }
}

impl<I1D: Interpolator + Clone + 'static> KInterpolatedYoYOptionletVolatilitySurface<I1D> {
    /// Creates and initializes a `KInterpolatedYoYOptionletVolatilitySurface`.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors QuantLib C++ constructor"
    )]
    pub fn new(
        eval_date: Date,
        settlement_days: Natural,
        calendar: Calendar,
        bdc: BusinessDayConvention,
        day_counter: DayCounter,
        observation_lag: Period,
        cap_floor_prices: Arc<dyn YoYCapFloorTermPriceSurface>,
        provider: Arc<dyn YoYCapFloorPricingProvider>,
        yoy_optionlet_stripper: Arc<dyn YoYOptionletStripper>,
        slope: Real,
        interpolator: I1D,
        vol_type: VolatilityType,
        displacement: Real,
    ) -> Result<Self> {
        ql_require!(
            close_enough(displacement, 0.0) || close_enough(displacement, 1.0),
            "YoYOptionletVolatilitySurface: displacement ({displacement}) must be 0 or 1"
        );
        let header = TermStructureHeader::from_settlement_days(
            eval_date,
            settlement_days,
            calendar,
            day_counter,
        )?;
        let frequency = cap_floor_prices.frequency();
        let maturities = cap_floor_prices.maturities();
        let last_maturity = maturities[maturities.len() - 1];
        let max_date = header.reference_date().checked_add_period(last_maturity)?;
        let strikes = cap_floor_prices.strikes();
        let min_strike = strikes[0];
        let max_strike = strikes[strikes.len() - 1];

        yoy_optionlet_stripper.initialize(Arc::clone(&cap_floor_prices), provider, slope)?;

        Ok(Self {
            header,
            bdc,
            observation_lag,
            frequency,
            vol_type,
            displacement,
            cap_floor_prices,
            yoy_optionlet_stripper,
            interpolator,
            max_date,
            min_strike,
            max_strike,
            slice_cache: RwLock::new(KSliceCache::default()),
        })
    }

    fn update_slice(&self, d: Date) -> Result<()> {
        {
            let guard = self.slice_cache.read().map_err(|_| lock_err())?;
            if guard.last_date == Some(d) && guard.interp.is_some() {
                return Ok(());
            }
        }
        let slice = self.yoy_optionlet_stripper.slice(d)?;
        let interp = self
            .interpolator
            .interpolate(slice.0.clone(), slice.1.clone())?;
        let mut guard = self.slice_cache.write().map_err(|_| lock_err())?;
        guard.last_date = Some(d);
        guard.slice = slice;
        guard.interp = Some(interp);
        Ok(())
    }

    /// Returns the `(strikes, volatilities)` slice at date `d` (`QuantLib::Dslice`).
    pub fn d_slice(&self, d: Date) -> Result<(Vec<Rate>, Vec<Volatility>)> {
        self.update_slice(d)?;
        Ok(self
            .slice_cache
            .read()
            .map_err(|_| lock_err())?
            .slice
            .clone())
    }

    /// Returns the strike-interpolated volatility at date `d` and `strike`.
    pub fn volatility_at_date(&self, d: Date, strike: Rate) -> Result<Volatility> {
        self.update_slice(d)?;
        let guard = self.slice_cache.read().map_err(|_| lock_err())?;
        let interp = guard.interp.as_ref().ok_or_else(|| {
            QlError::InvalidOperation("slice interpolation not initialized".into())
        })?;
        interp.value_with_extrapolation(strike, self.allows_extrapolation())
    }

    /// Returns the underlying price surface.
    #[inline]
    pub fn cap_floor_prices(&self) -> &Arc<dyn YoYCapFloorTermPriceSurface> {
        &self.cap_floor_prices
    }
}

impl<I1D: Interpolator + Clone + 'static> Extrapolator
    for KInterpolatedYoYOptionletVolatilitySurface<I1D>
{
    fn enable_extrapolation(&mut self) {
        self.header.enable_extrapolation();
    }

    fn disable_extrapolation(&mut self) {
        self.header.disable_extrapolation();
    }

    fn allows_extrapolation(&self) -> bool {
        self.header.allows_extrapolation()
    }
}

impl<I1D: Interpolator + Clone + 'static> TermStructure
    for KInterpolatedYoYOptionletVolatilitySurface<I1D>
{
    fn day_counter(&self) -> &DayCounter {
        self.header.day_counter()
    }

    fn reference_date(&self) -> Date {
        self.header.reference_date()
    }

    fn max_date(&self) -> Date {
        self.max_date
    }

    fn calendar(&self) -> &Calendar {
        self.header.calendar()
    }

    fn settlement_days(&self) -> Option<Natural> {
        self.header.settlement_days()
    }
}

impl<I1D: Interpolator + Clone + 'static> VolatilityTermStructure
    for KInterpolatedYoYOptionletVolatilitySurface<I1D>
{
    fn business_day_convention(&self) -> BusinessDayConvention {
        self.bdc
    }

    fn min_strike(&self) -> Rate {
        self.min_strike
    }

    fn max_strike(&self) -> Rate {
        self.max_strike
    }
}

impl<I1D: Interpolator + Clone + 'static> YoYOptionletVolatilitySurface
    for KInterpolatedYoYOptionletVolatilitySurface<I1D>
{
    fn volatility_impl(&self, length: Time, strike: Rate) -> Result<Volatility> {
        let years = length.floor() as i32;
        let days = ((length - f64::from(years)) * 365.0).floor() as i32;
        let d = self
            .reference_date()
            .checked_add_period(Period::new(years, TimeUnit::Years))?
            .checked_add_days(days)?;
        self.volatility_at_date(d, strike)
    }

    fn observation_lag(&self) -> Period {
        self.observation_lag
    }

    fn frequency(&self) -> Frequency {
        self.frequency
    }

    fn index_is_interpolated(&self) -> bool {
        false
    }

    fn volatility_type(&self) -> VolatilityType {
        self.vol_type
    }

    fn displacement(&self) -> Real {
        self.displacement
    }
}
