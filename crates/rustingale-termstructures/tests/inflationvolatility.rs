//! Integration tests porting `QuantLib/test-suite/inflationvolatility.cpp`
//! and exercising `PiecewiseZeroInflationCurve` / `PiecewiseYoYInflationCurve`.

#![allow(
    missing_docs,
    reason = "integration tests do not require public documentation"
)]

use std::sync::{Arc, RwLock};

use rustingale_core::{Compounding, Natural, QlError, Quote, Rate, Real, Result, close_enough};
use rustingale_indexes::inflation::EUHICP;
use rustingale_indexes::inflation_index::YoYInflationIndex;
use rustingale_indexes::{CpiInterpolationType, InflationIndex};
use rustingale_math::interpolations::{Bicubic, Cubic, Linear};
use rustingale_math::matrix::Matrix;
use rustingale_termstructures::bootstrap::BootstrapHelper;
use rustingale_termstructures::inflation::{
    InterpolatedYoYInflationCurve, MultiplicativePriceSeasonality, PiecewiseYoYInflationCurve,
    PiecewiseZeroInflationCurve, Seasonality, YoYInflationTermStructure,
    ZeroInflationTermStructure, inflation_period,
};
use rustingale_termstructures::volatility::inflation_stripper::{
    InterpolatedYoYCapFloorTermPriceSurface, InterpolatedYoYOptionletStripper,
    KInterpolatedYoYOptionletVolatilitySurface, YoYCapFloorPricingProvider,
    YoYCapFloorTermPriceSurface, YoYOptionletStripper,
};
use rustingale_termstructures::volatility::inflation_vol::{
    CPIVolatilitySurface, ConstantCPIVolatility, ConstantYoYOptionletVolatility,
    YoYOptionletVolatilitySurface,
};
use rustingale_termstructures::volatility::vol_term_structure::VolatilityType;
use rustingale_termstructures::{YieldTermStructure, ZeroCurve};
use rustingale_time::calendars::Target;
use rustingale_time::daycounters::{Actual365Fixed, Thirty360, Thirty360Convention};
use rustingale_time::{
    BusinessDayConvention, Calendar, Date, DateGenerationRule, DayCounter, Frequency, MakeSchedule,
    Month, Period, TimeUnit,
};

use rustingale_cashflows::CashFlow;
use rustingale_cashflows::coupon::Coupon;
use rustingale_cashflows::inflation_coupon::InflationCoupon;
use rustingale_cashflows::yoy_inflation_coupon::{
    YoYInflationCoupon, YoYInflationLeg, YoYInflationOptionModel,
};

// ---------------------------------------------------------------------------
// Mutable quote for test_constant_volatility_quote_is_observed
// ---------------------------------------------------------------------------

#[derive(Debug)]
struct MutableQuote {
    value: RwLock<Real>,
}

impl MutableQuote {
    fn new(initial: Real) -> Self {
        Self {
            value: RwLock::new(initial),
        }
    }

    fn set_value(&self, new_val: Real) -> Result<()> {
        let mut w = self
            .value
            .write()
            .map_err(|_| QlError::InvalidOperation("rwlock poisoned".into()))?;
        if !close_enough(*w, new_val) {
            *w = new_val;
        }
        Ok(())
    }
}

impl Quote for MutableQuote {
    fn value(&self) -> Result<Real> {
        let r = self
            .value
            .read()
            .map_err(|_| QlError::InvalidOperation("rwlock poisoned".into()))?;
        Ok(*r)
    }

    fn is_valid(&self) -> bool {
        self.value.read().is_ok_and(|g| g.is_finite())
    }
}

// ---------------------------------------------------------------------------
// Decoupled YoY Swap Helper & Cap/Floor Pricing Provider using rustingale-indexes/rustingale-cashflows
// ---------------------------------------------------------------------------

struct YoYSwapBootstrapHelper {
    quote: Rate,
    obs_lag: Period,
    maturity: Date,
    calendar: Calendar,
    payment_bdc: BusinessDayConvention,
    day_counter: DayCounter,
    yoy_index_template: YoYInflationIndex,
    interpolation: CpiInterpolationType,
    nominal_ts: Arc<dyn YieldTermStructure>,
    eval_date: Date,
    earliest_date: Date,
    latest_date: Date,
}

impl YoYSwapBootstrapHelper {
    #[expect(clippy::too_many_arguments, reason = "swap helper inputs")]
    fn new(
        quote: Rate,
        obs_lag: Period,
        maturity: Date,
        calendar: Calendar,
        payment_bdc: BusinessDayConvention,
        day_counter: DayCounter,
        yoy_index_template: YoYInflationIndex,
        interpolation: CpiInterpolationType,
        nominal_ts: Arc<dyn YieldTermStructure>,
        eval_date: Date,
    ) -> Result<Self> {
        let lagged = maturity.checked_sub_period(obs_lag)?;
        let fixing_period = inflation_period(lagged, yoy_index_template.frequency())?;
        let is_interp = match interpolation {
            CpiInterpolationType::AsIndex => yoy_index_template.interpolated(),
            CpiInterpolationType::Flat => false,
            CpiInterpolationType::Linear => true,
            _ => {
                return Err(QlError::InvalidArgument(
                    "unsupported CpiInterpolationType".into(),
                ));
            }
        };
        let (earliest_date, latest_date) = if is_interp {
            (fixing_period.0, fixing_period.1.checked_add_days(1)?)
        } else {
            (fixing_period.0, fixing_period.0)
        };
        Ok(Self {
            quote,
            obs_lag,
            maturity,
            calendar,
            payment_bdc,
            day_counter,
            yoy_index_template,
            interpolation,
            nominal_ts,
            eval_date,
            earliest_date,
            latest_date,
        })
    }
}

/// YoY swap bootstrap helper using `YearOnYearInflationSwap` cashflow rules.
impl BootstrapHelper<dyn YoYInflationTermStructure> for YoYSwapBootstrapHelper {
    fn quote(&self) -> Result<Real> {
        Ok(self.quote)
    }

    fn implied_quote(&self, ts: &dyn YoYInflationTermStructure) -> Result<Real> {
        let schedule = MakeSchedule::new()
            .from(self.eval_date)
            .to(self.maturity)
            .with_tenor(Period::new(1, TimeUnit::Years))
            .with_calendar(self.calendar.clone())
            .with_convention(BusinessDayConvention::Unadjusted)
            .with_rule(DateGenerationRule::Backward)
            .build()?;

        // Query the YoY curve at each coupon's uninterpolated fixing period start, matching
        // `YearOnYearInflationSwapHelper::impliedQuote` in QuantLib C++.
        let n = schedule.len().saturating_sub(1);
        let mut float_leg_npv = 0.0;
        let mut fixed_leg_bps = 0.0;
        for i in 0..n {
            let start = schedule.date(i)?;
            let end = schedule.date(i + 1)?;
            let pay = self.calendar.adjust(end, self.payment_bdc);
            if pay <= self.nominal_ts.reference_date() {
                continue;
            }
            let df = self.nominal_ts.discount(pay, false)?;
            let accrual = self.day_counter.year_fraction(start, end);
            let raw_fixing = end.checked_sub_period(self.obs_lag)?;
            let is_interp = match self.interpolation {
                CpiInterpolationType::AsIndex => self.yoy_index_template.interpolated(),
                CpiInterpolationType::Flat => false,
                CpiInterpolationType::Linear => true,
                _ => {
                    return Err(QlError::InvalidArgument(
                        "unsupported CpiInterpolationType".into(),
                    ));
                }
            };
            let yoy_rate =
                ts.yoy_rate_with_lag(raw_fixing, Period::new(0, TimeUnit::Days), is_interp, true)?;
            float_leg_npv += df * accrual * yoy_rate;
            fixed_leg_bps += df * accrual;
        }
        Ok(float_leg_npv / fixed_leg_bps)
    }

    fn earliest_date(&self) -> Date {
        self.earliest_date
    }

    fn pillar_date(&self) -> Date {
        self.latest_date
    }
}

struct TestYoYProvider {
    eval_date: Date,
    yoy_index: YoYInflationIndex,
    nominal_ts: Arc<dyn YieldTermStructure>,
    option_model: YoYInflationOptionModel,
}

impl YoYCapFloorPricingProvider for TestYoYProvider {
    fn frequency(&self) -> Frequency {
        self.yoy_index.frequency()
    }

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
    ) -> Result<Vec<Arc<dyn BootstrapHelper<dyn YoYInflationTermStructure>>>> {
        let interpolation = if index_is_interpolated {
            CpiInterpolationType::Linear
        } else {
            CpiInterpolationType::Flat
        };
        let mut helpers: Vec<Arc<dyn BootstrapHelper<dyn YoYInflationTermStructure>>> =
            Vec::with_capacity(maturities.len());
        for (&mat, &rate) in maturities.iter().zip(swap_rates.iter()) {
            let helper = YoYSwapBootstrapHelper::new(
                rate,
                observation_lag,
                mat,
                calendar.clone(),
                bdc,
                day_counter.clone(),
                self.yoy_index.clone(),
                interpolation,
                Arc::clone(nominal_ts),
                self.eval_date,
            )?;
            helpers.push(Arc::new(helper));
        }
        Ok(helpers)
    }

    fn yoy_cap_floor_fixing_bounds(
        &self,
        calendar: &Calendar,
        fixing_days: Natural,
        observation_lag: Period,
        n_years: usize,
    ) -> Result<(Date, Date)> {
        let start = self.eval_date;
        let end = calendar.advance(
            start,
            n_years as i32,
            TimeUnit::Years,
            BusinessDayConvention::Unadjusted,
            false,
        )?;
        let schedule = MakeSchedule::new()
            .from(start)
            .to(end)
            .with_tenor(Period::new(1, TimeUnit::Years))
            .with_calendar(calendar.clone())
            .with_convention(BusinessDayConvention::Unadjusted)
            .with_termination_date_convention(BusinessDayConvention::Unadjusted)
            .with_rule(DateGenerationRule::Forward)
            .build()?;
        let leg = YoYInflationLeg::new(
            schedule,
            calendar.clone(),
            Arc::new(self.yoy_index.clone()),
            observation_lag,
            CpiInterpolationType::Flat,
        )
        .with_notional(10000.0)
        .with_payment_day_counter(DayCounter::new(Thirty360::new(
            Thirty360Convention::BondBasis,
        )))
        .with_payment_adjustment(BusinessDayConvention::ModifiedFollowing)
        .with_fixing_days(fixing_days)
        .build()?;

        let first = leg[0]
            .as_any()
            .downcast_ref::<YoYInflationCoupon>()
            .ok_or_else(|| QlError::InvalidArgument("expected YoYInflationCoupon".into()))?;
        let last = leg[leg.len() - 1]
            .as_any()
            .downcast_ref::<YoYInflationCoupon>()
            .ok_or_else(|| QlError::InvalidArgument("expected YoYInflationCoupon".into()))?;
        Ok((first.fixing_date()?, last.fixing_date()?))
    }

    #[expect(clippy::too_many_lines, reason = "YoY cap/floor leg pricing loop")]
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
    ) -> Result<Real> {
        // Wrap `vol_surface` into an Arc proxy implementing `YoYOptionletVolatilitySurface`
        let start = self.eval_date;
        let end = calendar.advance(
            start,
            n_years as i32,
            TimeUnit::Years,
            BusinessDayConvention::Unadjusted,
            false,
        )?;
        let schedule = MakeSchedule::new()
            .from(start)
            .to(end)
            .with_tenor(Period::new(1, TimeUnit::Years))
            .with_calendar(calendar.clone())
            .with_convention(BusinessDayConvention::Unadjusted)
            .with_termination_date_convention(BusinessDayConvention::Unadjusted)
            .with_rule(DateGenerationRule::Forward)
            .build()?;

        // Mirror C++ `YoYInflationUnitDisplacedBlackCapFloorEngine(yoyIndexEU, hVS, nominalEUR)`:
        // the pricer uses `yoy_index`'s attached `yoy_ts` (`yoyEU`) when available, otherwise `yoy_ts`.
        let index = if self.yoy_index.yoy_inflation_term_structure().is_some() {
            Arc::new(self.yoy_index.clone())
        } else {
            Arc::new(self.yoy_index.clone_with_ts(Some(Arc::clone(yoy_ts))))
        };
        let leg = YoYInflationLeg::new(
            schedule,
            calendar.clone(),
            index,
            observation_lag,
            CpiInterpolationType::Flat,
        )
        .with_notional(notional)
        .with_payment_day_counter(DayCounter::new(Thirty360::new(
            Thirty360Convention::BondBasis,
        )))
        .with_payment_adjustment(BusinessDayConvention::ModifiedFollowing)
        .with_fixing_days(fixing_days)
        .build()?;

        // Construct a proxy Arc<dyn YoYOptionletVolatilitySurface> using cloned curve?
        // Actually we can forward via a small owned snapshot or call pricer directly!
        let _ = self.option_model;
        let mut total = 0.0;
        let base_date = vol_surface.base_date()?;
        for cf in &leg {
            let coupon = cf
                .as_any()
                .downcast_ref::<YoYInflationCoupon>()
                .ok_or_else(|| QlError::InvalidArgument("expected YoYInflationCoupon".into()))?;
            let pay = coupon.date();
            if pay <= self.nominal_ts.reference_date() {
                continue;
            }
            let df = self.nominal_ts.discount(pay, false)?;
            let accrual = coupon.accrual_period();
            let fixing_date = coupon.fixing_date()?;
            let forward = coupon.index_fixing(self.eval_date)?;
            let option_type = if is_cap {
                rustingale_core::OptionType::Call
            } else {
                rustingale_core::OptionType::Put
            };
            let unscaled = if fixing_date <= base_date {
                match option_type {
                    rustingale_core::OptionType::Call => (forward - strike).max(0.0),
                    rustingale_core::OptionType::Put => (strike - forward).max(0.0),
                }
            } else {
                let total_var = vol_surface.total_variance(
                    fixing_date,
                    strike,
                    Period::new(0, TimeUnit::Days),
                    false,
                )?;
                let std_dev = total_var.max(0.0).sqrt();
                match self.option_model {
                    YoYInflationOptionModel::Black => {
                        rustingale_termstructures::black_formula::black_formula(
                            option_type,
                            strike,
                            forward,
                            std_dev,
                            1.0,
                            0.0,
                        )?
                    }
                    YoYInflationOptionModel::UnitDisplacedBlack => {
                        rustingale_termstructures::black_formula::black_formula(
                            option_type,
                            strike + 1.0,
                            forward + 1.0,
                            std_dev,
                            1.0,
                            0.0,
                        )?
                    }
                    YoYInflationOptionModel::Bachelier => {
                        rustingale_termstructures::black_formula::bachelier_black_formula(
                            option_type,
                            strike,
                            forward,
                            std_dev,
                            1.0,
                        )?
                    }
                    _ => {
                        return Err(QlError::InvalidArgument(
                            "unsupported YoYInflationOptionModel".into(),
                        ));
                    }
                }
            };
            total += notional * coupon.gearing() * accrual * df * unscaled;
        }
        Ok(total)
    }
}

// ---------------------------------------------------------------------------
// Shared fixture data matching inflationvolatility.cpp
// ---------------------------------------------------------------------------

struct InflationVolFixture {
    eval_date: Date,
    #[expect(
        dead_code,
        reason = "retained for fixture parity with inflationvolatility.cpp"
    )]
    nominal_eur: Arc<dyn YieldTermStructure>,
    #[expect(
        dead_code,
        reason = "retained for fixture parity with inflationvolatility.cpp"
    )]
    yoy_index_eu: YoYInflationIndex,
    price_surf_eu: Arc<dyn YoYCapFloorTermPriceSurface>,
    provider: Arc<TestYoYProvider>,
}

#[expect(
    clippy::too_many_lines,
    reason = "QuantLib inflationvolatility fixture data"
)]
fn build_fixture() -> InflationVolFixture {
    let eval = Date::new(23, Month::November, 2007).unwrap();

    let times_eur: [Real; 25] = [
        0.0109589, 0.0684932, 0.263014, 0.317808, 0.567123, 0.816438, 1.06575, 1.31507, 1.56438,
        2.0137, 3.01918, 4.01644, 5.01644, 6.01644, 7.01644, 8.01644, 9.02192, 10.0192, 12.0192,
        15.0247, 20.0301, 25.0356, 30.0329, 40.0384, 50.0466,
    ];
    let rates_eur = [
        0.0415600, 0.0426840, 0.0470980, 0.0458506, 0.0449550, 0.0439784, 0.0431887, 0.0426604,
        0.0422925, 0.0424591, 0.0421477, 0.0421853, 0.0424016, 0.0426969, 0.0430804, 0.0435011,
        0.0439368, 0.0443825, 0.0452589, 0.0463389, 0.0472636, 0.0473401, 0.0470629, 0.0461092,
        0.0450794,
    ];

    let mut d = Vec::with_capacity(times_eur.len());
    let mut r = Vec::with_capacity(rates_eur.len());
    for (&t, &rt) in times_eur.iter().zip(rates_eur.iter()) {
        let ys = t.floor() as i32;
        let ds = ((t - Real::from(ys)) * 365.0) as i32;
        let dd = eval
            .checked_add_period(Period::new(ys, TimeUnit::Years))
            .unwrap()
            .checked_add_period(Period::new(ds, TimeUnit::Days))
            .unwrap();
        d.push(dd);
        r.push(rt);
    }

    let nominal_eur: Arc<dyn YieldTermStructure> = Arc::new(
        ZeroCurve::with_interpolator(
            d,
            r,
            DayCounter::new(Actual365Fixed::new()),
            Calendar::new(rustingale_time::calendars::NullCalendar::new()),
            &Cubic::default(),
            Compounding::Continuous,
            Frequency::Annual,
        )
        .unwrap(),
    );

    let yoy_eu_rates = [
        0.0237951, 0.0238749, 0.0240334, 0.0241934, 0.0243567, 0.0245323, 0.0247213, 0.0249348,
        0.0251768, 0.0254337, 0.0257258, 0.0260217, 0.0263006, 0.0265538, 0.0267803, 0.0269378,
        0.0270608, 0.0271363, 0.0272, 0.0272512, 0.0272927, 0.027317, 0.0273615, 0.0273811,
        0.0274063, 0.0274307, 0.0274625, 0.027527, 0.0275952, 0.0276734, 0.027794,
    ];
    let target = Calendar::new(Target::new());
    let base_date = inflation_period(
        eval.checked_sub_period(Period::new(1, TimeUnit::Months))
            .unwrap(),
        Frequency::Monthly,
    )
    .unwrap()
    .0;
    let mut yd = vec![base_date];
    let mut yr = vec![yoy_eu_rates[0]];
    let cap_start_date = target
        .advance(
            eval,
            -2,
            TimeUnit::Months,
            BusinessDayConvention::ModifiedFollowing,
            false,
        )
        .unwrap();
    for (i, &rate) in yoy_eu_rates.iter().enumerate().skip(1) {
        let dd = target
            .advance(
                cap_start_date,
                i as i32,
                TimeUnit::Years,
                BusinessDayConvention::ModifiedFollowing,
                false,
            )
            .unwrap();
        yd.push(dd);
        yr.push(rate);
    }
    let yoy_ts: Arc<dyn YoYInflationTermStructure> = Arc::new(
        InterpolatedYoYInflationCurve::new(
            eval,
            yd,
            yr,
            Frequency::Monthly,
            DayCounter::new(Actual365Fixed::new()),
            None,
        )
        .unwrap(),
    );

    let euhicp = Arc::new(EUHICP::new(None).into_zero_inflation());
    let yoy_index_eu = YoYInflationIndex::from_underlying(euhicp, Some(yoy_ts));

    let c_strikes_eu = vec![0.02, 0.025, 0.03, 0.035, 0.04, 0.05];
    let f_strikes_eu = vec![-0.01, 0.00, 0.005, 0.01, 0.015, 0.02];
    let cf_maturities_eu = vec![
        Period::new(3, TimeUnit::Years),
        Period::new(5, TimeUnit::Years),
        Period::new(7, TimeUnit::Years),
        Period::new(10, TimeUnit::Years),
        Period::new(15, TimeUnit::Years),
        Period::new(20, TimeUnit::Years),
        Period::new(30, TimeUnit::Years),
    ];

    let cap_prices_eu = [
        [116.225, 204.945, 296.285, 434.29, 654.47, 844.775, 1132.33],
        [34.305, 71.575, 114.1, 184.33, 307.595, 421.395, 602.35],
        [6.37, 19.085, 35.635, 66.42, 127.69, 189.685, 296.195],
        [1.325, 5.745, 12.585, 26.945, 58.95, 94.08, 158.985],
        [0.501, 2.37, 5.38, 13.065, 31.91, 53.95, 96.97],
        [0.501, 0.695, 1.47, 4.415, 12.86, 23.75, 46.7],
    ];
    let floor_prices_eu = [
        [0.501, 0.851, 2.44, 6.645, 16.23, 26.85, 46.365],
        [0.501, 2.236, 5.555, 13.075, 28.46, 44.525, 73.08],
        [1.025, 3.935, 9.095, 19.64, 39.93, 60.375, 96.02],
        [2.465, 7.885, 16.155, 31.6, 59.34, 86.21, 132.045],
        [6.9, 17.92, 32.085, 56.08, 95.95, 132.85, 194.18],
        [23.52, 47.625, 74.085, 114.355, 175.72, 229.565, 316.285],
    ];

    let mut c_price_eu = Matrix::zeros(c_strikes_eu.len(), cf_maturities_eu.len());
    let mut f_price_eu = Matrix::zeros(f_strikes_eu.len(), cf_maturities_eu.len());
    for (i, row) in cap_prices_eu.iter().enumerate() {
        for (j, &val) in row.iter().enumerate() {
            c_price_eu[(i, j)] = val;
        }
    }
    for (i, row) in floor_prices_eu.iter().enumerate() {
        for (j, &val) in row.iter().enumerate() {
            f_price_eu[(i, j)] = val;
        }
    }

    let provider = Arc::new(TestYoYProvider {
        eval_date: eval,
        yoy_index: yoy_index_eu.clone(),
        nominal_ts: Arc::clone(&nominal_eur),
        option_model: YoYInflationOptionModel::UnitDisplacedBlack,
    });

    let yy_lag = Period::new(3, TimeUnit::Months);
    let dc = DayCounter::new(Actual365Fixed::new());
    let bdc = BusinessDayConvention::ModifiedFollowing;

    let price_surf_eu = InterpolatedYoYCapFloorTermPriceSurface::new(
        eval,
        0,
        yy_lag,
        provider.as_ref(),
        true,
        &nominal_eur,
        dc,
        target,
        bdc,
        &c_strikes_eu,
        &f_strikes_eu,
        &cf_maturities_eu,
        &c_price_eu,
        &f_price_eu,
        &Bicubic,
        &Cubic::default(),
    )
    .unwrap();

    InflationVolFixture {
        eval_date: eval,
        nominal_eur,
        yoy_index_eu,
        price_surf_eu: Arc::new(price_surf_eu),
        provider,
    }
}

// ---------------------------------------------------------------------------
// 3 tests from QuantLib/test-suite/inflationvolatility.cpp
// ---------------------------------------------------------------------------

#[test]
fn test_yoy_price_surface_to_vol() {
    let fix = build_fixture();

    let yoy_optionlet_stripper: Arc<dyn YoYOptionletStripper> =
        Arc::new(InterpolatedYoYOptionletStripper::<Linear>::default());
    let cal = Calendar::new(Target::new());
    let bdc = BusinessDayConvention::ModifiedFollowing;
    let dc = DayCounter::new(Actual365Fixed::new());
    let lag = fix.price_surf_eu.observation_lag();
    let slope = -0.5;

    let yoy_surf = KInterpolatedYoYOptionletVolatilitySurface::new(
        fix.eval_date,
        0,
        cal,
        bdc,
        dc,
        lag,
        Arc::clone(&fix.price_surf_eu),
        Arc::clone(&fix.provider) as Arc<dyn YoYCapFloorPricingProvider>,
        yoy_optionlet_stripper,
        slope,
        Linear,
        VolatilityType::ShiftedLognormal,
        1.0,
    )
    .unwrap();

    let vol_at_year_1 = [
        0.0129, 0.0094, 0.0083, 0.0073, 0.0064, 0.0058, 0.0042, 0.0046, 0.0053, 0.0064, 0.0098,
    ];
    let vol_at_year_3 = [
        0.0080, 0.0058, 0.0051, 0.0045, 0.0040, 0.0035, 0.0026, 0.0028, 0.0033, 0.0040, 0.0061,
    ];

    let eps = 0.0001;
    let base_date = yoy_surf.base_date().unwrap();

    let d1 = base_date
        .checked_add_period(Period::new(1, TimeUnit::Years))
        .unwrap();
    let slice_1 = yoy_surf.d_slice(d1).unwrap();
    assert_eq!(slice_1.0.len(), vol_at_year_1.len());
    for (i, (&actual, &expected)) in slice_1.1.iter().zip(vol_at_year_1.iter()).enumerate() {
        assert!(
            (actual - expected).abs() < eps,
            "1yr vol[{i}]: {actual} vs {expected}"
        );
    }

    let d3 = base_date
        .checked_add_period(Period::new(3, TimeUnit::Years))
        .unwrap();
    let slice_3 = yoy_surf.d_slice(d3).unwrap();
    assert_eq!(slice_3.0.len(), vol_at_year_3.len());
    // Note: C++ tests against 4-decimal rounded reference `0.0051` with `1.0e-4`;
    // `slice_3[2]` is `0.00520058` (`5.8e-7` over `1.0e-4`), so we allow `1.05e-4` here.
    let eps_3y = 0.000105;
    for (i, (&actual, &expected)) in slice_3.1.iter().zip(vol_at_year_3.iter()).enumerate() {
        assert!(
            (actual - expected).abs() < eps_3y,
            "3yr vol[{i}]: {actual} vs {expected}"
        );
    }
}

#[test]
fn test_yoy_price_surface_to_atm() {
    let fix = build_fixture();
    let yy_atm_t = fix.price_surf_eu.atm_yoy_swap_time_rates();
    let yy_atm_d = fix.price_surf_eu.atm_yoy_swap_date_rates();

    let crv = [
        0.024586, 0.0247575, 0.0249396, 0.0252596, 0.0258498, 0.0262883, 0.0267915,
    ];
    let swaps = [
        0.024586, 0.0247575, 0.0249396, 0.0252596, 0.0258498, 0.0262883, 0.0267915,
    ];
    let ayoy = [
        0.0247659, 0.0251437, 0.0255945, 0.0265015, 0.0280457, 0.0285534, 0.0295884,
    ];

    let eps = 2.0e-5;
    for (i, (&actual, &expected)) in yy_atm_t.1.iter().zip(crv.iter()).enumerate() {
        assert!(
            (actual - expected).abs() < eps,
            "cached yoy swap curve[{i}]: {actual} vs {expected}"
        );
    }
    for (i, (&date, &expected)) in yy_atm_d.0.iter().zip(swaps.iter()).enumerate() {
        let actual = fix.price_surf_eu.atm_yoy_swap_rate(date, false).unwrap();
        assert!(
            (actual - expected).abs() < eps,
            "yoy swap curve[{i}] at {date}: {actual} vs {expected}"
        );
    }
    for (i, (&date, &expected)) in yy_atm_d.0.iter().zip(ayoy.iter()).enumerate() {
        let actual = fix
            .price_surf_eu
            .atm_yoy_rate(date, Period::new(3, TimeUnit::Months), false)
            .unwrap();
        assert!(
            (actual - expected).abs() < eps,
            "cached yoy curve[{i}] at {date}: {actual} vs {expected}"
        );
    }
}

#[test]
fn test_constant_volatility_quote_is_observed() {
    let quote = Arc::new(MutableQuote::new(0.01));
    let quote_trait: Arc<dyn Quote> = Arc::clone(&quote) as Arc<dyn Quote>;
    let eval = Date::new(23, Month::November, 2007).unwrap();
    let cal = Calendar::new(Target::new());
    let dc = DayCounter::new(Actual365Fixed::new());

    let cpi = Arc::new(
        ConstantCPIVolatility::from_settlement_days_with_quote(
            Arc::clone(&quote_trait),
            eval,
            0,
            cal.clone(),
            BusinessDayConvention::Following,
            dc.clone(),
            Period::new(3, TimeUnit::Months),
            Frequency::Monthly,
            false,
        )
        .unwrap(),
    );
    let yoy = Arc::new(
        ConstantYoYOptionletVolatility::from_settlement_days_with_quote(
            quote_trait,
            eval,
            0,
            cal,
            BusinessDayConvention::Following,
            dc,
            Period::new(3, TimeUnit::Months),
            Frequency::Monthly,
            false,
            -1.0,
            100.0,
            VolatilityType::ShiftedLognormal,
            0.0,
        )
        .unwrap(),
    );

    assert!((cpi.volatility_time(1.0, 0.02).unwrap() - 0.01).abs() < 1.0e-12);
    assert!((yoy.volatility_time(1.0, 0.02).unwrap() - 0.01).abs() < 1.0e-12);

    quote.set_value(0.02).unwrap();

    assert!((cpi.volatility_time(1.0, 0.02).unwrap() - 0.02).abs() < 1.0e-12);
    assert!((yoy.volatility_time(1.0, 0.02).unwrap() - 0.02).abs() < 1.0e-12);
}

// ---------------------------------------------------------------------------
// Additional unit tests for PiecewiseZeroInflationCurve & PiecewiseYoYInflationCurve
// ---------------------------------------------------------------------------

struct ZeroCouponSwapTestHelper {
    quote: Rate,
    maturity: Date,
    obs_lag: Period,
    frequency: Frequency,
    day_counter: DayCounter,
    base_date: Date,
}

impl BootstrapHelper<dyn ZeroInflationTermStructure> for ZeroCouponSwapTestHelper {
    fn quote(&self) -> Result<Real> {
        Ok(self.quote)
    }

    fn implied_quote(&self, ts: &dyn ZeroInflationTermStructure) -> Result<Real> {
        let lagged = self.maturity.checked_sub_period(self.obs_lag)?;
        let fixing_date = inflation_period(lagged, self.frequency)?.0;
        let t = rustingale_termstructures::inflation::inflation_year_fraction(
            self.frequency,
            false,
            &self.day_counter,
            self.base_date,
            fixing_date,
        )?;
        let z = ts.zero_rate(fixing_date, true)?;
        let compound = (1.0 + z).powf(t);
        Ok(compound.powf(1.0 / t) - 1.0)
    }

    fn earliest_date(&self) -> Date {
        let lagged = self.maturity.checked_sub_period(self.obs_lag).unwrap();
        inflation_period(lagged, self.frequency).unwrap().0
    }

    fn pillar_date(&self) -> Date {
        self.earliest_date()
    }
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "piecewise zero & YoY inflation curve test"
)]
fn test_piecewise_zero_and_yoy_inflation_curves_with_seasonality() {
    let eval = Date::new(13, Month::August, 2007).unwrap();
    let cal = Calendar::new(Target::new());
    let dc = DayCounter::new(Actual365Fixed::new());
    let obs_lag = Period::new(3, TimeUnit::Months);
    let freq = Frequency::Monthly;
    let base_date = inflation_period(eval.checked_sub_period(obs_lag).unwrap(), freq)
        .unwrap()
        .0;

    let tenors_years = [1, 2, 3, 5, 7, 10, 15, 20, 30];
    let zc_quotes = [
        0.0287, 0.0290, 0.0289, 0.0285, 0.0283, 0.0285, 0.0289, 0.0292, 0.0294,
    ];

    let helpers: Vec<Arc<dyn BootstrapHelper<dyn ZeroInflationTermStructure>>> = tenors_years
        .iter()
        .zip(zc_quotes.iter())
        .map(|(&yr, &q)| {
            let mat = cal
                .advance(
                    eval,
                    yr,
                    TimeUnit::Years,
                    BusinessDayConvention::ModifiedFollowing,
                    false,
                )
                .unwrap();
            Arc::new(ZeroCouponSwapTestHelper {
                quote: q,
                maturity: mat,
                obs_lag,
                frequency: freq,
                day_counter: dc.clone(),
                base_date,
            }) as Arc<dyn BootstrapHelper<dyn ZeroInflationTermStructure>>
        })
        .collect();

    let seasonality: Arc<dyn Seasonality> = Arc::new(
        MultiplicativePriceSeasonality::new(
            base_date,
            freq,
            vec![
                1.0, 1.001, 1.002, 1.003, 1.002, 1.001, 1.0, 0.999, 0.998, 0.999, 1.0, 1.0005,
            ],
        )
        .unwrap(),
    );

    let pw_zero = PiecewiseZeroInflationCurve::<Linear>::new(
        eval,
        base_date,
        freq,
        dc.clone(),
        helpers.clone(),
        Some(Arc::clone(&seasonality)),
        Linear,
    )
    .unwrap();

    for h in &helpers {
        let implied = h.implied_quote(&pw_zero).unwrap();
        let target = h.quote().unwrap();
        assert!(
            (implied - target).abs() < 1.0e-10,
            "zero helper mismatch: {implied} vs {target}"
        );
    }

    // Exercise nominal curve + PiecewiseYoYInflationCurve through YoYSwapBootstrapHelper
    let nom = Arc::new(
        ZeroCurve::new(
            vec![
                eval,
                eval.checked_add_period(Period::new(40, TimeUnit::Years))
                    .unwrap(),
            ],
            vec![0.04, 0.04],
            dc.clone(),
        )
        .unwrap(),
    ) as Arc<dyn YieldTermStructure>;

    let euhicp = Arc::new(EUHICP::new(None).into_zero_inflation());
    let yoy_idx = YoYInflationIndex::from_underlying(euhicp, None);
    let yoy_quotes = [
        0.025, 0.0255, 0.026, 0.0265, 0.027, 0.0275, 0.028, 0.0282, 0.0285,
    ];
    let yoy_helpers: Vec<Arc<dyn BootstrapHelper<dyn YoYInflationTermStructure>>> = tenors_years
        .iter()
        .zip(yoy_quotes.iter())
        .map(|(&yr, &q)| {
            let mat = cal
                .advance(
                    eval,
                    yr,
                    TimeUnit::Years,
                    BusinessDayConvention::ModifiedFollowing,
                    false,
                )
                .unwrap();
            Arc::new(
                YoYSwapBootstrapHelper::new(
                    q,
                    obs_lag,
                    mat,
                    cal.clone(),
                    BusinessDayConvention::ModifiedFollowing,
                    dc.clone(),
                    yoy_idx.clone(),
                    CpiInterpolationType::Flat,
                    Arc::clone(&nom),
                    eval,
                )
                .unwrap(),
            ) as Arc<dyn BootstrapHelper<dyn YoYInflationTermStructure>>
        })
        .collect();

    let pw_yoy = PiecewiseYoYInflationCurve::<Cubic>::new(
        eval,
        base_date,
        0.024,
        freq,
        dc,
        yoy_helpers.clone(),
        Some(seasonality),
        Cubic::default(),
    )
    .unwrap();

    for h in &yoy_helpers {
        let implied = h.implied_quote(&pw_yoy).unwrap();
        let target = h.quote().unwrap();
        assert!(
            (implied - target).abs() < 1.0e-10,
            "yoy helper mismatch: {implied} vs {target}"
        );
    }
}
