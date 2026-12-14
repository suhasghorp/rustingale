//! Integration tests for `Gaussian1dModel`, `Gsr`, `Gaussian1dSwaptionPricer`,
//! and `Gaussian1dJamshidianSwaptionPricer`, ported from `reference/QuantLib/test-suite/gsr.cpp`.

use rustingale_cashflows::{
    CashFlows, Coupon, FixedRateLeg, FloatingRateCoupon, IborCoupon, IborLeg, Leg,
    OvernightIndexedCoupon, OvernightLeg,
};
use rustingale_core::{
    Compounding, Integer, Natural, Quote, Rate, Real, Result, SimpleQuote, Time,
};
use rustingale_indexes::swap::EuriborSwapIsdaFixA;
use rustingale_indexes::{Euribor6M, IborIndex, Index, InterestRateIndex, Sofr};
use rustingale_math::Array;
use rustingale_math::distributions::InverseCumulativeNormal;
use rustingale_math::optimization::{EndCriteria, LevenbergMarquardt};
use rustingale_math::randomnumbers::{DirectionIntegers, PseudoRandom, SobolRsg};
use rustingale_methods::montecarlo::PathGenerator;
use rustingale_methods::stochastic_process::StochasticProcess1D;
use rustingale_models::calibration::CalibrationErrorType;
use rustingale_models::processes::{ForwardMeasureProcess1D, GsrProcess, HullWhiteForwardProcess};
use rustingale_models::shortrate::{
    Gaussian1dJamshidianSwaptionPricer, Gaussian1dModel, Gaussian1dSwaptionPricer, Gsr, HullWhite,
    JamshidianSwaptionPricer, OneFactorAffineModel, SwapType, SwaptionArguments, SwaptionHelper,
    SwaptionPricer,
};
use rustingale_termstructures::{FlatForward, YieldTermStructure, ZeroCurve};
use rustingale_time::calendars::Target;
use rustingale_time::daycounters::{Actual360, Actual365Fixed, Thirty360, Thirty360Convention};
use rustingale_time::{
    BusinessDayConvention, Calendar, Date, DateGenerationRule, DayCounter, Frequency, MakeSchedule,
    Month, Period, TimeUnit,
};
use std::sync::{Arc, PoisonError, RwLock};

#[derive(Debug)]
struct MutableQuote(RwLock<Real>);

impl MutableQuote {
    fn new(v: Real) -> Self {
        Self(RwLock::new(v))
    }

    fn set_value(&self, v: Real) {
        *self.0.write().unwrap_or_else(PoisonError::into_inner) = v;
    }
}

impl Quote for MutableQuote {
    fn value(&self) -> Result<Real> {
        Ok(*self.0.read().unwrap_or_else(PoisonError::into_inner))
    }

    fn is_valid(&self) -> bool {
        true
    }
}

fn assert_send_sync<T: Send + Sync>() {}

fn gsr_monte_carlo_curve(today: Date) -> Result<Arc<dyn YieldTermStructure>> {
    let dc = DayCounter::new(Actual365Fixed::new());
    let mut dates = vec![today];
    let mut rates = vec![0.02];
    for i in 1..=15_i32 {
        dates.push(today.checked_add_period(Period::new(i, TimeUnit::Years))?);
        rates.push(0.02 + 0.015 * (1.0 - (-Real::from(i) / 4.0).exp()));
    }
    Ok(Arc::new(ZeroCurve::new(dates, rates, dc)?))
}

fn hw_discount_bond(
    curve: &dyn YieldTermStructure,
    t: Time,
    maturity: Time,
    x: Real,
    reversion: Real,
    volatility: Real,
) -> Result<Real> {
    let b = (1.0 - (-reversion * (maturity - t)).exp()) / reversion;
    let shift = volatility * volatility / (2.0 * reversion * reversion)
        * (1.0 - (-reversion * t).exp()).powi(2);
    let variance =
        volatility * volatility / (4.0 * reversion) * (1.0 - (-2.0 * reversion * t).exp());
    Ok(
        curve.discount_time(maturity, true)? / curve.discount_time(t, true)?
            * (-b * x - b * shift - b * b * variance).exp(),
    )
}

fn hw_discount_bond_date(
    curve: &dyn YieldTermStructure,
    t: Time,
    maturity: Date,
    x: Real,
    reversion: Real,
    volatility: Real,
) -> Result<Real> {
    hw_discount_bond(
        curve,
        t,
        curve.time_from_reference(maturity),
        x,
        reversion,
        volatility,
    )
}

fn conditional_floating_rate(
    curve: &dyn YieldTermStructure,
    cf: &Arc<dyn rustingale_cashflows::CashFlow>,
    expiry_time: Time,
    x: Real,
    reversion: Real,
    volatility: Real,
) -> Result<Rate> {
    if let Some(on) = cf.as_any().downcast_ref::<OvernightIndexedCoupon>() {
        let rate_dates = if on.apply_observation_shift() && on.fixing_days() > 0 {
            on.value_dates()
        } else {
            on.interest_dates()
        };
        let dc = on.overnight_index().day_counter();
        let tau = dc.year_fraction(rate_dates[0], rate_dates[rate_dates.len() - 1]);
        let df_start =
            hw_discount_bond_date(curve, expiry_time, rate_dates[0], x, reversion, volatility)?;
        let df_end = hw_discount_bond_date(
            curve,
            expiry_time,
            rate_dates[rate_dates.len() - 1],
            x,
            reversion,
            volatility,
        )?;
        return Ok((df_start / df_end - 1.0) / tau);
    }

    let ibor = cf.as_any().downcast_ref::<IborCoupon>().ok_or_else(|| {
        rustingale_core::QlError::InvalidArgument("unsupported floating coupon".into())
    })?;
    let df_start = hw_discount_bond_date(
        curve,
        expiry_time,
        ibor.fixing_value_date()?,
        x,
        reversion,
        volatility,
    )?;
    let df_end = hw_discount_bond_date(
        curve,
        expiry_time,
        ibor.fixing_maturity_date()?,
        x,
        reversion,
        volatility,
    )?;
    Ok((df_start / df_end - 1.0) / ibor.spanning_time_index_maturity()?)
}

#[allow(clippy::too_many_arguments)]
fn discounted_european_swaption_payoff(
    curve: &dyn YieldTermStructure,
    swap_type: SwapType,
    fixed_leg: &Leg,
    floating_leg: &Leg,
    expiry: Date,
    expiry_time: Time,
    eval_date: Date,
    x: Real,
    path_discount: Real,
    reversion: Real,
    volatility: Real,
) -> Result<Real> {
    let mut fixed_npv = 0.0;
    for cf in fixed_leg {
        let c = cf.as_coupon().ok_or_else(|| {
            rustingale_core::QlError::InvalidArgument("expected fixed coupon".into())
        })?;
        assert!(c.accrual_start_date() >= expiry);
        fixed_npv += cf.amount(eval_date)?
            * hw_discount_bond_date(curve, expiry_time, cf.date(), x, reversion, volatility)?;
    }
    let mut float_npv = 0.0;
    for cf in floating_leg {
        let fc = cf.as_floating_coupon().ok_or_else(|| {
            rustingale_core::QlError::InvalidArgument("expected float coupon".into())
        })?;
        assert!(fc.accrual_start_date() >= expiry);
        let rate = conditional_floating_rate(curve, cf, expiry_time, x, reversion, volatility)?;
        let amount = fc.nominal() * fc.accrual_period() * (fc.gearing() * rate + fc.spread());
        float_npv += amount
            * hw_discount_bond_date(curve, expiry_time, cf.date(), x, reversion, volatility)?;
    }
    let payer_npv = float_npv - fixed_npv;
    let ex = match swap_type {
        SwapType::Payer => payer_npv,
        SwapType::Receiver => -payer_npv,
    };
    Ok(path_discount * ex.max(0.0))
}

#[allow(clippy::too_many_arguments)]
fn hw_mc_european_swaption(
    curve: &dyn YieldTermStructure,
    reversion: Real,
    volatility: Real,
    swap_type: SwapType,
    fixed_leg: &Leg,
    floating_leg: &Leg,
    expiry: Date,
    eval_date: Date,
) -> Result<Real> {
    let sample_pairs = 65_536_usize;
    let expiry_time = curve.time_from_reference(expiry);
    let var_x = volatility * volatility / (2.0 * reversion)
        * (1.0 - (-2.0 * reversion * expiry_time).exp());
    let var_int = volatility * volatility / (reversion * reversion)
        * (expiry_time - 2.0 * (1.0 - (-reversion * expiry_time).exp()) / reversion
            + (1.0 - (-2.0 * reversion * expiry_time).exp()) / (2.0 * reversion));
    let cov = volatility * volatility / (2.0 * reversion * reversion)
        * (1.0 - (-reversion * expiry_time).exp()).powi(2);
    let sd_x = var_x.sqrt();
    let loading = cov / sd_x;
    let resid_sd = (var_int - loading * loading).sqrt();
    let df_exp = curve.discount_time(expiry_time, true)?;

    let mut sobol = SobolRsg::new(2, 42, DirectionIntegers::JoeKuoD7, true)?;
    let inv = InverseCumulativeNormal::default();
    let mut sum = 0.0;
    for _ in 0..sample_pairs {
        let seq = sobol.next_sequence().value.clone();
        let z1 = inv.value(seq[0]);
        let z2 = inv.value(seq[1]);
        let x = sd_x * z1;
        let integral = loading * z1 + resid_sd * z2;
        sum += discounted_european_swaption_payoff(
            curve,
            swap_type,
            fixed_leg,
            floating_leg,
            expiry,
            expiry_time,
            eval_date,
            x,
            df_exp * (-integral - 0.5 * var_int).exp(),
            reversion,
            volatility,
        )?;
        sum += discounted_european_swaption_payoff(
            curve,
            swap_type,
            fixed_leg,
            floating_leg,
            expiry,
            expiry_time,
            eval_date,
            -x,
            df_exp * (integral - 0.5 * var_int).exp(),
            reversion,
            volatility,
        )?;
    }
    Ok(sum / (2.0 * (sample_pairs as Real)))
}

fn sofr_mc_legs(
    curve: &Arc<dyn YieldTermStructure>,
    sofr: &Arc<rustingale_indexes::OvernightIndex>,
    expiry: Date,
    today: Date,
    payment_lag: Integer,
    lookback_days: Option<Natural>,
    apply_observation_shift: bool,
) -> Result<(Leg, Leg)> {
    let cal = sofr.fixing_calendar();
    let start = cal.advance(
        expiry,
        10,
        TimeUnit::Days,
        BusinessDayConvention::Following,
        false,
    )?;
    let end = cal.advance(
        start,
        5,
        TimeUnit::Years,
        BusinessDayConvention::Following,
        false,
    )?;
    let sched = MakeSchedule::new()
        .from(start)
        .to(end)
        .with_tenor(Period::new(1, TimeUnit::Years))
        .with_calendar(cal.clone())
        .with_convention(BusinessDayConvention::ModifiedFollowing)
        .with_termination_date_convention(BusinessDayConvention::ModifiedFollowing)
        .with_rule(DateGenerationRule::Forward)
        .end_of_month(false)
        .build()?;
    let dc = DayCounter::new(Actual360::new());
    let probe_fixed = FixedRateLeg::new(sched.clone())
        .with_notional(1.0)
        .with_coupon_rate(0.0, dc.clone(), Compounding::Simple, Frequency::Annual)?
        .build()?;
    let mut flt_builder = OvernightLeg::new(sched.clone(), Arc::clone(sofr))
        .with_notional(1.0)
        .with_payment_lag(payment_lag)
        .with_payment_adjustment(BusinessDayConvention::Following)
        .with_payment_calendar(cal)
        .with_observation_shift(apply_observation_shift);
    if let Some(lb) = lookback_days {
        flt_builder = flt_builder.with_lookback_days(lb);
    }
    let float_leg = flt_builder.build(None)?;
    let (flt_npv, _) = CashFlows::npvbps(&float_leg, curve.as_ref(), false, None, None, today)?;
    let (_, fx_bps) = CashFlows::npvbps(&probe_fixed, curve.as_ref(), false, None, None, today)?;
    let fair_rate = flt_npv / (fx_bps / 1.0e-4);
    let fixed_leg = FixedRateLeg::new(sched)
        .with_notional(1.0)
        .with_coupon_rate(fair_rate, dc, Compounding::Simple, Frequency::Annual)?
        .build()?;
    Ok((fixed_leg, float_leg))
}

fn check_sofr_swaption_against_mc(
    payment_lag: Integer,
    lookback_days: Option<Natural>,
    apply_observation_shift: bool,
) -> Result<()> {
    let today = Date::new(30, Month::June, 2025)?;
    let (reversion, volatility) = (0.03, 0.009);
    let curve = gsr_monte_carlo_curve(today)?;
    let sofr = Arc::new(Sofr::with_forwarding(Some(Arc::clone(&curve))).into_overnight());
    let cal = sofr.fixing_calendar();
    let expiry = cal.adjust(
        today.checked_add_period(Period::new(2, TimeUnit::Years))?,
        BusinessDayConvention::Following,
    );
    let (fixed_leg, float_leg) = sofr_mc_legs(
        &curve,
        &sofr,
        expiry,
        today,
        payment_lag,
        lookback_days,
        apply_observation_shift,
    )?;

    let first_cpn = float_leg[0]
        .as_any()
        .downcast_ref::<OvernightIndexedCoupon>()
        .expect("overnight coupon");
    assert!(first_cpn.value_dates()[0] > expiry);
    let exp_start = match lookback_days {
        None => first_cpn.accrual_start_date(),
        Some(lb) => cal.advance(
            first_cpn.accrual_start_date(),
            -(lb as Integer),
            TimeUnit::Days,
            BusinessDayConvention::Following,
            false,
        )?,
    };
    let exp_pay = cal.advance(
        first_cpn.accrual_end_date(),
        payment_lag,
        TimeUnit::Days,
        BusinessDayConvention::Following,
        false,
    )?;
    assert_eq!(first_cpn.value_dates()[0], exp_start);
    assert_eq!(float_leg[0].date(), exp_pay);

    let gsr = Arc::new(RwLock::new(Gsr::new(
        Arc::clone(&curve),
        vec![],
        &[volatility],
        reversion,
        12.0,
    )?));
    let pricer = Gaussian1dSwaptionPricer::with_params(gsr, 128, 8.0, true, false, None);
    let calculated = pricer.price_swaption_from_legs(
        SwapType::Payer,
        &fixed_leg,
        &float_leg,
        None,
        Some(&curve),
        &[expiry],
    )?;
    let expected = hw_mc_european_swaption(
        curve.as_ref(),
        reversion,
        volatility,
        SwapType::Payer,
        &fixed_leg,
        &float_leg,
        expiry,
        today,
    )?;
    assert!(
        (calculated - expected).abs() < 2.0e-6,
        "GSR SOFR lag={payment_lag}, lb={lookback_days:?}, shift={apply_observation_shift}: calc={calculated}, exp={expected}"
    );
    Ok(())
}

#[test]
fn test_gsr_send_sync() {
    assert_send_sync::<Gsr>();
    assert_send_sync::<Gaussian1dSwaptionPricer<Gsr>>();
    assert_send_sync::<Gaussian1dJamshidianSwaptionPricer<Gsr>>();
}

#[test]
fn test_gsr_process() -> Result<()> {
    let ref_date = Date::new(15, Month::May, 2025)?;
    let tol = 1.0e-8;
    let (reversion, model_vol) = (0.01, 0.01);
    let yts0: Arc<dyn YieldTermStructure> = Arc::new(FlatForward::continuous(
        ref_date,
        0.00,
        DayCounter::new(Actual365Fixed::new()),
    )?);

    let mut step_dates1 = Vec::new();
    for i in 1..60_i32 {
        step_dates1.push(ref_date.checked_add_period(Period::new(i * 6, TimeUnit::Months))?);
    }
    let vols1 = vec![model_vol; step_dates1.len() + 1];
    let revs1 = vec![reversion; step_dates1.len() + 1];

    for big_t in [10.0, 20.0, 30.0] {
        let model = Gsr::new(Arc::clone(&yts0), vec![], &[model_vol], reversion, big_t)?;
        let gsr_proc = model.state_process();
        let model2 = Gsr::with_piecewise_reversion(
            Arc::clone(&yts0),
            step_dates1.clone(),
            &vols1,
            &revs1,
            big_t,
        )?;
        let gsr_proc2 = model2.state_process();
        let mut hw_proc = HullWhiteForwardProcess::new(Arc::clone(&yts0), reversion, model_vol)?;
        hw_proc.set_forward_measure_time(big_t);

        let mut t = 0.5;
        while t <= big_t - 0.1 {
            let mut w = 0.0;
            while w <= t - 0.1 {
                let mut xw = -0.1;
                while xw <= 0.1 {
                    let hw_e = hw_proc.expectation(w, xw, t - w);
                    assert!((hw_e - gsr_proc.expectation(w, xw, t - w)).abs() <= tol);
                    assert!((hw_e - gsr_proc2.expectation(w, xw, t - w)).abs() <= tol);

                    let hw_v = hw_proc.variance(w, xw, t - w);
                    assert!((hw_v - gsr_proc.variance(w, xw, t - w)).abs() <= tol);
                    assert!((hw_v - gsr_proc2.variance(w, xw, t - w)).abs() <= tol);
                    xw += 0.02;
                }
                w += t / 5.0;
            }
            t += big_t / 10.0;
        }
    }

    let mut p = GsrProcess::with_defaults(
        Array::from_vec(vec![1.0, 2.0]),
        Array::from_vec(vec![0.2, 0.3, 0.4]),
        Array::from_vec(vec![0.5, 0.8, 1.3]),
    )?;
    p.set_forward_measure_time(10.0);
    assert!(p.variance(0.0, 0.0, 5.0) > 0.0);
    Ok(())
}

#[test]
fn test_gsr_model() -> Result<()> {
    let ref_date = Date::new(15, Month::May, 2025)?;
    let (model_vol, reversion) = (0.01, 0.01);
    let mut step_dates1 = Vec::new();
    for i in 1..60_i32 {
        step_dates1.push(ref_date.checked_add_period(Period::new(i * 6, TimeUnit::Months))?);
    }
    let vols1 = vec![model_vol; step_dates1.len() + 1];
    let revs1 = vec![reversion; step_dates1.len() + 1];

    let yts: Arc<dyn YieldTermStructure> = Arc::new(FlatForward::continuous(
        ref_date,
        0.03,
        DayCounter::new(Actual365Fixed::new()),
    )?);
    let model = Arc::new(RwLock::new(Gsr::new(
        Arc::clone(&yts),
        vec![],
        &[model_vol],
        reversion,
        50.0,
    )?));
    let model2 =
        Gsr::with_piecewise_reversion(Arc::clone(&yts), step_dates1, &vols1, &revs1, 50.0)?;
    let hw = Arc::new(RwLock::new(HullWhite::new(
        Arc::clone(&yts),
        reversion,
        model_vol,
    )?));

    {
        let m = model.read().unwrap_or_else(PoisonError::into_inner);
        let h = hw.read().unwrap_or_else(PoisonError::into_inner);
        let proc = m.state_process();
        let mut w = 0.1;
        while w <= 45.0 {
            let mut t = w + 0.1;
            while t <= 50.0 {
                let mut xw = -0.10;
                while xw <= 0.10 {
                    let yw = (xw - proc.expectation(0.0, 0.0, w)) / proc.std_deviation(0.0, 0.0, w);
                    let rw = xw + 0.03;
                    let gsr_val = m.zerobond(t, w, yw, None)?;
                    let gsr2_val = model2.zerobond(t, w, yw, None)?;
                    let hw_val = h.discount_bond_rate(w, t, rw)?;
                    assert!((gsr_val - hw_val).abs() <= 1.0e-8);
                    assert!((gsr2_val - hw_val).abs() <= 1.0e-8);
                    xw += 0.05;
                }
                t += 5.0;
            }
            w += 10.0;
        }
    }

    let cal = Calendar::new(Target::new());
    let expiry = cal.advance(
        ref_date,
        5,
        TimeUnit::Years,
        BusinessDayConvention::Following,
        false,
    )?;
    let swp_idx = EuriborSwapIsdaFixA::with_forwarding(
        Period::new(10, TimeUnit::Years),
        Some(Arc::clone(&yts)),
    )?;
    let forward = swp_idx.forecast_fixing(expiry)?;
    let (fixed_sched, float_sched) = swp_idx.fixed_and_floating_schedules(expiry)?;
    let ibor = Arc::new(swp_idx.ibor_index().clone());
    let fixed_leg = FixedRateLeg::new(fixed_sched)
        .with_notional(1.0)
        .with_coupon_rate(
            forward,
            swp_idx.day_counter().clone(),
            Compounding::Simple,
            Frequency::Annual,
        )?
        .build()?;
    let float_leg = IborLeg::new(float_sched, ibor).with_notional(1.0).build()?;
    let args = SwaptionArguments::from_legs(
        SwapType::Payer,
        1.0,
        0.0,
        &fixed_leg,
        &float_leg,
        expiry,
        ref_date,
    )?;

    let hw_jam = JamshidianSwaptionPricer::new(hw).npv(&args)?;
    let gsr_std = Gaussian1dSwaptionPricer::new(Arc::clone(&model)).npv(&args)?;
    let gsr_jam = Gaussian1dJamshidianSwaptionPricer::new(model).npv(&args)?;
    assert!(
        (hw_jam - gsr_std).abs() <= 5.0e-5,
        "hw={hw_jam} gsr_std={gsr_std}"
    );
    assert!(
        (hw_jam - gsr_jam).abs() <= 5.0e-5,
        "hw={hw_jam} gsr_jam={gsr_jam}"
    );
    Ok(())
}

#[test]
fn test_gsr_process_with_path_generator() -> Result<()> {
    let time_steps = 4_usize;
    let length = 2.0;
    let process: Arc<dyn StochasticProcess1D> = Arc::new(GsrProcess::with_defaults(
        Array::from_vec(vec![1.0]),
        Array::from_vec(vec![0.005, 0.005]),
        Array::from_vec(vec![0.03]),
    )?);
    let rsg = PseudoRandom::make_sequence_generator(time_steps, 42)?;
    let mut generator = PathGenerator::with_uniform_grid(process, length, time_steps, rsg, false)?;

    for _ in 0..11 {
        let sample = generator.next_path()?;
        let path = &sample.value;
        assert_eq!(path.length(), time_steps + 1);
        assert_eq!(path[0], 0.0);
        for &v in path.values().as_slice() {
            assert!(v.is_finite());
        }
    }
    Ok(())
}

#[test]
fn test_gsr_model_quote_update() -> Result<()> {
    let ref_date = Date::new(15, Month::May, 2025)?;
    let rate = Arc::new(MutableQuote::new(0.03));
    let yts: Arc<dyn YieldTermStructure> = Arc::new(FlatForward::with_quote(
        ref_date,
        Arc::clone(&rate) as Arc<dyn Quote>,
        DayCounter::new(Actual365Fixed::new()),
        Compounding::Continuous,
        Frequency::NoFrequency,
    )?);
    let model = Arc::new(RwLock::new(Gsr::new(
        Arc::clone(&yts),
        vec![],
        &[0.01],
        0.01,
        50.0,
    )?));

    let cal = Calendar::new(Target::new());
    let expiry = cal.advance(
        ref_date,
        5,
        TimeUnit::Years,
        BusinessDayConvention::Following,
        false,
    )?;
    let swp_idx = EuriborSwapIsdaFixA::with_forwarding(
        Period::new(10, TimeUnit::Years),
        Some(Arc::clone(&yts)),
    )?;
    let forward = swp_idx.forecast_fixing(expiry)?;
    let (fixed_sched, float_sched) = swp_idx.fixed_and_floating_schedules(expiry)?;
    let fixed_leg = FixedRateLeg::new(fixed_sched)
        .with_notional(1.0)
        .with_coupon_rate(
            forward,
            swp_idx.day_counter().clone(),
            Compounding::Simple,
            Frequency::Annual,
        )?
        .build()?;
    let float_leg = IborLeg::new(float_sched, Arc::new(swp_idx.ibor_index().clone()))
        .with_notional(1.0)
        .build()?;
    let args = SwaptionArguments::from_legs(
        SwapType::Payer,
        1.0,
        0.0,
        &fixed_leg,
        &float_leg,
        expiry,
        ref_date,
    )?;

    let pricer = Gaussian1dSwaptionPricer::new(model);
    let before = pricer.npv(&args)?;
    rate.set_value(0.04);
    let after = pricer.npv(&args)?;
    assert!(
        (before - after).abs() > 0.01,
        "before={before} after={after}"
    );
    Ok(())
}

#[test]
fn test_gsr_ibor_swaption_against_monte_carlo() -> Result<()> {
    let today = Date::new(30, Month::June, 2025)?;
    let (reversion, volatility) = (0.03, 0.009);
    let curve = gsr_monte_carlo_curve(today)?;
    let index = Arc::new(Euribor6M::with_forwarding(Some(Arc::clone(&curve))).into_ibor());
    let cal = index.fixing_calendar();
    let expiry = cal.adjust(
        today.checked_add_period(Period::new(2, TimeUnit::Years))?,
        BusinessDayConvention::Following,
    );
    let start = cal.advance(
        expiry,
        2,
        TimeUnit::Days,
        BusinessDayConvention::Following,
        false,
    )?;
    let end = cal.advance(
        start,
        5,
        TimeUnit::Years,
        BusinessDayConvention::Following,
        false,
    )?;
    let fixed_sched = MakeSchedule::new()
        .from(start)
        .to(end)
        .with_tenor(Period::new(1, TimeUnit::Years))
        .with_calendar(cal.clone())
        .with_convention(BusinessDayConvention::ModifiedFollowing)
        .with_termination_date_convention(BusinessDayConvention::ModifiedFollowing)
        .with_rule(DateGenerationRule::Forward)
        .end_of_month(false)
        .build()?;
    let float_sched = MakeSchedule::new()
        .from(start)
        .to(end)
        .with_tenor(Period::new(6, TimeUnit::Months))
        .with_calendar(cal)
        .with_convention(BusinessDayConvention::ModifiedFollowing)
        .with_termination_date_convention(BusinessDayConvention::ModifiedFollowing)
        .with_rule(DateGenerationRule::Forward)
        .end_of_month(false)
        .build()?;
    let fixed_dc = DayCounter::new(Thirty360::new(Thirty360Convention::BondBasis));

    let probe_fixed = FixedRateLeg::new(fixed_sched.clone())
        .with_notional(1.0)
        .with_coupon_rate(
            0.0,
            fixed_dc.clone(),
            Compounding::Simple,
            Frequency::Annual,
        )?
        .build()?;
    let float_leg = IborLeg::new(float_sched, Arc::clone(&index))
        .with_notional(1.0)
        .with_payment_day_counter(DayCounter::new(Actual360::new()))
        .build()?;
    let (flt_npv, _) = CashFlows::npvbps(&float_leg, curve.as_ref(), false, None, None, today)?;
    let (_, fx_bps) = CashFlows::npvbps(&probe_fixed, curve.as_ref(), false, None, None, today)?;
    let fixed_leg = FixedRateLeg::new(fixed_sched)
        .with_notional(1.0)
        .with_coupon_rate(
            flt_npv / (fx_bps / 1.0e-4),
            fixed_dc,
            Compounding::Simple,
            Frequency::Annual,
        )?
        .build()?;

    let gsr = Arc::new(RwLock::new(Gsr::new(
        Arc::clone(&curve),
        vec![],
        &[volatility],
        reversion,
        12.0,
    )?));
    let calculated = Gaussian1dSwaptionPricer::with_params(gsr, 128, 8.0, true, false, None)
        .price_swaption_from_legs(
            SwapType::Payer,
            &fixed_leg,
            &float_leg,
            Some(index.as_ref()),
            Some(&curve),
            &[expiry],
        )?;
    let expected = hw_mc_european_swaption(
        curve.as_ref(),
        reversion,
        volatility,
        SwapType::Payer,
        &fixed_leg,
        &float_leg,
        expiry,
        today,
    )?;
    assert!(
        (calculated - expected).abs() < 2.0e-6,
        "GSR Ibor swaption calc={calculated}, exp={expected}"
    );
    Ok(())
}

#[test]
fn test_gsr_sofr_swaption_against_monte_carlo() -> Result<()> {
    check_sofr_swaption_against_mc(0, None, false)
}

#[test]
fn test_gsr_sofr_payment_lag_swaption_against_monte_carlo() -> Result<()> {
    check_sofr_swaption_against_mc(2, None, false)
}

#[test]
fn test_gsr_sofr_observation_lag_swaption_against_monte_carlo() -> Result<()> {
    check_sofr_swaption_against_mc(0, Some(5), true)
}

#[test]
fn test_gsr_sofr_payment_and_observation_lag_swaption_against_monte_carlo() -> Result<()> {
    check_sofr_swaption_against_mc(2, Some(5), true)
}

#[test]
fn test_sofr_swaption_observation_conventions() -> Result<()> {
    let today = Date::new(30, Month::June, 2025)?;
    let curve = gsr_monte_carlo_curve(today)?;
    let sofr = Arc::new(Sofr::with_forwarding(Some(Arc::clone(&curve))).into_overnight());
    let cal = sofr.fixing_calendar();
    let dc = DayCounter::new(Actual365Fixed::new());
    let gsr = Arc::new(RwLock::new(Gsr::new(
        Arc::clone(&curve),
        vec![],
        &[0.008],
        0.03,
        12.0,
    )?));
    let pricer = Gaussian1dSwaptionPricer::with_params(gsr, 128, 8.0, true, false, None);

    for gap_days in [2_i32, 5_i32] {
        let expiry = cal.adjust(
            today.checked_add_period(Period::new(2, TimeUnit::Years))?,
            BusinessDayConvention::Following,
        );
        let start = cal.advance(
            expiry,
            gap_days,
            TimeUnit::Days,
            BusinessDayConvention::Following,
            false,
        )?;
        let end = cal.advance(
            start,
            5,
            TimeUnit::Years,
            BusinessDayConvention::Following,
            false,
        )?;
        let sched = MakeSchedule::new()
            .from(start)
            .to(end)
            .with_tenor(Period::new(1, TimeUnit::Years))
            .with_calendar(cal.clone())
            .with_convention(BusinessDayConvention::ModifiedFollowing)
            .with_termination_date_convention(BusinessDayConvention::ModifiedFollowing)
            .with_rule(DateGenerationRule::Forward)
            .end_of_month(false)
            .build()?;
        let fixed = FixedRateLeg::new(sched.clone())
            .with_notional(1.0)
            .with_coupon_rate(0.03, dc.clone(), Compounding::Simple, Frequency::Annual)?
            .build()?;

        let build_leg = |lb: Option<Natural>, lockout: Natural, shift: bool| -> Result<Leg> {
            let mut b = OvernightLeg::new(sched.clone(), Arc::clone(&sofr))
                .with_notional(1.0)
                .with_lockout_days(lockout)
                .with_observation_shift(shift)
                .with_payment_adjustment(BusinessDayConvention::Following)
                .with_payment_calendar(cal.clone());
            if let Some(d) = lb {
                b = b.with_lookback_days(d);
            }
            b.build(None)
        };

        let plain_flt = build_leg(None, 0, false)?;
        let shifted_flt = build_leg(Some(5), 0, true)?;
        let shifted_cpn = shifted_flt[0]
            .as_any()
            .downcast_ref::<OvernightIndexedCoupon>()
            .expect("overnight coupon");
        assert!(shifted_cpn.value_dates()[0] < shifted_cpn.accrual_start_date());
        assert!(shifted_cpn.value_dates()[0] <= expiry);

        let plain_v = pricer.price_swaption_from_legs(
            SwapType::Payer,
            &fixed,
            &plain_flt,
            None,
            Some(&curve),
            &[expiry],
        )?;
        let shifted_v = pricer.price_swaption_from_legs(
            SwapType::Payer,
            &fixed,
            &shifted_flt,
            None,
            Some(&curve),
            &[expiry],
        )?;
        assert!(plain_v > 0.0 && shifted_v > 0.0);
        assert!((shifted_v - plain_v).abs() > 1.0e-8);

        for flt in [build_leg(Some(5), 0, false)?, build_leg(Some(5), 2, true)?] {
            let v = pricer.price_swaption_from_legs(
                SwapType::Payer,
                &fixed,
                &flt,
                None,
                Some(&curve),
                &[expiry],
            )?;
            assert!(v.is_finite() && v > 0.0);
        }
    }
    Ok(())
}

fn find_holiday_asymmetric_sofr_schedule(
    today: Date,
    dc: &DayCounter,
    curve: &Arc<dyn YieldTermStructure>,
    sofr: &Arc<rustingale_indexes::OvernightIndex>,
) -> Result<(Date, rustingale_time::Schedule, Leg)> {
    let cal = sofr.fixing_calendar();
    for wk in 26..130_i32 {
        let s = cal.advance(
            today,
            wk,
            TimeUnit::Weeks,
            BusinessDayConvention::Following,
            false,
        )?;
        let e = cal.advance(
            s,
            3,
            TimeUnit::Months,
            BusinessDayConvention::Following,
            false,
        )?;
        let ex = cal.advance(
            s,
            -3,
            TimeUnit::Weeks,
            BusinessDayConvention::Following,
            false,
        )?;
        let sched = MakeSchedule::new()
            .from(s)
            .to(e)
            .with_tenor(Period::new(3, TimeUnit::Months))
            .with_calendar(cal.clone())
            .with_convention(BusinessDayConvention::ModifiedFollowing)
            .with_termination_date_convention(BusinessDayConvention::ModifiedFollowing)
            .with_rule(DateGenerationRule::Forward)
            .end_of_month(false)
            .build()?;
        let flt = OvernightLeg::new(sched.clone(), Arc::clone(sofr))
            .with_notional(1.0)
            .with_lookback_days(5)
            .with_observation_shift(true)
            .build(None)?;
        let c = flt[0]
            .as_any()
            .downcast_ref::<OvernightIndexedCoupon>()
            .expect("overnight");
        let ap = c.accrual_period();
        let tau = dc.year_fraction(
            c.value_dates()[0],
            c.value_dates()[c.value_dates().len() - 1],
        );
        if (ap - tau).abs() > 1.0e-3 && c.value_dates()[0] > ex {
            let cfm1 = curve.discount(c.value_dates()[0], false)?
                / curve.discount(c.value_dates()[c.value_dates().len() - 1], false)?
                - 1.0;
            let mag = (cfm1 * (1.0 - ap / tau) * curve.discount(flt[0].date(), false)?).abs();
            if mag > 5.0e-5 {
                return Ok((ex, sched, flt));
            }
        }
    }
    panic!("holiday-asymmetric 3M shifted coupon not found")
}

#[test]
fn test_sofr_swaption_observation_shift_normalization() -> Result<()> {
    let today = Date::new(30, Month::June, 2025)?;
    let dc = DayCounter::new(Actual360::new());
    let mut dates = vec![today];
    let mut rates = vec![0.02];
    for i in 1..=12_i32 {
        dates.push(today.checked_add_period(Period::new(i, TimeUnit::Years))?);
        rates.push(0.02 + 0.015 * (1.0 - (-Real::from(i) / 3.0).exp()));
    }
    let curve: Arc<dyn YieldTermStructure> = Arc::new(ZeroCurve::new(dates, rates, dc.clone())?);
    let sofr = Arc::new(Sofr::with_forwarding(Some(Arc::clone(&curve))).into_overnight());
    let gsr = Arc::new(RwLock::new(Gsr::new(
        Arc::clone(&curve),
        vec![],
        &[0.008],
        0.03,
        12.0,
    )?));
    let pricer = Gaussian1dSwaptionPricer::with_params(gsr, 128, 8.0, true, false, None);
    let (expiry, sched, flt) = find_holiday_asymmetric_sofr_schedule(today, &dc, &curve, &sofr)?;
    let fixed = FixedRateLeg::new(sched)
        .with_notional(1.0)
        .with_coupon_rate(0.03, dc, Compounding::Simple, Frequency::Annual)?
        .build()?;
    let reference = CashFlows::npv(&flt, curve.as_ref(), false, None, None, today)?
        - CashFlows::npv(&fixed, curve.as_ref(), false, None, None, today)?;
    let payer_npv = pricer.price_swaption_from_legs(
        SwapType::Payer,
        &fixed,
        &flt,
        None,
        Some(&curve),
        &[expiry],
    )?;
    let receiver_npv = pricer.price_swaption_from_legs(
        SwapType::Receiver,
        &fixed,
        &flt,
        None,
        Some(&curve),
        &[expiry],
    )?;
    assert!(((payer_npv - receiver_npv) - reference).abs() < 1.0e-5);
    Ok(())
}

#[test]
fn test_overnight_index_underlying_with_ibor_coupons() -> Result<()> {
    let today = Date::new(30, Month::June, 2025)?;
    let dc = DayCounter::new(Actual365Fixed::new());
    let curve: Arc<dyn YieldTermStructure> =
        Arc::new(FlatForward::continuous(today, 0.03, dc.clone())?);
    let sofr = Arc::new(Sofr::with_forwarding(Some(Arc::clone(&curve))));
    let cal = sofr.fixing_calendar();
    let expiry = cal.adjust(
        today.checked_add_period(Period::new(2, TimeUnit::Years))?,
        BusinessDayConvention::Following,
    );
    let start = cal.advance(
        expiry,
        2,
        TimeUnit::Days,
        BusinessDayConvention::Following,
        false,
    )?;
    let end = cal.advance(
        start,
        5,
        TimeUnit::Years,
        BusinessDayConvention::Following,
        false,
    )?;
    let sched = MakeSchedule::new()
        .from(start)
        .to(end)
        .with_tenor(Period::new(1, TimeUnit::Years))
        .with_calendar(cal.clone())
        .with_convention(BusinessDayConvention::ModifiedFollowing)
        .with_termination_date_convention(BusinessDayConvention::ModifiedFollowing)
        .with_rule(DateGenerationRule::Forward)
        .end_of_month(false)
        .build()?;

    let gsr = Arc::new(RwLock::new(Gsr::new(
        Arc::clone(&curve),
        vec![],
        &[0.008],
        0.03,
        12.0,
    )?));
    let fixed = FixedRateLeg::new(sched.clone())
        .with_notional(1.0)
        .with_coupon_rate(0.03, dc.clone(), Compounding::Simple, Frequency::Annual)?
        .build()?;
    let sofr_ibor = Arc::new(sofr.as_ibor().clone());
    let sofr_flt = IborLeg::new(sched.clone(), Arc::clone(&sofr_ibor))
        .with_notional(1.0)
        .with_payment_day_counter(dc.clone())
        .build()?;
    assert!(
        sofr_flt[0]
            .as_any()
            .downcast_ref::<OvernightIndexedCoupon>()
            .is_none()
    );

    let one_day = Arc::new(IborIndex::with_forwarding(
        "SOFR-like",
        Period::new(1, TimeUnit::Days),
        sofr.fixing_days(),
        sofr.currency().clone(),
        cal,
        BusinessDayConvention::Following,
        false,
        sofr.day_counter().clone(),
        Some(curve),
    ));
    let ref_flt = IborLeg::new(sched, Arc::clone(&one_day))
        .with_notional(1.0)
        .with_payment_day_counter(dc)
        .build()?;

    let pricer = Gaussian1dSwaptionPricer::with_params(gsr, 128, 8.0, true, false, None);
    let v1 = pricer.price_swaption_from_legs(
        SwapType::Payer,
        &fixed,
        &sofr_flt,
        Some(sofr_ibor.as_ref()),
        None,
        &[expiry],
    )?;
    let v2 = pricer.price_swaption_from_legs(
        SwapType::Payer,
        &fixed,
        &ref_flt,
        Some(one_day.as_ref()),
        None,
        &[expiry],
    )?;
    assert!((v1 - v2).abs() < 1.0e-10, "v1={v1} v2={v2}");
    Ok(())
}

fn check_sofr_variable_notional_scaling(
    std_pricer: &Gaussian1dSwaptionPricer<Gsr>,
    curve: &Arc<dyn YieldTermStructure>,
    sofr: &Arc<rustingale_indexes::OvernightIndex>,
    sched: &rustingale_time::Schedule,
    dc: &DayCounter,
    fair: Real,
    expiry: Date,
) -> Result<()> {
    let cal = sofr.fixing_calendar();
    let n_cpns = sched.len() - 1;
    let fx_noms: Vec<Real> = (0..n_cpns).map(|i| 1.0 - 0.05 * (i as Real)).collect();
    let fl_noms: Vec<Real> = (0..n_cpns).map(|i| 1.0 - 0.04 * (i as Real)).collect();
    let spreads: Vec<Real> = (0..n_cpns).map(|i| 0.0001 * (i as Real)).collect();
    let var_fx = FixedRateLeg::new(sched.clone())
        .with_notionals(fx_noms.clone())
        .with_coupon_rate(fair, dc.clone(), Compounding::Simple, Frequency::Annual)?
        .with_payment_calendar(cal.clone())
        .build()?;
    let var_fl = OvernightLeg::new(sched.clone(), Arc::clone(sofr))
        .with_notionals(fl_noms.clone())
        .with_spreads(spreads.clone())
        .with_payment_lag(2)
        .with_payment_adjustment(BusinessDayConvention::Following)
        .with_payment_calendar(cal.clone())
        .build(None)?;
    let payer_val = std_pricer.price_swaption_from_legs(
        SwapType::Payer,
        &var_fx,
        &var_fl,
        None,
        Some(curve),
        &[expiry],
    )?;
    let scaled_fx = FixedRateLeg::new(sched.clone())
        .with_notionals(fx_noms.iter().map(|&x| 2.0 * x).collect())
        .with_coupon_rate(fair, dc.clone(), Compounding::Simple, Frequency::Annual)?
        .with_payment_calendar(cal.clone())
        .build()?;
    let scaled_fl = OvernightLeg::new(sched.clone(), Arc::clone(sofr))
        .with_notionals(fl_noms.iter().map(|&x| 2.0 * x).collect())
        .with_spreads(spreads)
        .with_payment_lag(2)
        .with_payment_adjustment(BusinessDayConvention::Following)
        .with_payment_calendar(cal)
        .build(None)?;
    let scaled_val = std_pricer.price_swaption_from_legs(
        SwapType::Payer,
        &scaled_fx,
        &scaled_fl,
        None,
        Some(curve),
        &[expiry],
    )?;
    assert!(((scaled_val - 2.0 * payer_val) / (2.0 * payer_val)).abs() < 1.0e-8);
    Ok(())
}

#[test]
fn test_sofr_swaption_payment_lag() -> Result<()> {
    let today = Date::new(30, Month::June, 2025)?;
    let dc = DayCounter::new(Actual365Fixed::new());
    let mut dates = vec![today];
    let mut rates = vec![0.025];
    for i in 1..=12_i32 {
        dates.push(today.checked_add_period(Period::new(i, TimeUnit::Years))?);
        rates.push(0.025 + 0.01 * (1.0 - (-Real::from(i) / 3.0).exp()));
    }
    let curve: Arc<dyn YieldTermStructure> = Arc::new(ZeroCurve::new(dates, rates, dc.clone())?);
    let sofr = Arc::new(Sofr::with_forwarding(Some(Arc::clone(&curve))).into_overnight());
    let cal = sofr.fixing_calendar();
    let expiry = cal.adjust(
        today.checked_add_period(Period::new(3, TimeUnit::Years))?,
        BusinessDayConvention::Following,
    );
    let start = cal.advance(
        expiry,
        2,
        TimeUnit::Days,
        BusinessDayConvention::Following,
        false,
    )?;
    let end = cal.advance(
        start,
        5,
        TimeUnit::Years,
        BusinessDayConvention::Following,
        false,
    )?;
    let sched = MakeSchedule::new()
        .from(start)
        .to(end)
        .with_tenor(Period::new(1, TimeUnit::Years))
        .with_calendar(cal.clone())
        .with_convention(BusinessDayConvention::ModifiedFollowing)
        .with_termination_date_convention(BusinessDayConvention::ModifiedFollowing)
        .with_rule(DateGenerationRule::Forward)
        .end_of_month(false)
        .build()?;

    let flt = OvernightLeg::new(sched.clone(), Arc::clone(&sofr))
        .with_notional(1.0)
        .with_payment_lag(2)
        .with_payment_adjustment(BusinessDayConvention::Following)
        .with_payment_calendar(cal.clone())
        .build(None)?;
    let probe = FixedRateLeg::new(sched.clone())
        .with_notional(1.0)
        .with_coupon_rate(0.0, dc.clone(), Compounding::Simple, Frequency::Annual)?
        .build()?;
    let fair = CashFlows::npvbps(&flt, curve.as_ref(), false, None, None, today)?.0
        / (CashFlows::npvbps(&probe, curve.as_ref(), false, None, None, today)?.1 / 1.0e-4);
    let fixed = FixedRateLeg::new(sched.clone())
        .with_notional(1.0)
        .with_coupon_rate(fair, dc.clone(), Compounding::Simple, Frequency::Annual)?
        .build()?;
    for cf in &flt {
        let on = cf
            .as_any()
            .downcast_ref::<OvernightIndexedCoupon>()
            .expect("ois");
        let exp_pay = cal.advance(
            on.accrual_end_date(),
            2,
            TimeUnit::Days,
            BusinessDayConvention::Following,
            false,
        )?;
        assert_eq!(cf.date(), exp_pay);
    }

    let gsr = Arc::new(RwLock::new(Gsr::new(
        Arc::clone(&curve),
        vec![],
        &[0.008],
        0.03,
        12.0,
    )?));
    let std_pricer =
        Gaussian1dSwaptionPricer::with_params(Arc::clone(&gsr), 128, 8.0, true, false, None);
    let gaussian = std_pricer.price_swaption_from_legs(
        SwapType::Payer,
        &fixed,
        &flt,
        None,
        Some(&curve),
        &[expiry],
    )?;
    let jam = Gaussian1dJamshidianSwaptionPricer::new(gsr).price_swap_with_schedule(
        SwapType::Payer,
        1.0,
        &fixed,
        &flt,
        &sched,
        expiry,
    )?;
    assert!(
        ((jam - gaussian) / gaussian).abs() < 0.002,
        "jam={jam} gaussian={gaussian}"
    );
    check_sofr_variable_notional_scaling(&std_pricer, &curve, &sofr, &sched, &dc, fair, expiry)?;
    Ok(())
}

#[test]
fn test_gsr_iterative_calibration() -> Result<()> {
    let today = Date::new(15, Month::May, 2025)?;
    let dc = DayCounter::new(Actual365Fixed::new());
    let curve: Arc<dyn YieldTermStructure> = Arc::new(FlatForward::continuous(today, 0.03, dc)?);
    let ibor = Arc::new(Euribor6M::with_forwarding(Some(Arc::clone(&curve))).into_ibor());
    let cal = Calendar::new(Target::new());

    let step_dates = vec![
        cal.advance(
            today,
            1,
            TimeUnit::Years,
            BusinessDayConvention::Following,
            false,
        )?,
        cal.advance(
            today,
            2,
            TimeUnit::Years,
            BusinessDayConvention::Following,
            false,
        )?,
    ];
    let model = Arc::new(RwLock::new(Gsr::new(
        Arc::clone(&curve),
        step_dates,
        &[0.01, 0.01, 0.01],
        0.05,
        10.0,
    )?));
    let pricer = Arc::new(Gaussian1dJamshidianSwaptionPricer::new(Arc::clone(&model)));
    let vols = [0.22, 0.20, 0.18];
    let mut helpers = Vec::new();
    for (idx, &v) in vols.iter().enumerate() {
        let exp = Period::new((idx + 1) as Integer, TimeUnit::Years);
        let len = Period::new((5 - idx) as Integer, TimeUnit::Years);
        let helper = SwaptionHelper::new(
            exp,
            len,
            Arc::new(SimpleQuote::new(v)),
            Arc::clone(&ibor),
            Period::new(1, TimeUnit::Years),
            DayCounter::new(Thirty360::new(Thirty360Convention::BondBasis)),
            DayCounter::new(Actual360::new()),
            Arc::clone(&curve),
            CalibrationErrorType::RelativePriceError,
            None,
            1.0,
            rustingale_termstructures::VolatilityType::ShiftedLognormal,
            0.0,
            today,
        )?
        .with_pricer(Arc::clone(&pricer) as Arc<dyn SwaptionPricer>);
        helpers.push(helper);
    }

    let mut method = LevenbergMarquardt::default();
    let ec = EndCriteria::new(200, Some(50), 1.0e-8, 1.0e-8, Some(1.0e-8))?;
    let mut mdl_handle = model;
    Gsr::calibrate_volatilities_iterative(
        &mut mdl_handle,
        &mut helpers,
        &mut method,
        &ec,
        None,
        &[],
    )?;
    for h in &helpers {
        let mkt = rustingale_models::calibration::CalibrationHelper::market_value(h);
        let mdl = rustingale_models::calibration::CalibrationHelper::model_value(h)?;
        assert!(((mkt - mdl) / mkt).abs() < 1.0e-5, "mkt={mkt} mdl={mdl}");
    }
    Ok(())
}
