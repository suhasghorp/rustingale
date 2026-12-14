//! Integration tests for `rustingale-termstructures` verifying yield curves, volatility
//! surfaces, inflation curves/seasonality, Black/Bachelier formulas, and `Send + Sync`.

use rustingale_core::{Compounding, OptionType, Quote, SimpleQuote};
use rustingale_math::interpolations::{Cubic, Extrapolator, Linear, LogCubic};
use rustingale_termstructures::{
    BlackConstantVol, BlackVolSmileSection, BlackVolTermStructure, CPIVolatilitySurface,
    ConstantCPIVolatility, ConstantOptionletVolatility, ConstantYoYOptionletVolatility,
    DiscountCurve, FlatForward, FlatSmileSection, FlatYoYInflationCurve, FlatZeroInflationCurve,
    InflationTermStructure, InterpolatedDiscountCurve, InterpolatedSimpleZeroCurve,
    InterpolatedYoYInflationCurve, InterpolatedZeroCurve, InterpolatedZeroInflationCurve,
    KerkhofSeasonality, MultiplicativePriceSeasonality, OptionletVolatilityStructure, Seasonality,
    SmileSection, TermStructure, VolatilityTermStructure, VolatilityType, YieldTermStructure,
    YoYInflationCurve, YoYInflationTermStructure, YoYOptionletVolatilitySurface, ZeroCurve,
    ZeroInflationCurve, ZeroInflationTermStructure, ZeroYieldStructure, bachelier_black_formula,
    bachelier_black_formula_asset_itm_probability, bachelier_black_formula_forward_derivative,
    bachelier_black_formula_implied_vol, bachelier_black_formula_implied_vol_choi,
    bachelier_black_formula_std_dev_derivative, black_formula, black_formula_asset_itm_probability,
    black_formula_cash_itm_probability, black_formula_forward_derivative,
    black_formula_implied_std_dev, black_formula_implied_std_dev_approximation,
    black_formula_implied_std_dev_approximation_rs, black_formula_implied_std_dev_chambers,
    black_formula_implied_std_dev_li_rs, black_formula_std_dev_derivative,
    black_formula_std_dev_second_derivative, black_formula_vol_derivative, inflation_period,
    inflation_year_fraction,
};
use rustingale_time::calendars::{NullCalendar, Target};
use rustingale_time::daycounters::{
    Actual360, Actual365Fixed, ActualActual, ActualActualConvention,
};
use rustingale_time::{
    BusinessDayConvention, Calendar, Date, DayCounter, Frequency, Month, Period, TimeUnit,
};
use std::sync::Arc;

fn assert_send_sync<T: Send + Sync + ?Sized>() {}

#[test]
fn all_public_traits_and_types_are_send_sync() {
    assert_send_sync::<dyn TermStructure>();
    assert_send_sync::<dyn YieldTermStructure>();
    assert_send_sync::<dyn ZeroYieldStructure>();
    assert_send_sync::<dyn VolatilityTermStructure>();
    assert_send_sync::<dyn BlackVolTermStructure>();
    assert_send_sync::<dyn OptionletVolatilityStructure>();
    assert_send_sync::<dyn SmileSection>();
    assert_send_sync::<dyn InflationTermStructure>();
    assert_send_sync::<dyn ZeroInflationTermStructure>();
    assert_send_sync::<dyn YoYInflationTermStructure>();
    assert_send_sync::<dyn YoYOptionletVolatilitySurface>();
    assert_send_sync::<dyn CPIVolatilitySurface>();
    assert_send_sync::<dyn Seasonality>();

    assert_send_sync::<FlatForward>();
    assert_send_sync::<DiscountCurve>();
    assert_send_sync::<ZeroCurve>();
    assert_send_sync::<InterpolatedSimpleZeroCurve>();
    assert_send_sync::<BlackConstantVol>();
    assert_send_sync::<BlackVolSmileSection>();
    assert_send_sync::<ConstantOptionletVolatility>();
    assert_send_sync::<FlatSmileSection>();
    assert_send_sync::<ConstantYoYOptionletVolatility>();
    assert_send_sync::<ConstantCPIVolatility>();
    assert_send_sync::<ZeroInflationCurve>();
    assert_send_sync::<YoYInflationCurve>();
    assert_send_sync::<FlatZeroInflationCurve>();
    assert_send_sync::<FlatYoYInflationCurve>();
    assert_send_sync::<MultiplicativePriceSeasonality>();
    assert_send_sync::<KerkhofSeasonality>();
}

#[test]
fn flat_forward_discounts_zero_and_forward_rates() {
    let ref_date = Date::new(15, Month::May, 2025).unwrap();
    let dc = DayCounter::new(Actual365Fixed::new());
    let curve = FlatForward::continuous(ref_date, 0.05, dc.clone()).unwrap();

    assert_eq!(curve.reference_date(), ref_date);
    assert_eq!(curve.max_date(), Date::max_date());

    let d1 = Date::new(15, Month::May, 2026).unwrap();
    let d2 = Date::new(15, Month::May, 2027).unwrap();

    // Discount factor: exp(-0.05 * 1.0)
    let df1 = curve.discount(d1, false).unwrap();
    assert!((df1 - (-0.05_f64).exp()).abs() < 1e-12);

    // Zero rate at t == 0.0 via numerical derivative
    let z0 = curve
        .zero_rate(
            ref_date,
            &dc,
            Compounding::Continuous,
            Frequency::Annual,
            false,
        )
        .unwrap();
    assert!((z0.rate() - 0.05).abs() < 1e-10);

    let z0_t = curve
        .zero_rate_time(0.0, Compounding::Continuous, Frequency::Annual, false)
        .unwrap();
    assert!((z0_t.rate() - 0.05).abs() < 1e-10);

    // Zero rate at d1
    let z1 = curve
        .zero_rate(d1, &dc, Compounding::Compounded, Frequency::Annual, false)
        .unwrap();
    assert!((z1.rate() - (0.05_f64.exp() - 1.0)).abs() < 1e-12);

    // Instantaneous forward rate when d1 == d2 and t1 == t2
    let fwd_inst = curve
        .forward_rate(
            d1,
            d1,
            &dc,
            Compounding::Continuous,
            Frequency::Annual,
            false,
        )
        .unwrap();
    assert!((fwd_inst.rate() - 0.05).abs() < 1e-10);

    let fwd_inst_t = curve
        .forward_rate_time(1.0, 1.0, Compounding::Continuous, Frequency::Annual, false)
        .unwrap();
    assert!((fwd_inst_t.rate() - 0.05).abs() < 1e-10);

    // Instantaneous forward rate at t == 0.0
    let fwd_inst_0 = curve
        .forward_rate_time(0.0, 0.0, Compounding::Continuous, Frequency::Annual, false)
        .unwrap();
    assert!((fwd_inst_0.rate() - 0.05).abs() < 1e-10);

    // Forward rate across period and explicit dates
    let fwd_1y2y = curve
        .forward_rate(
            d1,
            d2,
            &dc,
            Compounding::Continuous,
            Frequency::Annual,
            false,
        )
        .unwrap();
    assert!((fwd_1y2y.rate() - 0.05).abs() < 1e-12);

    let fwd_period = curve
        .forward_rate_period(
            d1,
            Period::new(1, TimeUnit::Years),
            &dc,
            Compounding::Continuous,
            Frequency::Annual,
            false,
        )
        .unwrap();
    assert!((fwd_period.rate() - 0.05).abs() < 1e-12);
}

#[test]
fn flat_forward_settlement_days_and_quote() {
    let eval_date = Date::new(1, Month::June, 2025).unwrap(); // Sunday
    let cal = Calendar::new(Target::new());
    let dc = DayCounter::new(Actual360::new());
    let quote: Arc<dyn Quote> = Arc::new(SimpleQuote::new(0.04));

    let curve = FlatForward::from_settlement_days_with_quote(
        eval_date,
        2,
        cal.clone(),
        quote,
        dc.clone(),
        Compounding::Compounded,
        Frequency::Semiannual,
    )
    .unwrap();

    // Sunday + 2 TARGET business days -> Tuesday June 3, 2025
    let expected_ref = Date::new(3, Month::June, 2025).unwrap();
    assert_eq!(curve.reference_date(), expected_ref);
    assert_eq!(curve.settlement_days(), Some(2));
    assert_eq!(curve.compounding(), Compounding::Compounded);
    assert_eq!(curve.compounding_frequency(), Frequency::Semiannual);

    // 1.0 / (1 + 0.04/2)^2 at t = 1.0
    let df_1y = curve.discount_time(1.0, false).unwrap();
    assert!((df_1y - 1.0 / (1.02_f64 * 1.02_f64)).abs() < 1e-12);

    // Invalid compounding/frequency rejected eagerly
    assert!(
        FlatForward::new(
            eval_date,
            0.04,
            dc,
            Compounding::Compounded,
            Frequency::NoFrequency
        )
        .is_err()
    );
}

#[test]
fn discount_curve_and_log_cubic_and_extrapolation() {
    let ref_date = Date::new(26, Month::March, 2026).unwrap();
    let end_date = Date::new(31, Month::March, 2027).unwrap();
    let dc = DayCounter::new(Actual360::new());

    let mut curve =
        DiscountCurve::new(vec![ref_date, end_date], vec![1.0, 0.9], dc.clone()).unwrap();
    assert_eq!(curve.max_date(), end_date);
    assert_eq!(curve.nodes().len(), 2);

    let mid = Date::new(26, Month::September, 2026).unwrap();
    let df_mid = curve.discount(mid, false).unwrap();
    assert!(df_mid > 0.9 && df_mid < 1.0);

    // Past max_date should error when extrapolation is disabled
    let past_max = end_date + 10;
    assert!(curve.discount(past_max, false).is_err());
    // Explicit extrapolate = true succeeds using flat forward extrapolation
    let df_extrap = curve.discount(past_max, true).unwrap();
    assert!(df_extrap < 0.9);

    // Instance-level enable_extrapolation also allows extrapolation
    curve.enable_extrapolation();
    assert!(curve.allows_extrapolation());
    assert!((curve.discount(past_max, false).unwrap() - df_extrap).abs() < 1e-14);

    // LogCubic Kruger discount curve with 4 points
    let dates = vec![
        ref_date,
        Date::new(26, Month::June, 2026).unwrap(),
        Date::new(26, Month::September, 2026).unwrap(),
        end_date,
    ];
    let dfs = vec![1.0, 0.99, 0.978, 0.955];
    let log_cubic = InterpolatedDiscountCurve::with_interpolator(
        dates.clone(),
        dfs.clone(),
        dc,
        Calendar::new(NullCalendar::new()),
        &LogCubic::kruger(),
    )
    .unwrap();
    for (d, df) in dates.iter().zip(dfs.iter()) {
        assert!((log_cubic.discount(*d, false).unwrap() - df).abs() < 1e-12);
    }

    // Invalid first discount factor != 1.0 fails
    assert!(
        DiscountCurve::new(
            vec![ref_date, end_date],
            vec![0.99, 0.9],
            DayCounter::new(Actual360::new())
        )
        .is_err()
    );
}

#[test]
fn zero_curve_cubic_compounding_and_jumps() {
    let today = Date::new(1, Month::June, 2025).unwrap();
    let dc = DayCounter::new(Actual365Fixed::new());
    let cal = Calendar::new(NullCalendar::new());

    let curve_dates = vec![
        today,
        Date::new(30, Month::July, 2025).unwrap(),
        Date::new(29, Month::August, 2025).unwrap(),
        Date::new(30, Month::September, 2025).unwrap(),
        Date::new(30, Month::December, 2025).unwrap(),
        Date::new(30, Month::March, 2026).unwrap(),
        Date::new(30, Month::June, 2026).unwrap(),
    ];
    let zero_rates = vec![0.0434, 0.0436, 0.0431, 0.0413, 0.0390, 0.0370, 0.0348];

    let mut zero_curve = InterpolatedZeroCurve::with_interpolator(
        curve_dates.clone(),
        zero_rates.clone(),
        dc.clone(),
        cal.clone(),
        &Cubic::default(),
        Compounding::Continuous,
        Frequency::Annual,
    )
    .unwrap();
    zero_curve.enable_extrapolation();

    // Exact match at pillars
    for (d, r) in curve_dates.iter().zip(zero_rates.iter()).skip(1) {
        let z = zero_curve
            .zero_rate(*d, &dc, Compounding::Continuous, Frequency::Annual, false)
            .unwrap();
        assert!((z.rate() - r).abs() < 1e-12);
    }

    // Non-continuous input yields converted to continuous internally
    let ann_curve = InterpolatedZeroCurve::with_interpolator(
        curve_dates.clone(),
        vec![0.05; curve_dates.len()],
        dc.clone(),
        cal.clone(),
        &Linear,
        Compounding::Compounded,
        Frequency::Annual,
    )
    .unwrap();
    let z_last = ann_curve
        .zero_rate(
            *curve_dates.last().unwrap(),
            &dc,
            Compounding::Compounded,
            Frequency::Annual,
            false,
        )
        .unwrap();
    assert!((z_last.rate() - 0.05).abs() < 1e-12);

    // Jump adjustment
    let jump_date = Date::new(31, Month::December, 2025).unwrap();
    let jump_curve = InterpolatedZeroCurve::with_jumps(
        curve_dates.clone(),
        vec![0.04; curve_dates.len()],
        dc.clone(),
        cal.clone(),
        vec![Arc::new(SimpleQuote::new(0.99))],
        vec![jump_date],
        &Linear,
        Compounding::Continuous,
        Frequency::Annual,
    )
    .unwrap();
    assert_eq!(jump_curve.jump_dates(), &[jump_date]);
    let post_jump = Date::new(30, Month::March, 2026).unwrap();
    let t_post = dc.year_fraction(today, post_jump);
    assert!(
        (jump_curve.discount(post_jump, false).unwrap() - 0.99 * (-0.04 * t_post).exp()).abs()
            < 1e-12
    );

    // SimpleZeroCurve
    let simple_curve = InterpolatedSimpleZeroCurve::new(
        vec![today, Date::new(1, Month::June, 2026).unwrap()],
        vec![0.05, 0.05],
        dc,
    )
    .unwrap();
    let df_1y = simple_curve
        .discount(Date::new(1, Month::June, 2026).unwrap(), false)
        .unwrap();
    assert!((df_1y - 1.0 / 1.05).abs() < 1e-12);
}

#[test]
fn black_constant_vol_and_optionlet_vol_and_smile_section() {
    let ref_date = Date::new(27, Month::January, 2023).unwrap();
    let cal = Calendar::new(Target::new());
    let dc = DayCounter::new(Actual365Fixed::new());

    let black_vol: Arc<dyn BlackVolTermStructure> = Arc::new(BlackConstantVol::new(
        ref_date,
        cal.clone(),
        0.25,
        dc.clone(),
    ));
    let d1 = Date::new(27, Month::July, 2023).unwrap();
    let d2 = Date::new(27, Month::January, 2024).unwrap();
    assert!((black_vol.black_vol(d2, 100.0, false).unwrap() - 0.25).abs() < 1e-12);
    assert!((black_vol.black_variance(d2, 100.0, false).unwrap() - 0.25 * 0.25).abs() < 1e-12);
    assert!((black_vol.black_forward_vol(d1, d2, 100.0, false).unwrap() - 0.25).abs() < 1e-12);
    assert!(
        (black_vol
            .black_forward_vol_time(0.5, 0.5, 100.0, false)
            .unwrap()
            - 0.25)
            .abs()
            < 1e-10
    );

    let smile_slice = BlackVolSmileSection::from_date(black_vol, d2, false).unwrap();
    assert!((smile_slice.volatility(100.0).unwrap() - 0.25).abs() < 1e-12);

    // ConstantOptionletVolatility with Normal vol and ShiftedLognormal with displacement
    let opt_vol = ConstantOptionletVolatility::new(
        ref_date,
        cal.clone(),
        BusinessDayConvention::Following,
        0.01,
        dc.clone(),
        VolatilityType::Normal,
        0.0,
    );
    assert_eq!(opt_vol.volatility_type(), VolatilityType::Normal);
    assert!((opt_vol.displacement() - 0.0).abs() < 1e-15);
    assert!((opt_vol.volatility(d2, 0.02, false).unwrap() - 0.01).abs() < 1e-12);
    assert!((opt_vol.black_variance(d2, 0.02, false).unwrap() - 0.0001).abs() < 1e-12);

    let smile = opt_vol
        .smile_section_tenor(Period::new(1, TimeUnit::Years), false)
        .unwrap();
    assert_eq!(smile.volatility_type(), VolatilityType::Normal);
    assert!((smile.volatility(0.03).unwrap() - 0.01).abs() < 1e-12);

    let shifted = ConstantOptionletVolatility::from_settlement_days(
        ref_date,
        0,
        cal,
        BusinessDayConvention::Following,
        0.20,
        dc.clone(),
        VolatilityType::ShiftedLognormal,
        0.03,
    )
    .unwrap();
    assert_eq!(shifted.volatility_type(), VolatilityType::ShiftedLognormal);
    assert!((shifted.displacement() - 0.03).abs() < 1e-15);

    // FlatSmileSection option price and Normal <-> ShiftedLognormal vol conversion
    let flat_smile = FlatSmileSection::from_time(
        1.0,
        0.20,
        dc,
        Some(0.05),
        VolatilityType::ShiftedLognormal,
        0.0,
    )
    .unwrap();
    let normal_vol = flat_smile
        .volatility_for_type(0.05, VolatilityType::Normal, 0.0)
        .unwrap();
    assert!((normal_vol - 0.05 * 0.20).abs() < 1e-4);
    assert!(flat_smile.vega(0.05, 1.0).unwrap() > 0.0);
    assert!(flat_smile.density(0.05, 1.0, 1e-4).unwrap() > 0.0);
}

#[test]
fn inflation_curves_and_seasonality() {
    let eval_date = Date::new(13, Month::August, 2007).unwrap();
    let dc = DayCounter::new(ActualActual::new(ActualActualConvention::ISDA));

    let (p_start, p_end) = inflation_period(eval_date, Frequency::Monthly).unwrap();
    assert_eq!(p_start, Date::new(1, Month::August, 2007).unwrap());
    assert_eq!(p_end, Date::new(31, Month::August, 2007).unwrap());

    let yf = inflation_year_fraction(
        Frequency::Monthly,
        false,
        &dc,
        Date::new(15, Month::January, 2008).unwrap(),
        Date::new(20, Month::January, 2009).unwrap(),
    )
    .unwrap();
    assert!(
        (yf - dc.year_fraction(
            Date::new(1, Month::January, 2008).unwrap(),
            Date::new(1, Month::January, 2009).unwrap()
        ))
        .abs()
            < 1e-12
    );

    let factors = vec![
        1.0, 1.002, 1.005, 1.008, 1.010, 1.009, 1.006, 1.004, 1.007, 1.011, 1.012, 1.003,
    ];
    let seasonality: Arc<dyn Seasonality> = Arc::new(
        MultiplicativePriceSeasonality::new(
            Date::new(1, Month::June, 2007).unwrap(),
            Frequency::Monthly,
            factors,
        )
        .unwrap(),
    );

    let dates = vec![
        Date::new(1, Month::June, 2007).unwrap(),
        Date::new(1, Month::June, 2008).unwrap(),
        Date::new(1, Month::June, 2009).unwrap(),
    ];
    let rates = vec![0.025, 0.028, 0.030];

    let zc_curve = ZeroInflationCurve::new(
        eval_date,
        dates.clone(),
        rates.clone(),
        Frequency::Monthly,
        dc.clone(),
        Some(Arc::clone(&seasonality)),
    )
    .unwrap();
    assert!(zc_curve.has_seasonality());
    let z_unadj = FlatZeroInflationCurve::new(
        eval_date,
        dates[0],
        0.028,
        Frequency::Monthly,
        dc.clone(),
        None,
    )
    .unwrap();
    assert!(
        (z_unadj
            .zero_rate(Date::new(15, Month::June, 2008).unwrap(), false)
            .unwrap()
            - 0.028)
            .abs()
            < 1e-12
    );
    let z_adj = zc_curve
        .zero_rate(Date::new(15, Month::October, 2008).unwrap(), false)
        .unwrap();
    assert!(z_adj > 0.0);
}

#[test]
fn inflation_yoy_curves_and_kerkhof_seasonality() {
    let eval_date = Date::new(13, Month::August, 2007).unwrap();
    let dc = DayCounter::new(ActualActual::new(ActualActualConvention::ISDA));
    let factors = vec![
        1.0, 1.002, 1.005, 1.008, 1.010, 1.009, 1.006, 1.004, 1.007, 1.011, 1.012, 1.003,
    ];
    let seasonality: Arc<dyn Seasonality> = Arc::new(
        MultiplicativePriceSeasonality::new(
            Date::new(1, Month::June, 2007).unwrap(),
            Frequency::Monthly,
            factors,
        )
        .unwrap(),
    );
    let dates = vec![
        Date::new(1, Month::June, 2007).unwrap(),
        Date::new(1, Month::June, 2008).unwrap(),
        Date::new(1, Month::June, 2009).unwrap(),
    ];
    let rates = vec![0.025, 0.028, 0.030];

    let yoy_curve = InterpolatedYoYInflationCurve::with_interpolator(
        eval_date,
        dates.clone(),
        rates.clone(),
        Frequency::Monthly,
        dc.clone(),
        Some(seasonality),
        &Linear,
    )
    .unwrap();
    assert!((yoy_curve.base_rate().unwrap() - 0.025).abs() < 1e-12);
    assert!(
        yoy_curve
            .yoy_rate(Date::new(15, Month::October, 2008).unwrap(), false)
            .unwrap()
            > 0.0
    );

    let kerkhof: Arc<dyn Seasonality> = Arc::new(
        KerkhofSeasonality::new(Date::new(1, Month::June, 2007).unwrap(), vec![1.001; 12]).unwrap(),
    );
    let zc_kerkhof = InterpolatedZeroInflationCurve::with_interpolator(
        eval_date,
        dates.clone(),
        rates,
        Frequency::Monthly,
        dc.clone(),
        Some(kerkhof),
        &Linear,
    )
    .unwrap();
    assert!(
        zc_kerkhof
            .zero_rate(Date::new(15, Month::October, 2008).unwrap(), false)
            .unwrap()
            > 0.0
    );

    let flat_yoy =
        FlatYoYInflationCurve::new(eval_date, dates[0], 0.03, Frequency::Monthly, dc, None)
            .unwrap();
    assert!(
        (flat_yoy
            .yoy_rate(Date::new(1, Month::January, 2009).unwrap(), false)
            .unwrap()
            - 0.03)
            .abs()
            < 1e-12
    );
}

#[test]
fn inflation_yoy_and_cpi_volatility() {
    let eval_date = Date::new(13, Month::August, 2007).unwrap();
    let cal = Calendar::new(Target::new());
    let dc = DayCounter::new(ActualActual::new(ActualActualConvention::ISDA));
    let obs_lag = Period::new(2, TimeUnit::Months);

    let yoy_vol = ConstantYoYOptionletVolatility::from_settlement_days(
        0.10,
        eval_date,
        0,
        cal.clone(),
        BusinessDayConvention::ModifiedFollowing,
        dc.clone(),
        obs_lag,
        Frequency::Monthly,
        false,
        -1.0,
        100.0,
        VolatilityType::ShiftedLognormal,
        0.0,
    )
    .unwrap();
    let fixing_date = Date::new(13, Month::August, 2009).unwrap();
    let var = yoy_vol
        .total_variance(fixing_date, 0.03, Period::new(0, TimeUnit::Days), false)
        .unwrap();
    let t_base = yoy_vol
        .time_from_base(fixing_date, Period::new(0, TimeUnit::Days))
        .unwrap();
    assert!((var - 0.01 * t_base).abs() < 1e-12);

    assert!(
        ConstantYoYOptionletVolatility::new(
            0.10,
            eval_date,
            cal.clone(),
            BusinessDayConvention::Following,
            dc.clone(),
            obs_lag,
            Frequency::Monthly,
            false,
            -1.0,
            100.0,
            VolatilityType::ShiftedLognormal,
            0.5,
        )
        .is_err()
    );

    let cpi_vol = ConstantCPIVolatility::new(
        0.08,
        eval_date,
        cal,
        BusinessDayConvention::Following,
        dc,
        obs_lag,
        Frequency::Monthly,
        true,
    );
    assert_eq!(
        cpi_vol.base_date().unwrap(),
        Date::new(13, Month::June, 2007).unwrap()
    );
    assert!(
        (cpi_vol
            .total_variance(fixing_date, 0.03, Period::new(-1, TimeUnit::Days), false)
            .unwrap()
            - 0.08
                * 0.08
                * cpi_vol
                    .time_from_base(fixing_date, Period::new(-1, TimeUnit::Days))
                    .unwrap())
        .abs()
            < 1e-12
    );
}

#[test]
fn black_formula_pricing_and_implied_std_dev() {
    let strike = 100.0;
    let forward = 105.0;
    let std_dev = 0.20;
    let discount = 0.95;
    let displacement = 5.0;

    let call = black_formula(
        OptionType::Call,
        strike,
        forward,
        std_dev,
        discount,
        displacement,
    )
    .unwrap();
    let put = black_formula(
        OptionType::Put,
        strike,
        forward,
        std_dev,
        discount,
        displacement,
    )
    .unwrap();
    assert!((call - put - discount * (forward - strike)).abs() < 1e-11);

    assert!(
        (black_formula(OptionType::Call, strike, forward, 0.0, discount, 0.0).unwrap()
            - discount * (forward - strike))
            .abs()
            < 1e-12
    );

    let impl_sd = black_formula_implied_std_dev(
        OptionType::Call,
        strike,
        forward,
        call,
        discount,
        displacement,
        None,
        1e-10,
        100,
    )
    .unwrap();
    assert!((impl_sd - std_dev).abs() < 1e-9);

    let impl_li = black_formula_implied_std_dev_li_rs(
        OptionType::Call,
        strike,
        forward,
        call,
        discount,
        displacement,
        None,
        1.0,
        1e-10,
        100,
    )
    .unwrap();
    assert!((impl_li - std_dev).abs() < 1e-9);

    let approx = black_formula_implied_std_dev_approximation(
        OptionType::Call,
        strike,
        forward,
        call,
        discount,
        displacement,
    )
    .unwrap();
    assert!(approx > 0.0);

    let approx_rs = black_formula_implied_std_dev_approximation_rs(
        OptionType::Call,
        strike,
        forward,
        call,
        discount,
        displacement,
    )
    .unwrap();
    assert!((approx_rs - std_dev).abs() < 0.05);

    let atm_call = black_formula(
        OptionType::Call,
        forward,
        forward,
        std_dev,
        discount,
        displacement,
    )
    .unwrap();
    let chambers = black_formula_implied_std_dev_chambers(
        OptionType::Call,
        strike,
        forward,
        call,
        atm_call,
        discount,
        displacement,
    )
    .unwrap();
    assert!((chambers - std_dev).abs() < 0.02);
}

#[test]
fn black_formula_probabilities_and_derivatives() {
    let strike = 100.0;
    let forward = 105.0;
    let std_dev = 0.20;
    let discount = 0.95;
    let displacement = 5.0;

    let call = black_formula(
        OptionType::Call,
        strike,
        forward,
        std_dev,
        discount,
        displacement,
    )
    .unwrap();
    let cash_itm = black_formula_cash_itm_probability(
        OptionType::Call,
        strike,
        forward,
        std_dev,
        displacement,
    )
    .unwrap();
    let asset_itm = black_formula_asset_itm_probability(
        OptionType::Call,
        strike,
        forward,
        std_dev,
        displacement,
    )
    .unwrap();
    let expected_call =
        discount * ((forward + displacement) * asset_itm - (strike + displacement) * cash_itm);
    assert!((call - expected_call).abs() < 1e-11);

    let fwd_deriv = black_formula_forward_derivative(
        OptionType::Call,
        strike,
        forward,
        std_dev,
        discount,
        displacement,
    )
    .unwrap();
    assert!((fwd_deriv - discount * asset_itm).abs() < 1e-12);

    let vega_sd =
        black_formula_std_dev_derivative(strike, forward, std_dev, discount, displacement).unwrap();
    let eps = 1e-6;
    let fd_vega = (black_formula(
        OptionType::Call,
        strike,
        forward,
        std_dev + eps,
        discount,
        displacement,
    )
    .unwrap()
        - black_formula(
            OptionType::Call,
            strike,
            forward,
            std_dev - eps,
            discount,
            displacement,
        )
        .unwrap())
        / (2.0 * eps);
    assert!((vega_sd - fd_vega).abs() < 1e-6);

    let vega_vol =
        black_formula_vol_derivative(strike, forward, std_dev, 2.0, discount, displacement)
            .unwrap();
    assert!((vega_vol - vega_sd * 2.0_f64.sqrt()).abs() < 1e-12);

    let vanna_sd =
        black_formula_std_dev_second_derivative(strike, forward, std_dev, discount, displacement)
            .unwrap();
    let fd_vanna =
        (black_formula_std_dev_derivative(strike, forward, std_dev + eps, discount, displacement)
            .unwrap()
            - black_formula_std_dev_derivative(
                strike,
                forward,
                std_dev - eps,
                discount,
                displacement,
            )
            .unwrap())
            / (2.0 * eps);
    assert!((vanna_sd - fd_vanna).abs() < 1e-5);
}

#[test]
fn bachelier_black_formula_pricing_and_greeks() {
    let discount = 0.95;
    let norm_vol = 0.01;
    let tte = 2.0_f64;
    let norm_sd = norm_vol * tte.sqrt();
    let b_call = bachelier_black_formula(OptionType::Call, 0.02, 0.03, norm_sd, discount).unwrap();
    let b_put = bachelier_black_formula(OptionType::Put, 0.02, 0.03, norm_sd, discount).unwrap();
    assert!((b_call - b_put - discount * (0.03 - 0.02)).abs() < 1e-12);

    let b_impl =
        bachelier_black_formula_implied_vol(OptionType::Call, 0.02, 0.03, tte, b_call, discount)
            .unwrap();
    assert!((b_impl - norm_vol).abs() < 1e-12);

    let b_choi = bachelier_black_formula_implied_vol_choi(
        OptionType::Call,
        0.02,
        0.03,
        tte,
        b_call,
        discount,
    )
    .unwrap();
    assert!((b_choi - norm_vol).abs() < 1e-6);

    let b_itm =
        bachelier_black_formula_asset_itm_probability(OptionType::Call, 0.02, 0.03, norm_sd)
            .unwrap();
    let b_fwd_deriv =
        bachelier_black_formula_forward_derivative(OptionType::Call, 0.02, 0.03, norm_sd, discount)
            .unwrap();
    assert!((b_fwd_deriv - discount * b_itm).abs() < 1e-12);

    let b_vega_sd =
        bachelier_black_formula_std_dev_derivative(0.02, 0.03, norm_sd, discount).unwrap();
    assert!(b_vega_sd > 0.0);
}

// =============================================================================
// Phase 4 Step 1: Send + Sync bounds and QuantLib C++ termstructures.cpp tests
// =============================================================================

fn assert_bootstrappable<
    C: rustingale_termstructures::bootstrap::BootstrappableCurve + Send + Sync,
>() {
}
fn assert_bootstrap_helper_obj(
    _: &dyn rustingale_termstructures::bootstrap::BootstrapHelper<
        dyn rustingale_termstructures::yields::YieldTermStructure,
    >,
) {
}
fn assert_fitting_method_obj(_: &dyn rustingale_termstructures::yields::BondFittingMethod) {}
fn assert_fitted_bond_helper_obj(_: &dyn rustingale_termstructures::yields::FittedBondHelper) {}
fn assert_forward_structure_obj(_: &dyn rustingale_termstructures::yields::ForwardRateStructure) {}

#[test]
fn test_yield_send_sync_bounds() {
    use rustingale_termstructures::bootstrap::{
        AdditionalBootstrapVariables, BootstrapQuote, BootstrapTraits, GlobalBootstrap,
        IterativeBootstrap, LocalBootstrap, MultiCurveBootstrap, PillarChoice, PreparedGlobalState,
        SimpleQuoteVariables,
    };
    use rustingale_termstructures::yields::{
        BondCashFlow, BondCashFlowSchedule, BondHelper, BondPriceType, CompositeZeroYieldStructure,
        CubicBSplinesFitting, DiscountCurve, DiscountTraits, ExponentialSplinesFitting, FitResults,
        FittedBondConfig, FittedBondDiscountCurve, FlatForward, ForwardCurve, ForwardRateStructure,
        ForwardRateTraits, ForwardSpreadedTermStructure, ImpliedTermStructure,
        InterpolatedDiscountCurve, InterpolatedForwardCurve,
        InterpolatedPiecewiseForwardSpreadedTermStructure,
        InterpolatedPiecewiseZeroSpreadedTermStructure, InterpolatedSimpleZeroCurve,
        InterpolatedSpreadDiscountCurve, InterpolatedZeroCurve, MultiCurve,
        MultiCurveBootstrappedSpec, NaturalCubicFitting, NelsonSiegelFitting,
        PiecewiseForwardSpreadedTermStructure, PiecewiseSpreadYieldCurve, PiecewiseYieldCurve,
        PiecewiseZeroSpreadedTermStructure, RelinkableYieldTermStructure, SimplePolynomialFitting,
        SimpleZeroCurve, SimpleZeroYieldTraits, SpreadDiscountCurve, SpreadFittingMethod,
        SvenssonFitting, UltimateForwardTermStructure, YieldBootstrapSolver, YieldBootstrapTrait,
        YieldInterpolatorKind, ZeroCurve, ZeroSpreadedTermStructure, ZeroYieldTraits,
    };

    // Bootstrap types
    assert_send_sync::<PillarChoice>();
    assert_send_sync::<IterativeBootstrap>();
    assert_send_sync::<LocalBootstrap>();
    assert_send_sync::<BootstrapQuote>();
    assert_send_sync::<SimpleQuoteVariables>();
    assert_send_sync::<GlobalBootstrap<dyn rustingale_termstructures::yields::YieldTermStructure>>(
    );
    assert_send_sync::<
        PreparedGlobalState<dyn rustingale_termstructures::yields::YieldTermStructure>,
    >();
    assert_send_sync::<MultiCurveBootstrap>();
    assert_send_sync::<Box<dyn AdditionalBootstrapVariables>>();
    assert_bootstrappable::<PiecewiseYieldCurve<LogCubic>>();
    assert_send_sync::<Box<dyn BootstrapTraits<PiecewiseYieldCurve<LogCubic>>>>();

    // Yield curves & helpers
    assert_send_sync::<FlatForward>();
    assert_send_sync::<InterpolatedDiscountCurve>();
    assert_send_sync::<DiscountCurve>();
    assert_send_sync::<InterpolatedZeroCurve>();
    assert_send_sync::<ZeroCurve>();
    assert_send_sync::<InterpolatedSimpleZeroCurve>();
    assert_send_sync::<SimpleZeroCurve>();
    assert_send_sync::<InterpolatedForwardCurve>();
    assert_send_sync::<ForwardCurve>();
    assert_send_sync::<ImpliedTermStructure>();
    assert_send_sync::<RelinkableYieldTermStructure>();
    assert_send_sync::<ZeroSpreadedTermStructure>();
    assert_send_sync::<ForwardSpreadedTermStructure>();
    assert_send_sync::<InterpolatedPiecewiseZeroSpreadedTermStructure<Linear>>();
    assert_send_sync::<PiecewiseZeroSpreadedTermStructure>();
    assert_send_sync::<InterpolatedPiecewiseForwardSpreadedTermStructure<Linear>>();
    assert_send_sync::<PiecewiseForwardSpreadedTermStructure>();
    assert_send_sync::<CompositeZeroYieldStructure<fn(f64, f64) -> f64>>();
    assert_send_sync::<InterpolatedSpreadDiscountCurve>();
    assert_send_sync::<SpreadDiscountCurve>();
    assert_send_sync::<UltimateForwardTermStructure>();

    // Fitted bond curves & fitting methods
    assert_send_sync::<BondPriceType>();
    assert_send_sync::<BondCashFlow>();
    assert_send_sync::<BondCashFlowSchedule>();
    assert_send_sync::<BondHelper>();
    assert_send_sync::<rustingale_termstructures::yields::BondFittingConfig>();
    assert_send_sync::<ExponentialSplinesFitting>();
    assert_send_sync::<NelsonSiegelFitting>();
    assert_send_sync::<SvenssonFitting>();
    assert_send_sync::<CubicBSplinesFitting>();
    assert_send_sync::<NaturalCubicFitting>();
    assert_send_sync::<SimplePolynomialFitting>();
    assert_send_sync::<SpreadFittingMethod>();
    assert_send_sync::<FitResults>();
    assert_send_sync::<FittedBondConfig>();
    assert_send_sync::<FittedBondDiscountCurve>();

    // Piecewise yield curves & traits
    assert_send_sync::<YieldBootstrapTrait>();
    assert_send_sync::<YieldInterpolatorKind>();
    assert_send_sync::<YieldBootstrapSolver>();
    assert_send_sync::<DiscountTraits>();
    assert_send_sync::<ZeroYieldTraits>();
    assert_send_sync::<ForwardRateTraits>();
    assert_send_sync::<SimpleZeroYieldTraits>();
    assert_send_sync::<PiecewiseYieldCurve<LogCubic>>();
    assert_send_sync::<PiecewiseSpreadYieldCurve<Linear>>();
    assert_send_sync::<MultiCurveBootstrappedSpec<Linear>>();
    assert_send_sync::<MultiCurve>();

    // Object safety checks
    let _ = assert_bootstrap_helper_obj;
    let _ = assert_fitting_method_obj;
    let _ = assert_fitted_bond_helper_obj;
    let _ = assert_forward_structure_obj;
    let _ = std::mem::size_of::<Box<dyn ForwardRateStructure>>();
}

fn simple_quote(value: f64) -> Arc<dyn Quote> {
    Arc::new(SimpleQuote::new(value))
}

struct TsCommonVars {
    calendar: Calendar,
    settlement_days: u32,
    term_structure: Arc<dyn rustingale_termstructures::yields::YieldTermStructure>,
    dummy_term_structure: Arc<dyn rustingale_termstructures::yields::YieldTermStructure>,
}

impl TsCommonVars {
    #[expect(clippy::too_many_lines)]
    fn new() -> Self {
        use rustingale_currencies::EURCurrency;
        use rustingale_engines::{DepositRateHelper, SwapRateHelper, SwapRateHelperTerms};
        use rustingale_indexes::IborIndex;
        use rustingale_math::interpolations::LogLinear;
        use rustingale_termstructures::bootstrap::{BootstrapHelper, IterativeBootstrap};
        use rustingale_termstructures::yields::{
            PiecewiseYieldCurve, YieldBootstrapSolver, YieldBootstrapTrait, YieldTermStructure,
        };
        use rustingale_time::daycounters::{Thirty360, Thirty360Convention};

        let calendar = Calendar::new(Target::new());
        let settlement_days = 2;
        let today = calendar.adjust(
            Date::from_ymd(2009, Month::June, 9).unwrap(),
            BusinessDayConvention::Following,
        );
        let settlement = calendar
            .advance(
                today,
                settlement_days as i32,
                TimeUnit::Days,
                BusinessDayConvention::Following,
                false,
            )
            .unwrap();

        let deposit_data = [
            (1, TimeUnit::Months, 4.581),
            (2, TimeUnit::Months, 4.573),
            (3, TimeUnit::Months, 4.557),
            (6, TimeUnit::Months, 4.496),
            (9, TimeUnit::Months, 4.490),
        ];
        let swap_data = [
            (1, TimeUnit::Years, 4.54),
            (5, TimeUnit::Years, 4.99),
            (10, TimeUnit::Years, 5.47),
            (20, TimeUnit::Years, 5.89),
            (30, TimeUnit::Years, 5.96),
        ];

        let mut instruments: Vec<Arc<dyn BootstrapHelper<dyn YieldTermStructure>>> =
            Vec::with_capacity(deposit_data.len() + swap_data.len());
        for (n, units, rate) in deposit_data {
            instruments.push(Arc::new(
                DepositRateHelper::new(
                    simple_quote(rate / 100.0),
                    Period::new(n, units),
                    settlement_days,
                    calendar.clone(),
                    BusinessDayConvention::ModifiedFollowing,
                    true,
                    DayCounter::new(Actual360::new()),
                    today,
                )
                .unwrap(),
            ));
        }

        let index = Arc::new(IborIndex::new(
            "dummy",
            Period::new(6, TimeUnit::Months),
            settlement_days,
            EURCurrency::new(),
            calendar.clone(),
            BusinessDayConvention::ModifiedFollowing,
            false,
            DayCounter::new(Actual360::new()),
        ));
        for (n, units, rate) in swap_data {
            instruments.push(Arc::new(
                SwapRateHelper::new(
                    simple_quote(rate / 100.0),
                    index.clone(),
                    SwapRateHelperTerms::tenor(
                        Period::new(n, units),
                        calendar.clone(),
                        Frequency::Annual,
                        BusinessDayConvention::Unadjusted,
                        DayCounter::new(Thirty360::new(Thirty360Convention::BondBasis)),
                    ),
                    today,
                )
                .unwrap(),
            ));
        }

        let ts: Arc<dyn YieldTermStructure> = Arc::new(
            PiecewiseYieldCurve::from_reference_date(
                settlement,
                instruments.clone(),
                DayCounter::new(Actual360::new()),
                Vec::new(),
                Vec::new(),
                LogLinear,
                YieldBootstrapTrait::Discount,
                YieldBootstrapSolver::Iterative(IterativeBootstrap::default()),
            )
            .unwrap(),
        );
        let dummy: Arc<dyn YieldTermStructure> = Arc::new(
            PiecewiseYieldCurve::from_reference_date(
                settlement,
                instruments,
                DayCounter::new(Actual360::new()),
                Vec::new(),
                Vec::new(),
                LogLinear,
                YieldBootstrapTrait::Discount,
                YieldBootstrapSolver::Iterative(IterativeBootstrap::default()),
            )
            .unwrap(),
        );

        Self {
            calendar,
            settlement_days,
            term_structure: ts,
            dummy_term_structure: dummy,
        }
    }
}

#[test]
fn test_reference_change() {
    let vars = TsCommonVars::new();
    let flat_rate = Arc::new(rustingale_termstructures::bootstrap::BootstrapQuote::new(
        0.03,
    ));
    let today = Date::from_ymd(2009, Month::June, 9).unwrap();

    let ts1 = FlatForward::from_settlement_days_with_quote(
        today,
        vars.settlement_days,
        Calendar::new(NullCalendar::new()),
        flat_rate.clone(),
        DayCounter::new(Actual360::new()),
        Compounding::Continuous,
        Frequency::Annual,
    )
    .unwrap();

    let days = [10, 30, 60, 120, 360, 720];
    let expected: Vec<f64> = days
        .iter()
        .map(|&d| ts1.discount(today + d, false).unwrap())
        .collect();

    let new_today = today + 30;
    let ts2 = FlatForward::from_settlement_days_with_quote(
        new_today,
        vars.settlement_days,
        Calendar::new(NullCalendar::new()),
        flat_rate,
        DayCounter::new(Actual360::new()),
        Compounding::Continuous,
        Frequency::Annual,
    )
    .unwrap();
    let calculated: Vec<f64> = days
        .iter()
        .map(|&d| ts2.discount(new_today + d, false).unwrap())
        .collect();

    for i in 0..days.len() {
        assert!(
            (expected[i] - calculated[i]).abs() < 1e-12,
            "discount at {} days mismatch: before={}, after={}",
            days[i],
            expected[i],
            calculated[i]
        );
    }
}

#[test]
fn test_implied() {
    use rustingale_termstructures::bootstrap::BootstrapQuote;
    use rustingale_termstructures::yields::{ImpliedTermStructure, YieldTermStructure};

    let vars = TsCommonVars::new();
    let flat_rate = Arc::new(BootstrapQuote::empty());
    let today = Date::from_ymd(2009, Month::June, 9).unwrap();
    let ts: Arc<dyn YieldTermStructure> = Arc::new(
        FlatForward::from_settlement_days_with_quote(
            today,
            vars.settlement_days,
            Calendar::new(NullCalendar::new()),
            flat_rate.clone(),
            DayCounter::new(Actual360::new()),
            Compounding::Continuous,
            Frequency::Annual,
        )
        .unwrap(),
    );

    let tolerance = 1.0e-10;
    let new_today = today
        .checked_add_period(Period::new(3, TimeUnit::Years))
        .unwrap();
    let new_settlement = vars
        .calendar
        .advance(
            new_today,
            vars.settlement_days as i32,
            TimeUnit::Days,
            BusinessDayConvention::Following,
            false,
        )
        .unwrap();
    let test_date = new_settlement
        .checked_add_period(Period::new(5, TimeUnit::Years))
        .unwrap();

    let implied = ImpliedTermStructure::new(ts.clone(), new_settlement);
    for i in 1..4 {
        flat_rate.set_value(f64::from(i) / 100.0);
        let base_discount = ts.discount(new_settlement, false).unwrap();
        let discount = ts.discount(test_date, false).unwrap();
        let implied_discount = implied.discount(test_date, false).unwrap();
        assert!(
            (discount - base_discount * implied_discount).abs() <= tolerance,
            "calculated={}, expected={}",
            base_discount * implied_discount,
            discount
        );
    }
}

#[test]
fn test_implied_relinkable() {
    use rustingale_termstructures::yields::{ImpliedTermStructure, RelinkableYieldTermStructure};

    let vars = TsCommonVars::new();
    let today = Date::from_ymd(2009, Month::June, 9).unwrap();
    let new_today = today
        .checked_add_period(Period::new(3, TimeUnit::Years))
        .unwrap();
    let new_settlement = vars
        .calendar
        .advance(
            new_today,
            vars.settlement_days as i32,
            TimeUnit::Days,
            BusinessDayConvention::Following,
            false,
        )
        .unwrap();

    let h = Arc::new(RelinkableYieldTermStructure::new_empty());
    let implied = ImpliedTermStructure::new(h.clone(), new_settlement);
    assert!(implied.discount(new_settlement + 30, false).is_err());

    h.link_to(vars.term_structure.clone());
    assert!(implied.discount(new_settlement + 30, false).is_ok());
}

#[test]
fn test_f_spreaded() {
    use rustingale_termstructures::yields::{ForwardSpreadedTermStructure, YieldTermStructure};

    let vars = TsCommonVars::new();
    let tolerance = 1.0e-10;
    let me: Arc<dyn Quote> = Arc::new(SimpleQuote::new(0.01));
    let spreaded = ForwardSpreadedTermStructure::new(vars.term_structure.clone(), me.clone());

    let test_date = vars
        .term_structure
        .reference_date()
        .checked_add_period(Period::new(5, TimeUnit::Years))
        .unwrap();
    let tsdc = vars.term_structure.day_counter();
    let sprdc = spreaded.day_counter();
    let forward = vars
        .term_structure
        .forward_rate(
            test_date,
            test_date,
            tsdc,
            Compounding::Continuous,
            Frequency::NoFrequency,
            false,
        )
        .unwrap()
        .rate();
    let spreaded_forward = spreaded
        .forward_rate(
            test_date,
            test_date,
            sprdc,
            Compounding::Continuous,
            Frequency::NoFrequency,
            false,
        )
        .unwrap()
        .rate();
    assert!(
        (forward - (spreaded_forward - me.value().unwrap())).abs() <= tolerance,
        "forward={forward}, spreaded_forward={spreaded_forward}"
    );
}

#[test]
fn test_f_spreaded_obs() {
    use rustingale_termstructures::bootstrap::BootstrapQuote;
    use rustingale_termstructures::yields::{
        ForwardSpreadedTermStructure, RelinkableYieldTermStructure, YieldTermStructure,
    };

    let vars = TsCommonVars::new();
    let me = Arc::new(BootstrapQuote::new(0.01));
    let h = Arc::new(RelinkableYieldTermStructure::new_empty());
    let spreaded = ForwardSpreadedTermStructure::new(h.clone(), me.clone());

    let test_date = vars
        .term_structure
        .reference_date()
        .checked_add_period(Period::new(5, TimeUnit::Years))
        .unwrap();
    assert!(spreaded.discount(test_date, false).is_err());

    h.link_to(vars.term_structure.clone());
    let f1 = spreaded
        .forward_rate(
            test_date,
            test_date,
            spreaded.day_counter(),
            Compounding::Continuous,
            Frequency::NoFrequency,
            false,
        )
        .unwrap()
        .rate();

    me.set_value(0.005);
    let f2 = spreaded
        .forward_rate(
            test_date,
            test_date,
            spreaded.day_counter(),
            Compounding::Continuous,
            Frequency::NoFrequency,
            false,
        )
        .unwrap()
        .rate();
    assert!((f1 - f2 - 0.005).abs() < 1e-10);
}

#[test]
fn test_z_spreaded() {
    use rustingale_termstructures::yields::{YieldTermStructure, ZeroSpreadedTermStructure};

    let vars = TsCommonVars::new();
    let tolerance = 1.0e-10;
    let me: Arc<dyn Quote> = Arc::new(SimpleQuote::new(0.01));
    let spreaded = ZeroSpreadedTermStructure::continuous(vars.term_structure.clone(), me.clone());

    let test_date = vars
        .term_structure
        .reference_date()
        .checked_add_period(Period::new(5, TimeUnit::Years))
        .unwrap();
    let rfdc = vars.term_structure.day_counter();
    let zero = vars
        .term_structure
        .zero_rate(
            test_date,
            rfdc,
            Compounding::Continuous,
            Frequency::NoFrequency,
            false,
        )
        .unwrap()
        .rate();
    let spreaded_zero = spreaded
        .zero_rate(
            test_date,
            rfdc,
            Compounding::Continuous,
            Frequency::NoFrequency,
            false,
        )
        .unwrap()
        .rate();
    assert!(
        (zero - (spreaded_zero - me.value().unwrap())).abs() <= tolerance,
        "zero={zero}, spreaded_zero={spreaded_zero}"
    );
}

#[test]
fn test_z_spreaded_obs() {
    use rustingale_termstructures::bootstrap::BootstrapQuote;
    use rustingale_termstructures::yields::{
        RelinkableYieldTermStructure, YieldTermStructure, ZeroSpreadedTermStructure,
    };

    let vars = TsCommonVars::new();
    let me = Arc::new(BootstrapQuote::new(0.01));
    let h = Arc::new(RelinkableYieldTermStructure::new(
        vars.dummy_term_structure.clone(),
    ));
    let spreaded = ZeroSpreadedTermStructure::continuous(h.clone(), me.clone());

    let test_date = vars
        .term_structure
        .reference_date()
        .checked_add_period(Period::new(5, TimeUnit::Years))
        .unwrap();
    h.link_to(vars.term_structure.clone());
    let z1 = spreaded
        .zero_rate(
            test_date,
            spreaded.day_counter(),
            Compounding::Continuous,
            Frequency::NoFrequency,
            false,
        )
        .unwrap()
        .rate();

    me.set_value(0.005);
    let z2 = spreaded
        .zero_rate(
            test_date,
            spreaded.day_counter(),
            Compounding::Continuous,
            Frequency::NoFrequency,
            false,
        )
        .unwrap()
        .rate();
    assert!((z1 - z2 - 0.005).abs() < 1e-10);
}

#[test]
fn test_create_with_null_underlying() {
    use rustingale_termstructures::yields::{
        RelinkableYieldTermStructure, ZeroSpreadedTermStructure,
    };

    let vars = TsCommonVars::new();
    let spread: Arc<dyn Quote> = Arc::new(SimpleQuote::new(0.01));
    let underlying = Arc::new(RelinkableYieldTermStructure::new_empty());
    let spreaded = ZeroSpreadedTermStructure::continuous(underlying.clone(), spread);

    underlying.link_to(vars.term_structure);
    let _ = spreaded.reference_date();
}

#[test]
fn test_linear_interpolation_spreaded_forward_rate() {
    use rustingale_termstructures::yields::{
        InterpolatedPiecewiseForwardSpreadedTermStructure, YieldTermStructure,
    };

    let vars = TsCommonVars::new();
    let dc = vars.term_structure.day_counter().clone();
    let today = Date::from_ymd(2009, Month::June, 9).unwrap();
    let settlement = vars
        .calendar
        .advance(
            today,
            vars.settlement_days as i32,
            TimeUnit::Days,
            BusinessDayConvention::Following,
            false,
        )
        .unwrap();

    let spreads: Vec<Arc<dyn Quote>> = vec![
        Arc::new(SimpleQuote::new(0.02)),
        Arc::new(SimpleQuote::new(0.03)),
    ];
    let d0 = vars
        .calendar
        .advance(
            today,
            100,
            TimeUnit::Days,
            BusinessDayConvention::Following,
            false,
        )
        .unwrap();
    let d1 = vars
        .calendar
        .advance(
            today,
            150,
            TimeUnit::Days,
            BusinessDayConvention::Following,
            false,
        )
        .unwrap();
    let d2 = vars
        .calendar
        .advance(
            today,
            120,
            TimeUnit::Days,
            BusinessDayConvention::Following,
            false,
        )
        .unwrap();

    let spreaded = InterpolatedPiecewiseForwardSpreadedTermStructure::new(
        vars.term_structure.clone(),
        spreads,
        vec![d0, d1],
        Linear,
    )
    .unwrap();

    let time0 = dc.year_fraction(settlement, d0);
    let time1 = dc.year_fraction(settlement, d1);
    let time2 = dc.year_fraction(settlement, d2);
    let m = (0.03 - 0.02) / (time1 - time0);
    let t = dc.year_fraction(settlement, d2);

    let expected = vars
        .term_structure
        .forward_rate_time(t, t, Compounding::Continuous, Frequency::NoFrequency, true)
        .unwrap()
        .rate()
        + (m * (time2 - time0) + 0.02);
    let calculated = spreaded
        .forward_rate_time(t, t, Compounding::Continuous, Frequency::NoFrequency, true)
        .unwrap()
        .rate();
    assert!(
        (calculated - expected).abs() <= 1e-9,
        "calculated={calculated}, expected={expected}"
    );
}

#[test]
fn test_forward_flat_interpolation_spreaded_forward_rate() {
    use rustingale_math::interpolations::ForwardFlat;
    use rustingale_termstructures::yields::{
        InterpolatedPiecewiseForwardSpreadedTermStructure, YieldTermStructure,
    };

    let vars = TsCommonVars::new();
    let dc = vars.term_structure.day_counter().clone();
    let today = Date::from_ymd(2009, Month::June, 9).unwrap();
    let spread1: Arc<dyn Quote> = Arc::new(SimpleQuote::new(0.02));
    let spread2: Arc<dyn Quote> = Arc::new(SimpleQuote::new(0.03));
    let spread_dates = vec![
        vars.calendar
            .advance(
                today,
                75,
                TimeUnit::Days,
                BusinessDayConvention::Following,
                false,
            )
            .unwrap(),
        vars.calendar
            .advance(
                today,
                260,
                TimeUnit::Days,
                BusinessDayConvention::Following,
                false,
            )
            .unwrap(),
    ];
    let interpolation_date = vars
        .calendar
        .advance(
            today,
            100,
            TimeUnit::Days,
            BusinessDayConvention::Following,
            false,
        )
        .unwrap();

    let spreaded = InterpolatedPiecewiseForwardSpreadedTermStructure::new(
        vars.term_structure.clone(),
        vec![spread1.clone(), spread2],
        spread_dates,
        ForwardFlat,
    )
    .unwrap();

    let t = dc.year_fraction(today, interpolation_date);
    let expected = vars
        .term_structure
        .forward_rate_time(t, t, Compounding::Continuous, Frequency::NoFrequency, true)
        .unwrap()
        .rate()
        + spread1.value().unwrap();
    let calculated = spreaded
        .forward_rate_time(t, t, Compounding::Continuous, Frequency::NoFrequency, true)
        .unwrap()
        .rate();
    assert!(
        (calculated - expected).abs() <= 1e-9,
        "calculated={calculated}, expected={expected}"
    );
}

#[test]
fn test_backward_flat_interpolation_spreaded_forward_rate() {
    use rustingale_math::interpolations::BackwardFlat;
    use rustingale_termstructures::yields::{
        InterpolatedPiecewiseForwardSpreadedTermStructure, YieldTermStructure,
    };

    let vars = TsCommonVars::new();
    let dc = vars.term_structure.day_counter().clone();
    let today = Date::from_ymd(2009, Month::June, 9).unwrap();
    let spread1: Arc<dyn Quote> = Arc::new(SimpleQuote::new(0.02));
    let spread2: Arc<dyn Quote> = Arc::new(SimpleQuote::new(0.03));
    let spread3: Arc<dyn Quote> = Arc::new(SimpleQuote::new(0.04));
    let spread_dates = vec![
        vars.calendar
            .advance(
                today,
                100,
                TimeUnit::Days,
                BusinessDayConvention::Following,
                false,
            )
            .unwrap(),
        vars.calendar
            .advance(
                today,
                200,
                TimeUnit::Days,
                BusinessDayConvention::Following,
                false,
            )
            .unwrap(),
        vars.calendar
            .advance(
                today,
                300,
                TimeUnit::Days,
                BusinessDayConvention::Following,
                false,
            )
            .unwrap(),
    ];
    let interpolation_date = vars
        .calendar
        .advance(
            today,
            110,
            TimeUnit::Days,
            BusinessDayConvention::Following,
            false,
        )
        .unwrap();

    let spreaded = InterpolatedPiecewiseForwardSpreadedTermStructure::new(
        vars.term_structure.clone(),
        vec![spread1, spread2.clone(), spread3],
        spread_dates,
        BackwardFlat,
    )
    .unwrap();

    let t = dc.year_fraction(today, interpolation_date);
    let expected = vars
        .term_structure
        .forward_rate_time(t, t, Compounding::Continuous, Frequency::NoFrequency, true)
        .unwrap()
        .rate()
        + spread2.value().unwrap();
    let calculated = spreaded
        .forward_rate_time(t, t, Compounding::Continuous, Frequency::NoFrequency, true)
        .unwrap()
        .rate();
    assert!(
        (calculated - expected).abs() <= 1e-9,
        "calculated={calculated}, expected={expected}"
    );
}

#[test]
fn test_backward_flat_interpolation_zero_rate() {
    use rustingale_math::interpolations::{BackwardFlat, Interpolator};
    use rustingale_termstructures::yields::{
        InterpolatedPiecewiseForwardSpreadedTermStructure, YieldTermStructure,
    };

    let vars = TsCommonVars::new();
    let dc = vars.term_structure.day_counter().clone();
    let today = Date::from_ymd(2009, Month::June, 9).unwrap();
    let reference_date = vars.term_structure.reference_date();

    let spreads: Vec<Arc<dyn Quote>> = vec![
        Arc::new(SimpleQuote::new(0.02)),
        Arc::new(SimpleQuote::new(0.03)),
        Arc::new(SimpleQuote::new(0.04)),
    ];
    let spread_dates = vec![
        vars.calendar
            .advance(
                today,
                100,
                TimeUnit::Days,
                BusinessDayConvention::Following,
                false,
            )
            .unwrap(),
        vars.calendar
            .advance(
                today,
                200,
                TimeUnit::Days,
                BusinessDayConvention::Following,
                false,
            )
            .unwrap(),
        vars.calendar
            .advance(
                today,
                300,
                TimeUnit::Days,
                BusinessDayConvention::Following,
                false,
            )
            .unwrap(),
    ];
    let times: Vec<f64> = spread_dates
        .iter()
        .map(|&d| dc.year_fraction(reference_date, d))
        .collect();
    let spread_values: Vec<f64> = spreads.iter().map(|s| s.value().unwrap()).collect();

    let interpolation_date = vars
        .calendar
        .advance(
            today,
            110,
            TimeUnit::Days,
            BusinessDayConvention::Following,
            false,
        )
        .unwrap();

    let spreaded = InterpolatedPiecewiseForwardSpreadedTermStructure::new(
        vars.term_structure.clone(),
        spreads,
        spread_dates,
        BackwardFlat,
    )
    .unwrap();

    let bck_flat = BackwardFlat.interpolate(times, spread_values).unwrap();
    let t = dc.year_fraction(today, interpolation_date);
    let non_spreaded_rate = vars
        .term_structure
        .zero_rate_time(t, Compounding::Continuous, Frequency::NoFrequency, true)
        .unwrap()
        .rate();
    let spread_primitive = bck_flat.primitive_with_extrapolation(t, true).unwrap() / t;
    let expected_zero = non_spreaded_rate + spread_primitive;
    let interpolated_zero = spreaded
        .zero_rate_time(t, Compounding::Continuous, Frequency::NoFrequency, true)
        .unwrap()
        .rate();

    assert!(
        (interpolated_zero - expected_zero).abs() <= 1e-9,
        "interpolated_zero={interpolated_zero}, expected_zero={expected_zero}"
    );
}

#[test]
fn test_link_to_null_underlying() {
    use rustingale_termstructures::yields::{
        RelinkableYieldTermStructure, ZeroSpreadedTermStructure,
    };

    let vars = TsCommonVars::new();
    let spread: Arc<dyn Quote> = Arc::new(SimpleQuote::new(0.01));
    let underlying = Arc::new(RelinkableYieldTermStructure::new(vars.term_structure));
    let spreaded = ZeroSpreadedTermStructure::continuous(underlying.clone(), spread);
    let _ = spreaded.reference_date();
    underlying.reset();
    assert!(!underlying.is_linked());
}

#[test]
#[expect(clippy::too_many_lines)]
fn test_composite_zero_yield_structures() {
    use rustingale_termstructures::yields::{
        CompositeZeroYieldStructure, ForwardCurve, YieldTermStructure,
    };

    let dates1 = vec![
        Date::from_ymd(2017, Month::November, 10).unwrap(),
        Date::from_ymd(2017, Month::November, 13).unwrap(),
        Date::from_ymd(2018, Month::February, 12).unwrap(),
        Date::from_ymd(2018, Month::May, 10).unwrap(),
        Date::from_ymd(2018, Month::August, 10).unwrap(),
        Date::from_ymd(2018, Month::November, 12).unwrap(),
        Date::from_ymd(2018, Month::December, 21).unwrap(),
        Date::from_ymd(2020, Month::January, 15).unwrap(),
        Date::from_ymd(2021, Month::March, 31).unwrap(),
        Date::from_ymd(2023, Month::February, 28).unwrap(),
        Date::from_ymd(2026, Month::December, 21).unwrap(),
        Date::from_ymd(2030, Month::January, 31).unwrap(),
        Date::from_ymd(2031, Month::February, 28).unwrap(),
        Date::from_ymd(2036, Month::March, 31).unwrap(),
        Date::from_ymd(2041, Month::February, 28).unwrap(),
        Date::from_ymd(2048, Month::February, 28).unwrap(),
        Date::from_ymd(2141, Month::December, 31).unwrap(),
    ];
    let rates1 = vec![
        0.065_582_321_313_252_4,
        0.065_582_321_313_252_4,
        0.069_945_502_415_687_7,
        0.079_910_713_923_349_7,
        0.081_393_195_102_257_7,
        0.084_161_582_066_669_1,
        0.050_129_791_900_414_5,
        0.082_348_358_343_965_8,
        0.086_072_003_092_446_6,
        0.092_288_760_437_568_8,
        0.105_889_022_789_96,
        0.117_021_968_693_922,
        0.109_824_660_896_137,
        0.109_231_572_878_364,
        0.119_218_123_236_241,
        0.128_647_300_167_664,
        0.050_608_699_528_875_1,
    ];
    let ts1: Arc<dyn YieldTermStructure> = Arc::new(
        ForwardCurve::new(dates1, rates1, DayCounter::new(Actual365Fixed::new())).unwrap(),
    );

    let dates2 = vec![
        Date::from_ymd(2017, Month::November, 10).unwrap(),
        Date::from_ymd(2017, Month::November, 13).unwrap(),
        Date::from_ymd(2017, Month::December, 11).unwrap(),
        Date::from_ymd(2018, Month::February, 12).unwrap(),
        Date::from_ymd(2018, Month::May, 10).unwrap(),
        Date::from_ymd(2022, Month::January, 31).unwrap(),
        Date::from_ymd(2023, Month::December, 7).unwrap(),
        Date::from_ymd(2025, Month::January, 31).unwrap(),
        Date::from_ymd(2028, Month::March, 31).unwrap(),
        Date::from_ymd(2033, Month::December, 7).unwrap(),
        Date::from_ymd(2038, Month::February, 1).unwrap(),
        Date::from_ymd(2046, Month::April, 2).unwrap(),
        Date::from_ymd(2051, Month::January, 2).unwrap(),
        Date::from_ymd(2141, Month::December, 31).unwrap(),
    ];
    let rates2 = vec![
        0.056_656_806_197_189,
        0.056_656_806_197_189,
        0.041_954_163_345_447_3,
        0.028_668_105_001_979_7,
        0.014_884_022_695_959_3,
        0.024_668_023_837_436_3,
        0.025_534_906_781_059_9,
        0.029_890_718_471_192_7,
        0.026_394_392_792_205_3,
        0.029_192_452_653_980_2,
        0.027_004_927_616_355_6,
        0.028_775_807_327_614,
        0.029_356_771_164_179_2,
        0.010_518_655_099_659,
    ];
    let ts2: Arc<dyn YieldTermStructure> = Arc::new(
        ForwardCurve::new(dates2, rates2, DayCounter::new(Actual365Fixed::new())).unwrap(),
    );

    let compound_curve = CompositeZeroYieldStructure::continuous(ts1, ts2, |x, y| x - y);

    let check_dates = [
        Date::from_ymd(2017, Month::November, 10).unwrap(),
        Date::from_ymd(2017, Month::December, 15).unwrap(),
        Date::from_ymd(2018, Month::June, 15).unwrap(),
        Date::from_ymd(2029, Month::September, 15).unwrap(),
        Date::from_ymd(2038, Month::September, 15).unwrap(),
        Date::from_ymd(2046, Month::March, 15).unwrap(),
        Date::from_ymd(2141, Month::December, 15).unwrap(),
    ];
    let expected_rates = [
        0.008_925_515_115_279_86,
        0.027_875_532_256_278_8,
        0.051_200_176_860_345_6,
        0.072_994_147_426_354_6,
        0.077_833_330_949_845_9,
        0.082_845_165_913_900_4,
        0.050_357_380_752_174_2,
    ];

    let dc = DayCounter::new(Actual365Fixed::new());
    for (d, expected) in check_dates.into_iter().zip(expected_rates) {
        let actual = compound_curve
            .zero_rate(
                d,
                &dc,
                Compounding::Continuous,
                Frequency::NoFrequency,
                false,
            )
            .unwrap()
            .rate();
        assert!(
            (actual - expected).abs() <= 1.0e-10,
            "at {d}: actual={actual}, expected={expected}"
        );
    }
}

#[test]
fn test_null_time_to_reference() {
    use rustingale_termstructures::yields::{FlatForward, YieldTermStructure};
    use rustingale_time::daycounters::{Thirty360, Thirty360Convention};

    let rate = 0.02;
    let dc = DayCounter::new(Thirty360::new(Thirty360Convention::BondBasis));
    let curve = FlatForward::continuous(
        Date::from_ymd(2023, Month::August, 30).unwrap(),
        rate,
        dc.clone(),
    )
    .unwrap();

    let calculated = curve
        .zero_rate(
            Date::from_ymd(2023, Month::August, 31).unwrap(),
            &dc,
            Compounding::Continuous,
            Frequency::NoFrequency,
            false,
        )
        .unwrap()
        .rate();
    assert!(
        (calculated - rate).abs() <= 1.0e-10,
        "calculated={calculated}, expected={rate}"
    );
}
