//! Port of QuantLib C++ `test-suite/indexes.cpp` plus comprehensive verification of
//! `FixingHistory`, `BMAIndex`, `SwapIndex`, `OvernightIndexedSwapIndex`, `Region`,
//! `ZeroInflationIndex`, `YoYInflationIndex`, `Cpi`, and `Send + Sync` bounds.

use rustingale_core::{Compounding, Real};
use rustingale_currencies::{Currency, EURCurrency, GBPCurrency, ILSCurrency, USDCurrency};
use rustingale_indexes::{
    AUCPI, AUDLibor, Aonia, BMAIndex, Bbsw, Bbsw3M, Bibor, Bibor3M, BiborSW, Bkbm, Bkbm3M,
    CADLibor, CADLiborON, CHFLibor, Cdi, Cdor, ChfLiborSwapIsdaFix, Corra, Cpi,
    CpiInterpolationType, CustomIborIndex, CustomRegion, DKKLibor, DailyTenorCHFLibor,
    DailyTenorEURLibor, DailyTenorGBPLibor, DailyTenorJPYLibor, DailyTenorLibor,
    DailyTenorUSDLibor, Destr, EUHICP, EUHICPXT, EURLibor, EURLibor1M, EURLiborON, Eonia,
    EquityIndex, Estr, EurLiborSwapIfrFix, EurLiborSwapIsdaFixA, EurLiborSwapIsdaFixB, Euribor,
    Euribor1M, Euribor1W, Euribor1Y, Euribor3M, Euribor6M, Euribor365, EuriborSwapIfrFix,
    EuriborSwapIsdaFixA, EuriborSwapIsdaFixB, FRHICP, FedFunds, FixingHistory, GBPLibor,
    GBPLiborON, GbpLiborSwapIsdaFix, IborIndex, Index, InflationIndex, InterestRateIndex, JPYLibor,
    Jibar, JpyLiborSwapIsdaFixAm, JpyLiborSwapIsdaFixPm, Kofr, Libor, Mosprime, NZDLibor, Nibor,
    Nzocr, OvernightIndex, OvernightIndexedSwapIndex, Pribor, RateAveragingType, Region, Robor,
    SEKLibor, Saron, Shibor, Shir, Sofr, Sonia, SwapIndex, Swestr, THBFIX, TRLibor, Tibor, Tonar,
    UKHICP, UKRPI, USCPI, USDLibor, USDLiborON, UsdLiborSwapIsdaFixAm, UsdLiborSwapIsdaFixPm,
    Wibor, YYAUCPI, YYEUHICP, YYEUHICPXT, YYFRHICP, YYUKRPI, YYUSCPI, YYZACPI, YoYInflationIndex,
    ZACPI, Zaronia, ZeroInflationIndex, Zibor,
};
use rustingale_termstructures::{
    FlatForward, FlatYoYInflationCurve, FlatZeroInflationCurve, YieldTermStructure,
    YoYInflationTermStructure, ZeroInflationTermStructure,
};
use rustingale_time::calendars::{
    BespokeCalendar, Brazil, BrazilMarket, Israel, IsraelMarket, Target,
};
use rustingale_time::daycounters::{Actual360, Actual365Fixed, Business252};
use rustingale_time::{BusinessDayConvention, Calendar, Date, Frequency, Month, Period, TimeUnit};
use std::sync::Arc;

// ---------------------------------------------------------------------------
// QuantLib C++ test-suite/indexes.cpp ports
// ---------------------------------------------------------------------------
// Note on `testFixingObservability`:
// QuantLib C++ `testFixingObservability` tests Observer/Observable notifications
// (`Flag::registerWith`) when `addFixing` is called. Rustingale uses an explicit-context
// immutable snapshot architecture with `FixingHistory` rather than a global Observer
// graph, so `testFixingObservability` is omitted and replaced by explicit shared
// `FixingHistory` visibility checks below.

#[test]
fn test_fixing_has_historical_fixing() {
    let history = FixingHistory::new();
    let euribor_3m = Euribor3M::new().with_fixing_history(history.clone());
    let euribor_6m = Euribor6M::new().with_fixing_history(history.clone());
    let euribor_6m_a = Euribor6M::new().with_fixing_history(history.clone());

    let mut today = Date::new(15, Month::May, 2025).unwrap();
    while !euribor_6m.is_valid_fixing_date(today) {
        today -= 1;
    }

    euribor_6m.add_fixing(today, 0.01, false).unwrap();

    assert!(!euribor_3m.has_historical_fixing(today));
    assert!(euribor_6m.has_historical_fixing(today));
    assert!(euribor_6m_a.has_historical_fixing(today));

    history.clear_histories();

    assert!(!euribor_3m.has_historical_fixing(today));
    assert!(!euribor_6m.has_historical_fixing(today));
    assert!(!euribor_6m_a.has_historical_fixing(today));
}

#[test]
fn test_tenor_normalization() {
    let target: Calendar = Target::new().into();
    let dc = Actual360::new().into();

    let i12m = IborIndex::new(
        "foo",
        Period::new(12, TimeUnit::Months),
        2,
        Currency::empty_currency(),
        target.clone(),
        BusinessDayConvention::Following,
        false,
        dc,
    );
    let i1y = IborIndex::new(
        "foo",
        Period::new(1, TimeUnit::Years),
        2,
        Currency::empty_currency(),
        target.clone(),
        BusinessDayConvention::Following,
        false,
        Actual360::new().into(),
    );
    assert_eq!(i12m.name(), i1y.name());

    let i6d = IborIndex::new(
        "foo",
        Period::new(6, TimeUnit::Days),
        2,
        Currency::empty_currency(),
        target.clone(),
        BusinessDayConvention::Following,
        false,
        Actual360::new().into(),
    );
    let i7d = IborIndex::new(
        "foo",
        Period::new(7, TimeUnit::Days),
        2,
        Currency::empty_currency(),
        target,
        BusinessDayConvention::Following,
        false,
        Actual360::new().into(),
    );

    let test_date = Date::new(28, Month::April, 2023).unwrap();
    let maturity_6d = i6d.maturity_date(test_date).unwrap();
    let maturity_7d = i7d.maturity_date(test_date).unwrap();
    assert!(
        maturity_6d < maturity_7d,
        "inconsistent maturity dates: 6d={maturity_6d}, 7d={maturity_7d}"
    );
}

#[test]
fn test_custom_ibor_index() {
    let mut fix_cal: Calendar = BespokeCalendar::new("Fixings").into();
    fix_cal.add_holiday(Date::new(8, Month::January, 2025).unwrap());

    let mut val_cal: Calendar = BespokeCalendar::new("Value").into();
    val_cal.add_holiday(Date::new(21, Month::January, 2025).unwrap());

    let mut mat_cal: Calendar = BespokeCalendar::new("Maturity").into();
    mat_cal.add_holiday(Date::new(7, Month::January, 2025).unwrap());
    mat_cal.add_holiday(Date::new(15, Month::January, 2025).unwrap());
    mat_cal.add_holiday(Date::new(23, Month::April, 2025).unwrap());
    mat_cal.add_holiday(Date::new(30, Month::April, 2025).unwrap());

    let ibor = CustomIborIndex::new(
        "Custom Ibor",
        Period::new(3, TimeUnit::Months),
        2,
        Currency::empty_currency(),
        fix_cal.clone(),
        val_cal.clone(),
        mat_cal.clone(),
        BusinessDayConvention::ModifiedFollowing,
        true,
        Actual360::new().into(),
    );
    let ibor_clone = ibor.clone_with_forwarding(None);

    for index in [&ibor, &ibor_clone] {
        assert_eq!(index.fixing_calendar(), fix_cal);
        assert_eq!(index.value_calendar(), &val_cal);
        assert_eq!(index.maturity_calendar(), &mat_cal);

        let err = index
            .value_date(Date::new(8, Month::January, 2025).unwrap())
            .unwrap_err();
        assert!(
            err.to_string()
                .contains("Fixing date January 8th, 2025 is not valid"),
            "unexpected error: {err}"
        );

        assert_eq!(
            index
                .value_date(Date::new(7, Month::January, 2025).unwrap())
                .unwrap(),
            Date::new(9, Month::January, 2025).unwrap()
        );
        assert_eq!(
            index
                .value_date(Date::new(13, Month::January, 2025).unwrap())
                .unwrap(),
            Date::new(16, Month::January, 2025).unwrap()
        );
        assert_eq!(
            index
                .value_date(Date::new(20, Month::January, 2025).unwrap())
                .unwrap(),
            Date::new(23, Month::January, 2025).unwrap()
        );

        assert_eq!(
            index
                .fixing_date(Date::new(23, Month::January, 2025).unwrap())
                .unwrap(),
            Date::new(20, Month::January, 2025).unwrap()
        );
        assert_eq!(
            index
                .fixing_date(Date::new(16, Month::January, 2025).unwrap())
                .unwrap(),
            Date::new(14, Month::January, 2025).unwrap()
        );
        assert_eq!(
            index
                .fixing_date(Date::new(10, Month::January, 2025).unwrap())
                .unwrap(),
            Date::new(7, Month::January, 2025).unwrap()
        );

        assert_eq!(
            index
                .maturity_date(Date::new(23, Month::January, 2025).unwrap())
                .unwrap(),
            Date::new(24, Month::April, 2025).unwrap()
        );
        assert_eq!(
            index
                .maturity_date(Date::new(30, Month::January, 2025).unwrap())
                .unwrap(),
            Date::new(29, Month::April, 2025).unwrap()
        );
        assert_eq!(
            index
                .maturity_date(Date::new(28, Month::February, 2025).unwrap())
                .unwrap(),
            Date::new(31, Month::May, 2025).unwrap()
        );
    }
}

#[test]
fn test_cdi_index() {
    let today = Date::new(15, Month::May, 2025).unwrap();
    let ts: Arc<dyn YieldTermStructure> =
        Arc::new(FlatForward::continuous(today, 0.05, Business252::default().into()).unwrap());

    let cdi = Cdi::new(Some(ts.clone()));
    let brl_cal: Calendar = Brazil::new(BrazilMarket::Settlement).into();
    let test_fixing_date = brl_cal
        .advance_period(
            today,
            Period::new(1, TimeUnit::Months),
            BusinessDayConvention::Following,
            false,
        )
        .unwrap();
    let forecast = cdi.forecast_fixing(test_fixing_date).unwrap();

    let discount_start = ts.discount(test_fixing_date, false).unwrap();
    let next_day = brl_cal
        .advance_period(
            test_fixing_date,
            Period::new(1, TimeUnit::Days),
            BusinessDayConvention::Following,
            false,
        )
        .unwrap();
    let discount_end = ts.discount(next_day, false).unwrap();

    let approx = (discount_start / discount_end).powf(252.0) - 1.0;
    assert!(
        (0.05127 - forecast).abs() < 1e-5,
        "forecast {forecast} != 0.05127"
    );
    assert!(
        (approx - forecast).abs() < 1e-6,
        "forecast {forecast} != approx {approx}"
    );
}

#[test]
fn test_shir_index() {
    let shir = Shir::new();

    assert_eq!(shir.family_name(), "Shir");
    assert_eq!(shir.fixing_days(), 0);
    assert_eq!(shir.currency(), &ILSCurrency::new());
    assert_eq!(
        shir.fixing_calendar(),
        Israel::new(IsraelMarket::SHIR).into()
    );
    assert_eq!(shir.day_counter(), &Actual365Fixed::new().into());
}

// ---------------------------------------------------------------------------
// Additional coverage: FixingHistory, BMAIndex, SwapIndex, OIS, Inflation, Concrete Indexes
// ---------------------------------------------------------------------------

#[test]
fn test_fixing_history_validation_and_case_insensitivity() {
    let history = FixingHistory::new();
    let e6m = Euribor6M::new().with_fixing_history(history.clone());

    let valid_date = Date::new(15, Month::May, 2025).unwrap();
    let weekend_date = Date::new(17, Month::May, 2025).unwrap();

    e6m.add_fixing(valid_date, 0.035, false).unwrap();
    // Case-insensitive lookup in FixingHistory
    assert!(history.has_historical_fixing("EURIBOR6M ACTUAL/360", valid_date));
    assert_eq!(
        history.past_fixing("euribor6m actual/360", valid_date),
        Some(0.035)
    );

    // Same value within close_enough succeeds
    e6m.add_fixing(valid_date, 0.035, false).unwrap();
    // Different value without force_overwrite fails
    assert!(e6m.add_fixing(valid_date, 0.036, false).is_err());
    // force_overwrite succeeds
    e6m.add_fixing(valid_date, 0.036, true).unwrap();
    assert_eq!(e6m.past_fixing(valid_date).unwrap(), Some(0.036));

    // Invalid date fails
    assert!(e6m.add_fixing(weekend_date, 0.035, false).is_err());
    // Non-finite fails
    assert!(e6m.add_fixing(valid_date, Real::NAN, true).is_err());
}

#[test]
fn test_bma_index() {
    let today = Date::new(14, Month::May, 2025).unwrap(); // Wednesday
    let ts: Arc<dyn YieldTermStructure> = Arc::new(
        FlatForward::new(
            today,
            0.04,
            Actual365Fixed::new().into(),
            Compounding::Continuous,
            Frequency::Annual,
        )
        .unwrap(),
    );

    let bma = BMAIndex::new(Some(ts));
    assert!(bma.is_valid_fixing_date(today));
    let thursday = Date::new(15, Month::May, 2025).unwrap();
    assert!(!bma.is_valid_fixing_date(thursday));

    let forecast = bma.fixing(today, today, true).unwrap();
    assert!(forecast > 0.039 && forecast < 0.042, "forecast={forecast}");

    let sched = bma
        .fixing_schedule(
            Date::new(1, Month::May, 2025).unwrap(),
            Date::new(31, Month::May, 2025).unwrap(),
        )
        .unwrap();
    assert!(sched.len() >= 4);
}

#[test]
fn test_swap_index_and_ois_index() {
    let today = Date::new(15, Month::May, 2025).unwrap();
    let flat_rate = 0.035;
    let curve: Arc<dyn YieldTermStructure> =
        Arc::new(FlatForward::continuous(today, flat_rate, Actual365Fixed::new().into()).unwrap());

    let swap_5y =
        EuriborSwapIsdaFixA::with_forwarding(Period::new(5, TimeUnit::Years), Some(curve.clone()))
            .unwrap();
    let par_rate = swap_5y.fixing(today, today, true).unwrap();
    let expected_annual = flat_rate.exp() - 1.0;
    // Swap par rate with annual 30/360 fixed vs 6M Euribor should be very close to annual compounded rate
    assert!(
        (par_rate - expected_annual).abs() < 0.002,
        "par_rate={par_rate}, expected_annual={expected_annual}"
    );

    let mat = swap_5y
        .maturity_date(swap_5y.value_date(today).unwrap())
        .unwrap();
    assert!(mat > today);

    // Exogenous discount clone
    let disc_curve: Arc<dyn YieldTermStructure> =
        Arc::new(FlatForward::continuous(today, 0.025, Actual365Fixed::new().into()).unwrap());
    let cloned = swap_5y.clone_with_curves(Some(curve.clone()), Some(disc_curve));
    assert!(cloned.exogenous_discount());
    let par_exog = cloned.fixing(today, today, true).unwrap();
    assert!(par_exog.is_finite() && par_exog > 0.0);

    // OIS index
    let sofr = Sofr::with_forwarding(Some(curve));
    let ois = OvernightIndexedSwapIndex::new(
        "USD-SOFR-OIS",
        Period::new(2, TimeUnit::Years),
        2,
        USDCurrency::new(),
        sofr,
        true,
        RateAveragingType::Compound,
    );
    let ois_rate = ois.fixing(today, today, true).unwrap();
    assert!(
        (ois_rate - expected_annual).abs() < 0.002,
        "ois_rate={ois_rate}, expected_annual={expected_annual}"
    );
}

#[test]
fn test_inflation_indexes_and_cpi() {
    let eval_date = Date::new(15, Month::May, 2025).unwrap();
    let base_date = Date::new(1, Month::January, 2025).unwrap();
    let dc: rustingale_time::DayCounter = Actual365Fixed::new().into();

    let zero_curve: Arc<dyn ZeroInflationTermStructure> = Arc::new(
        FlatZeroInflationCurve::new(
            eval_date,
            base_date,
            0.03,
            Frequency::Monthly,
            dc.clone(),
            None,
        )
        .unwrap(),
    );

    let eu_hicp = EUHICP::new(Some(zero_curve));
    assert_eq!(eu_hicp.name(), "EU HICP");
    assert_eq!(eu_hicp.region(), &rustingale_indexes::EURegion::new());
    assert_eq!(eu_hicp.currency(), &EURCurrency::new());

    // Store historical fixings for Jan..Mar 2025
    eu_hicp
        .add_fixing(Date::new(1, Month::January, 2025).unwrap(), 100.0, false)
        .unwrap();
    eu_hicp
        .add_fixing(Date::new(1, Month::February, 2025).unwrap(), 100.5, false)
        .unwrap();
    eu_hicp
        .add_fixing(Date::new(1, Month::March, 2025).unwrap(), 101.0, false)
        .unwrap();

    assert_eq!(
        eu_hicp.last_fixing_date().unwrap(),
        Date::new(1, Month::March, 2025).unwrap()
    );

    // Historical lookup
    let feb_mid = Date::new(15, Month::February, 2025).unwrap();
    assert_eq!(eu_hicp.fixing(feb_mid, eval_date, false).unwrap(), 100.5);

    // Lagged linear CPI interpolation
    let interp_val = Cpi::lagged_fixing(
        &eu_hicp,
        Date::new(15, Month::April, 2025).unwrap(),
        eval_date,
        Period::new(2, TimeUnit::Months),
        CpiInterpolationType::Linear,
    )
    .unwrap();
    assert!(interp_val > 100.5 && interp_val < 101.0);

    // Forecast beyond availability lag
    let dec_2025 = Date::new(1, Month::December, 2025).unwrap();
    assert!(eu_hicp.needs_forecast(dec_2025, eval_date).unwrap());
    let forecast = eu_hicp.fixing(dec_2025, eval_date, false).unwrap();
    assert!(forecast > 102.0);

    // YoY inflation curve & ratio YoY index
    let yoy_curve: Arc<dyn YoYInflationTermStructure> = Arc::new(
        FlatYoYInflationCurve::new(eval_date, base_date, 0.025, Frequency::Monthly, dc, None)
            .unwrap(),
    );
    let yy_ratio = YoYInflationIndex::from_underlying(
        eu_hicp.clone().into_zero_inflation().into_arc(),
        Some(yoy_curve.clone()),
    );
    assert!(yy_ratio.ratio());
    assert_eq!(yy_ratio.fixing(dec_2025, eval_date, false).unwrap(), 0.025);

    let yy_quoted = YYEUHICP::new(Some(yoy_curve));
    assert!(!yy_quoted.ratio());
    assert_eq!(yy_quoted.fixing(dec_2025, eval_date, false).unwrap(), 0.025);

    // Concrete regional types sanity checks
    let _ = (
        AUCPI::new(Frequency::Quarterly, false, None),
        YYAUCPI::new(Frequency::Quarterly, false, None),
        EUHICPXT::default(),
        YYEUHICPXT::default(),
        FRHICP::default(),
        YYFRHICP::default(),
        UKHICP::default(),
        UKRPI::default(),
        YYUKRPI::default(),
        USCPI::default(),
        YYUSCPI::default(),
        ZACPI::default(),
        YYZACPI::default(),
        CustomRegion::new("Custom", "CU"),
    );
}

#[test]
fn test_send_sync_bounds() {
    fn assert_send_sync<T: Send + Sync>() {}

    assert_send_sync::<FixingHistory>();
    assert_send_sync::<IborIndex>();
    assert_send_sync::<OvernightIndex>();
    assert_send_sync::<Libor>();
    assert_send_sync::<DailyTenorLibor>();
    assert_send_sync::<CustomIborIndex>();
    assert_send_sync::<Cdi>();
    assert_send_sync::<BMAIndex>();
    assert_send_sync::<SwapIndex>();
    assert_send_sync::<OvernightIndexedSwapIndex>();
    assert_send_sync::<Region>();
    assert_send_sync::<ZeroInflationIndex>();
    assert_send_sync::<YoYInflationIndex>();
    assert_send_sync::<EquityIndex>();
    assert_send_sync::<Arc<dyn Index>>();
    assert_send_sync::<Arc<dyn InterestRateIndex>>();
    assert_send_sync::<Arc<dyn InflationIndex>>();
}

#[test]
fn test_all_concrete_ibor_and_swap_constructors() {
    let p3m = Period::new(3, TimeUnit::Months);
    let p5y = Period::new(5, TimeUnit::Years);
    let p1d = Period::new(1, TimeUnit::Days);

    // Overnight
    let _ = (
        Aonia::new(),
        Corra::new(),
        Destr::new(),
        Eonia::new(),
        Estr::new(),
        FedFunds::new(),
        Kofr::new(),
        Nzocr::new(),
        Saron::new(),
        Shir::new(),
        Sofr::new(),
        Sonia::new(),
        Swestr::new(),
        Tonar::new(),
        Zaronia::new(),
    );

    // LIBOR family
    assert!(AUDLibor::new(p3m).is_ok());
    assert!(AUDLibor::new(p1d).is_err());
    assert!(CADLibor::new(p3m).is_ok());
    let _ = CADLiborON::new();
    assert!(CHFLibor::new(p3m).is_ok());
    assert!(DailyTenorCHFLibor::new(0, None).is_ok());
    assert!(DKKLibor::new(p3m).is_ok());
    assert!(GBPLibor::new(p3m).is_ok());
    assert!(DailyTenorGBPLibor::new(0, None).is_ok());
    let _ = GBPLiborON::new();
    assert!(JPYLibor::new(p3m).is_ok());
    assert!(DailyTenorJPYLibor::new(0, None).is_ok());
    assert!(NZDLibor::new(p3m).is_ok());
    assert!(SEKLibor::new(p3m).is_ok());
    assert!(USDLibor::new(p3m).is_ok());
    assert!(DailyTenorUSDLibor::new(0, None).is_ok());
    let _ = USDLiborON::new();

    // Euribor / EURLibor
    let _ = (
        Euribor1W::new(),
        Euribor1M::new(),
        Euribor3M::new(),
        Euribor6M::new(),
        Euribor1Y::new(),
        EURLiborON::new(),
        EURLibor1M::new(),
    );
    assert!(Euribor::new(p3m).is_ok());
    assert!(Euribor::new(p1d).is_err());
    assert!(Euribor365::new(p3m).is_ok());
    assert!(EURLibor::new(p3m).is_ok());
    assert!(EURLibor::new(p1d).is_err());
    let _ = DailyTenorEURLibor::new(0, None);

    // Regional IBORs
    assert!(Bbsw::new(p3m).is_ok());
    let _ = Bbsw3M::new();
    assert!(Bibor::new(p3m).is_ok());
    let _ = (BiborSW::new(), Bibor3M::new());
    assert!(Bkbm::new(p3m).is_ok());
    let _ = Bkbm3M::new();
    assert!(Cdor::new(p3m).is_ok());
    assert!(Jibar::new(p3m).is_ok());
    assert!(Mosprime::new(p3m).is_ok());
    assert!(Nibor::new(p3m).is_ok());
    assert!(Pribor::new(p3m).is_ok());
    assert!(Robor::new(p3m).is_ok());
    assert!(Shibor::new(p3m).is_ok());
    assert!(THBFIX::new(p3m).is_ok());
    assert!(Tibor::new(p3m).is_ok());
    assert!(TRLibor::new(p3m).is_ok());
    assert!(Wibor::new(p3m).is_ok());
    assert!(Zibor::new(p3m).is_ok());

    // Swap indexes
    assert_eq!(
        GbpLiborSwapIsdaFix::new(p5y).unwrap().currency(),
        &GBPCurrency::new()
    );
    assert!(ChfLiborSwapIsdaFix::new(p5y).is_ok());
    assert!(EuriborSwapIsdaFixA::new(p5y).is_ok());
    assert!(EuriborSwapIsdaFixB::new(p5y).is_ok());
    assert!(EuriborSwapIfrFix::new(p5y).is_ok());
    assert!(EurLiborSwapIsdaFixA::new(p5y).is_ok());
    assert!(EurLiborSwapIsdaFixB::new(p5y).is_ok());
    assert!(EurLiborSwapIfrFix::new(p5y).is_ok());
    assert!(JpyLiborSwapIsdaFixAm::new(p5y).is_ok());
    assert!(JpyLiborSwapIsdaFixPm::new(p5y).is_ok());
    assert!(UsdLiborSwapIsdaFixAm::new(p5y).is_ok());
    assert!(UsdLiborSwapIsdaFixPm::new(p5y).is_ok());
}
