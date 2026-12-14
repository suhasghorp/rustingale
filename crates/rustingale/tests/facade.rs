//! Smoke tests for the top-level `rustingale` facade crate.

use rustingale::termstructures::volatility::capfloor_optionlet::CapFloorTermVolatilityStructure;
use rustingale::time::calendars::Target;
use rustingale::time::daycounters::Actual365Fixed;
use rustingale::{
    BlackVarianceCurve, BlackVolTermStructure, BlackVolTimeExtrapolation, BusinessDayConvention,
    CashFlows, Compounding, ConstantCapFloorTermVol, ConstantSwaptionVolatility, Currency, Date,
    DateGenerationRule, DayCounter, DefaultProbabilityTermStructure, EURCurrency, EquityIndex,
    Euribor6M, ExchangeRate, ExchangeRateManager, ExchangeRateType, FixedRateLeg, FlatForward,
    FlatHazardRate, ForwardCurve, Frequency, ImpliedTermStructure, Index, InterestRateIndex,
    IntervalPrice, MakeSchedule, Money, Month, OptionType, Period, Position, Quote, Rounding,
    SabrSmileSection, SimpleQuote, SmileSection, SwaptionVolatilityStructure, TimeUnit,
    USDCurrency, VolatilityType, YieldTermStructure, close, close_enough,
};
use std::sync::Arc;

#[test]
fn test_facade_reexports_and_enums() {
    assert_eq!(Compounding::Continuous.to_string(), "Continuous");
    assert_eq!(Position::Long.sign(), 1.0);
    assert_eq!(Position::Short.sign(), -1.0);
    assert_eq!(OptionType::Call.sign(), 1.0);
    assert_eq!(OptionType::Put.sign(), -1.0);
    assert!(close(1.0, 1.0 + 1e-15));
    assert!(close_enough(1.0, 1.0 + 1e-15));
    assert_eq!(Rounding::closest(2).round(1.23456), 1.23);

    let q = SimpleQuote::new(0.05);
    assert!(q.is_valid());
    let bar = IntervalPrice::new(100.0, 101.0, 102.0, 99.0);
    assert_eq!(bar.high(), Some(102.0));
}

#[test]
fn test_facade_phase3_workflow() {
    let eur: Currency = EURCurrency::currency();
    let usd: Currency = USDCurrency::currency();
    let fx = ExchangeRate::new(eur.clone(), usd.clone(), 1.10).unwrap();
    let mut mgr = ExchangeRateManager::new();
    let eval_date = Date::new(15, Month::January, 2025).unwrap();
    mgr.add(fx).unwrap();
    let rate = mgr
        .lookup(eur.clone(), usd, Some(eval_date), ExchangeRateType::Derived)
        .unwrap();
    let converted = rate.exchange(&Money::new(eur.clone(), 100.0)).unwrap();
    assert!(close_enough(converted.value(), 110.0));

    let dc: DayCounter = Actual365Fixed::new().into();
    let curve: Arc<dyn YieldTermStructure> =
        Arc::new(FlatForward::continuous(eval_date, 0.04, dc.clone()).unwrap());
    let index = Euribor6M::with_forwarding(Some(Arc::clone(&curve)));
    assert_eq!(index.tenor(), Period::new(6, TimeUnit::Months));

    let cal = Target::new().into();
    let eq = EquityIndex::with_curves(
        "EUROSTOXX50",
        cal,
        eur,
        Some(Arc::clone(&curve)),
        None,
        None,
    );
    assert_eq!(eq.name(), "EUROSTOXX50");

    let maturity = Date::new(15, Month::January, 2026).unwrap();
    let schedule = MakeSchedule::new()
        .from(eval_date)
        .to(maturity)
        .with_tenor(Period::new(6, TimeUnit::Months))
        .with_calendar(Target::new())
        .with_convention(BusinessDayConvention::ModifiedFollowing)
        .with_rule(DateGenerationRule::Forward)
        .build()
        .unwrap();
    let leg = FixedRateLeg::new(schedule)
        .with_notionals(vec![1_000.0])
        .with_coupon_rates(&[0.04], dc, Compounding::Simple, Frequency::Semiannual)
        .unwrap()
        .build()
        .unwrap();
    let npv = CashFlows::npv(&leg, curve.as_ref(), false, None, None, eval_date).unwrap();
    assert!(npv > 35.0 && npv < 45.0);
}

#[test]
fn test_facade_phase4_termstructures() {
    let ref_date = Date::new(15, Month::January, 2025).unwrap();
    let d1 = Date::new(15, Month::July, 2025).unwrap();
    let d2 = Date::new(15, Month::January, 2026).unwrap();
    let dc: DayCounter = Actual365Fixed::new().into();

    let fwd_curve: Arc<dyn YieldTermStructure> = Arc::new(
        ForwardCurve::new(vec![ref_date, d1, d2], vec![0.03, 0.03, 0.04], dc.clone()).unwrap(),
    );
    let implied = ImpliedTermStructure::new(Arc::clone(&fwd_curve), d1);
    assert!(implied.discount(d2, false).unwrap() < 1.0);

    let hazard = FlatHazardRate::new(ref_date, 0.02, dc.clone());
    assert!(hazard.survival_probability(d2, false).unwrap() < 1.0);

    let bvc = BlackVarianceCurve::new(
        ref_date,
        &[d1, d2],
        &[0.20, 0.22],
        dc.clone(),
        true,
        BlackVolTimeExtrapolation::FlatVolatility,
    )
    .unwrap();
    assert!(bvc.black_vol(d1, 100.0, false).unwrap() > 0.15);

    let sabr = SabrSmileSection::from_time(
        1.0,
        0.04,
        &[0.02, 0.5, 0.3, -0.2],
        0.0,
        VolatilityType::ShiftedLognormal,
    )
    .unwrap();
    assert!(sabr.volatility(0.04).unwrap() > 0.0);

    let swaption_vol = ConstantSwaptionVolatility::new(
        ref_date,
        Target::new().into(),
        BusinessDayConvention::ModifiedFollowing,
        0.25,
        dc.clone(),
        VolatilityType::ShiftedLognormal,
        0.0,
    );
    assert!(close_enough(
        swaption_vol
            .volatility_time(1.0, Period::new(5, TimeUnit::Years), 0.04, false)
            .unwrap(),
        0.25
    ));

    let cap_vol = ConstantCapFloorTermVol::new(
        ref_date,
        Target::new().into(),
        BusinessDayConvention::ModifiedFollowing,
        0.18,
        dc,
    );
    assert!(close_enough(
        cap_vol.volatility(d2, 0.04, false).unwrap(),
        0.18
    ));
}

#[test]
fn test_facade_exports_models_and_methods() {
    use rustingale::methods::lattices::CoxRossRubinstein;
    use rustingale::models::HullWhite;

    fn reachable<T: Send + Sync>() {}
    reachable::<HullWhite>();
    reachable::<CoxRossRubinstein>();
}

#[test]
fn test_interest_rate_prints_like_cpp() {
    let rate = rustingale::InterestRate::new(
        0.05,
        DayCounter::new(Actual365Fixed::new()),
        Compounding::Simple,
        Frequency::Annual,
    )
    .unwrap();
    assert_eq!(
        rate.to_string(),
        "5.000000 % Actual/365 (Fixed) simple compounding"
    );
}
