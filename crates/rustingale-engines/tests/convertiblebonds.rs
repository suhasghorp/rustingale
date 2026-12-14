//! Port of QuantLib `test-suite/convertiblebonds.cpp`.
//!
//! C++ prices at today's date; the fixture uses a fixed evaluation date,
//! 8 December 2026, passed to the engines and bonds. C++ relinks the credit
//! spread to zero in `testOption`; here the engine is built on a zero
//! spread.

use std::sync::Arc;

use rustingale_cashflows::{
    BlackIborCouponPricer, CashFlow, Dividend, FixedDividend, FloatingRateCouponPricer,
    SimpleCashFlow, set_coupon_pricer,
};
use rustingale_core::{OptionType, PlainVanillaPayoff, Quote, Rate, Real, Result, SimpleQuote};
use rustingale_engines::{
    BinomialConvertibleEngine, BinomialTreeType, BinomialVanillaEngine, DiscountingBondEngine,
    DiscretizedConvertible, TsiveriotisFernandesLattice,
};
use rustingale_indexes::ibor::Euribor1Y;
use rustingale_instruments::{
    BondPrice, Callability, CallabilityType, ConvertibleBond, ConvertibleBondArguments,
    ConvertibleBondTerms, FixedRateBond, FixedRateBondTerms, FloatingRateBond,
    FloatingRateBondTerms, PricingEngine, VanillaOption, ZeroCouponBond,
};
use rustingale_models::processes::{BlackProcess, GeneralizedBlackScholesProcess};
use rustingale_termstructures::volatility::BlackConstantVol;
use rustingale_termstructures::yields::{
    BondPriceType, FlatForward, ForwardCurve, ForwardSpreadedTermStructure, YieldTermStructure,
};
use rustingale_time::calendars::{NullCalendar, Target, UnitedStates, UnitedStatesMarket};
use rustingale_time::daycounters::{Actual360, Thirty360, Thirty360Convention};
use rustingale_time::{
    BusinessDayConvention, Calendar, Date, DateGenerationRule, DayCounter, Exercise, Frequency,
    MakeSchedule, Month, Period, Schedule, TimeUnit,
};

/// C++'s `CommonVars`.
struct CommonVars {
    today: Date,
    issue_date: Date,
    maturity_date: Date,
    calendar: Calendar,
    day_counter: DayCounter,
    settlement_days: u32,
    fixing_days: u32,
    risk_free: Arc<dyn YieldTermStructure>,
    process: Arc<GeneralizedBlackScholesProcess>,
    redemption: Real,
    conversion_ratio: Real,
}

impl CommonVars {
    fn new(today: Date) -> Result<Self> {
        let calendar = Calendar::new(Target::new());
        let following = BusinessDayConvention::Following;
        let day_counter = DayCounter::new(Actual360::new());
        let issue = calendar.advance(today, 2, TimeUnit::Days, following, false)?;
        let maturity_date = calendar.advance(issue, 10, TimeUnit::Years, following, false)?;
        // reset to avoid inconsistencies as the schedule is backwards
        let issue_date = calendar.advance(maturity_date, -10, TimeUnit::Years, following, false)?;
        let fixing_days = calendar.business_days_between(today, issue_date, true, false);
        let flat = |rate| -> Result<Arc<dyn YieldTermStructure>> {
            Ok(Arc::new(FlatForward::continuous(
                today,
                rate,
                day_counter.clone(),
            )?))
        };
        let risk_free = flat(0.05)?;
        let process = Arc::new(GeneralizedBlackScholesProcess::with_constant_vol(
            Arc::new(SimpleQuote::new(50.0)),
            flat(0.02)?,
            Arc::clone(&risk_free),
            Arc::new(BlackConstantVol::new(
                today,
                calendar.clone(),
                0.15,
                day_counter.clone(),
            )),
        )?);
        let redemption = 100.0;
        Ok(Self {
            today,
            issue_date,
            maturity_date,
            calendar,
            day_counter,
            settlement_days: 3,
            fixing_days: u32::try_from(fixing_days).expect("a few days"),
            risk_free,
            process,
            redemption,
            conversion_ratio: redemption / 50.0,
        })
    }

    fn engine(&self, steps: usize, credit_spread: Real) -> Result<BinomialConvertibleEngine> {
        BinomialConvertibleEngine::new(
            Arc::clone(&self.process),
            BinomialTreeType::CoxRossRubinstein,
            steps,
            Arc::new(SimpleQuote::new(credit_spread)),
            self.today,
        )
    }

    fn schedule(&self, frequency: Frequency) -> Result<Schedule> {
        MakeSchedule::new()
            .from(self.issue_date)
            .to(self.maturity_date)
            .with_frequency(frequency)?
            .with_calendar(self.calendar.clone())
            .backwards()
            .build()
    }

    fn terms(&self, exercise: Exercise, schedule: Schedule) -> ConvertibleBondTerms {
        ConvertibleBondTerms {
            redemption: self.redemption,
            ..ConvertibleBondTerms::new(
                exercise,
                self.conversion_ratio,
                Vec::new(),
                self.issue_date,
                self.settlement_days,
                schedule,
            )
        }
    }
}

fn fixture_date() -> Date {
    Date::new(8, Month::December, 2026).unwrap()
}

#[track_caller]
fn check(what: &str, calculated: Real, expected: Real, tolerance: Real) {
    let error = (calculated - expected).abs();
    assert!(
        error <= tolerance,
        "failed to reproduce {what}: calculated {calculated}, expected {expected}, error {error}"
    );
}

/// When deeply out of the money, a convertible is worth its plain bond.
#[test]
#[expect(clippy::too_many_lines, reason = "C++'s three bond kinds in one case")]
fn bond() -> Result<()> {
    let mut vars = CommonVars::new(fixture_date())?;
    vars.conversion_ratio = 1.0e-16;
    let today = vars.today;
    let exercises = [
        Exercise::european(vars.maturity_date),
        Exercise::american(vars.issue_date, vars.maturity_date, false)?,
    ];
    let engine = vars.engine(1001, 0.005)?;
    let discount_curve: Arc<dyn YieldTermStructure> = Arc::new(ForwardSpreadedTermStructure::new(
        Arc::clone(&vars.risk_free),
        Arc::new(SimpleQuote::new(0.005)),
    ));
    let bond_engine = DiscountingBondEngine::new(Arc::clone(&discount_curve), today);

    // zero-coupon
    let schedule = vars.schedule(Frequency::Once)?;
    let zero = ZeroCouponBond::new(
        vars.settlement_days,
        vars.calendar.clone(),
        100.0,
        vars.maturity_date,
        BusinessDayConvention::Following,
        vars.redemption,
        Some(vars.issue_date),
    )?;
    let expected = bond_engine.calculate(&zero)?.settlement_value;
    for exercise in &exercises {
        let convertible =
            ConvertibleBond::zero_coupon(vars.terms(exercise.clone(), schedule.clone()))?;
        check(
            "zero-coupon bond price",
            engine.calculate(&convertible)?.value,
            expected,
            1.0e-2,
        );
    }

    // coupon
    let coupons: Vec<Rate> = vec![0.05];
    let schedule = vars.schedule(Frequency::Annual)?;
    let mut fixed_terms = FixedRateBondTerms::new(
        vars.settlement_days,
        100.0,
        schedule.clone(),
        coupons.clone(),
        vars.day_counter.clone(),
    );
    fixed_terms.redemption = vars.redemption;
    fixed_terms.issue_date = Some(vars.issue_date);
    let fixed = FixedRateBond::new(fixed_terms)?;
    let expected = bond_engine.calculate(&fixed)?.settlement_value;
    for exercise in &exercises {
        let convertible = ConvertibleBond::fixed_coupon(
            vars.terms(exercise.clone(), schedule.clone()),
            &coupons,
            vars.day_counter.clone(),
            None,
        )?;
        check(
            "fixed-coupon bond price",
            engine.calculate(&convertible)?.value,
            expected,
            2.0e-2,
        );
    }

    // floating-rate
    let index = Arc::new(Euribor1Y::with_forwarding(Some(Arc::clone(&discount_curve))).into_ibor());
    let pricer: Arc<dyn FloatingRateCouponPricer> = Arc::new(BlackIborCouponPricer::new(None));
    let float_schedule = Schedule::new(
        vars.issue_date,
        vars.maturity_date,
        Period::from_frequency(Frequency::Annual)?,
        vars.calendar.clone(),
        BusinessDayConvention::Following,
        BusinessDayConvention::Following,
        DateGenerationRule::Backward,
        false,
        None,
        None,
    )?;
    let mut floating_terms = FloatingRateBondTerms::new(
        vars.settlement_days,
        100.0,
        float_schedule,
        Arc::clone(&index),
        vars.day_counter.clone(),
    );
    floating_terms.fixing_days = Some(vars.fixing_days);
    floating_terms.gearings = vec![1.0];
    floating_terms.spreads = Vec::new();
    floating_terms.redemption = vars.redemption;
    floating_terms.issue_date = Some(vars.issue_date);
    let floating = FloatingRateBond::new(floating_terms)?;
    set_coupon_pricer(floating.bond().cashflows(), Arc::clone(&pricer))?;
    let expected = bond_engine.calculate(&floating)?.settlement_value;
    for exercise in &exercises {
        let convertible = ConvertibleBond::floating_rate(
            vars.terms(exercise.clone(), schedule.clone()),
            Arc::clone(&index),
            vars.fixing_days,
            Vec::new(),
            vars.day_counter.clone(),
            None,
        )?;
        check(
            "floating-rate bond price",
            engine.calculate(&convertible)?.value,
            expected,
            2.0e-2,
        );
    }
    Ok(())
}

/// A zero-coupon convertible with no credit spread is a bond plus a call
/// on the conversion ratio's shares.
#[test]
fn option() -> Result<()> {
    let mut vars = CommonVars::new(fixture_date())?;
    vars.settlement_days = 0;
    let exercise = Exercise::european(vars.maturity_date);
    let steps = 2001;
    let engine = vars.engine(steps, 0.0)?;
    let vanilla_engine = BinomialVanillaEngine::new(
        Arc::clone(&vars.process),
        BinomialTreeType::CoxRossRubinstein,
        steps,
    )?;
    let conversion_strike = vars.redemption / vars.conversion_ratio;
    let schedule = vars.schedule(Frequency::Once)?;
    let zero = ConvertibleBond::zero_coupon(vars.terms(exercise, schedule))?;
    let option = VanillaOption::european(
        PlainVanillaPayoff::new(OptionType::Call, conversion_strike),
        vars.maturity_date,
    );
    let expected = vars.redemption * vars.risk_free.discount(vars.maturity_date, false)?
        + vars.conversion_ratio * vanilla_engine.calculate(&option)?.value;
    check(
        "plain-option price",
        engine.calculate(&zero)?.value,
        expected,
        5.0e-2,
    );
    Ok(())
}

#[test]
fn dividends_spanning_settlement_date() -> Result<()> {
    let vars = CommonVars::new(Date::new(15, Month::January, 2024)?)?;
    let following = BusinessDayConvention::Following;
    let settlement_date = vars.calendar.advance(
        vars.today,
        i32::try_from(vars.settlement_days).unwrap(),
        TimeUnit::Days,
        following,
        false,
    )?;
    let arguments = ConvertibleBondArguments {
        exercise: Exercise::european(vars.maturity_date),
        conversion_ratio: vars.conversion_ratio,
        callabilities: Vec::new(),
        cashflows: vec![
            Arc::new(SimpleCashFlow::new(vars.redemption, vars.maturity_date)?)
                as Arc<dyn CashFlow>,
        ],
        issue_date: vars.issue_date,
        settlement_date,
        settlement_days: vars.settlement_days,
        redemption: vars.redemption,
    };
    let before_settlement =
        vars.calendar
            .advance(vars.today, 1, TimeUnit::Days, following, false)?;
    let after_settlement =
        vars.calendar
            .advance(settlement_date, 1, TimeUnit::Years, following, false)?;
    let future_amount = 10.0;
    let dividends: Vec<Arc<dyn Dividend>> = vec![
        Arc::new(FixedDividend::new(1.0, before_settlement)),
        Arc::new(FixedDividend::new(future_amount, after_settlement)),
    ];
    let convertible = DiscretizedConvertible::new(
        arguments,
        Arc::clone(&vars.process),
        &dividends,
        Arc::new(SimpleQuote::new(0.005)) as Arc<dyn Quote>,
        None,
        vars.today,
    )?;
    let expected = future_amount * vars.risk_free.discount(after_settlement, false)?;
    assert_eq!(convertible.dividend_values().len(), 1);
    check(
        "dividend value",
        convertible.dividend_values()[0],
        expected,
        expected * 1.0e-14,
    );
    Ok(())
}

/// A known regression: an infinite value must be an error.
#[test]
fn regression() -> Result<()> {
    use Month::{December, February, January, June, March};

    let today = Date::new(23, Month::December, 2008)?;
    let tomorrow = today + 1;
    let date = |d, m, y| Date::new(d, m, y).unwrap();
    let points = [
        (date(29, December, 2008), 0.002_599_934_280_0),
        (date(5, January, 2009), 0.002_599_934_280_0),
        (date(29, January, 2009), 0.005_312_327_550_0),
        (date(27, February, 2009), 0.019_704_959_872_1),
        (date(30, March, 2009), 0.022_052_484_529_6),
        (date(29, June, 2009), 0.021_707_639_564_3),
        (date(29, December, 2009), 0.023_034_962_747_8),
        (date(29, December, 2010), 0.008_763_164_747_6),
        (date(29, December, 2011), 0.021_908_429_949_9),
        (date(31, December, 2012), 0.024_479_876_621_9),
        (date(30, December, 2013), 0.026_788_549_845_6),
        (date(29, December, 2014), 0.026_692_286_756_2),
        (date(29, December, 2015), 0.027_105_212_638_6),
        (date(29, December, 2016), 0.026_882_989_164_8),
        (date(29, December, 2017), 0.026_459_474_449_8),
        (date(31, December, 2018), 0.027_345_036_742_4),
        (date(30, December, 2019), 0.029_485_261_474_9),
        (date(29, December, 2020), 0.028_555_611_971_9),
        (date(29, December, 2021), 0.030_555_776_465_9),
        (date(29, December, 2022), 0.029_224_473_842_2),
        (date(29, December, 2023), 0.026_391_700_419_4),
        (date(29, December, 2028), 0.023_962_697_024_3),
        (date(29, December, 2033), 0.021_641_710_809_0),
        (date(29, December, 2038), 0.022_834_383_842_2),
        (date(31, December, 2199), 0.022_834_383_842_2),
    ];
    let (dates, forwards) = points.into_iter().unzip();
    let r: Arc<dyn YieldTermStructure> = Arc::new(ForwardCurve::new(
        dates,
        forwards,
        DayCounter::new(Actual360::new()),
    )?);
    let bond_basis = DayCounter::new(Thirty360::new(Thirty360Convention::BondBasis));
    let sigma = Arc::new(BlackConstantVol::new(
        tomorrow,
        Calendar::new(NullCalendar::new()),
        21.685_235_548_092_248,
        bond_basis.clone(),
    ));
    let process = BlackProcess::with_constant_vol(
        Arc::new(SimpleQuote::new(2.908_438_281_879_744_3)),
        r,
        sigma,
    )?
    .into_inner();

    let issue_date = date(23, Month::July, 2008);
    let maturity_date = date(1, Month::August, 2013);
    let schedule = MakeSchedule::new()
        .from(issue_date)
        .to(maturity_date)
        .with_tenor(Period::new(6, TimeUnit::Months))
        .with_calendar(Calendar::new(UnitedStates::new(
            UnitedStatesMarket::GovernmentBond,
        )))
        .with_convention(BusinessDayConvention::Unadjusted)
        .build()?;
    let coupons = vec![0.05; schedule.len() - 1];
    let bond = ConvertibleBond::fixed_coupon(
        ConvertibleBondTerms::new(
            Exercise::european(maturity_date),
            100.0 / 20.3175,
            Vec::new(),
            issue_date,
            3,
            schedule,
        ),
        &coupons,
        bond_basis,
        None,
    )?;
    let engine = BinomialConvertibleEngine::new(
        Arc::new(process),
        BinomialTreeType::CoxRossRubinstein,
        600,
        Arc::new(SimpleQuote::new(0.114_987_006_780_128_74)),
        tomorrow,
    )?;
    let result = engine.calculate(&bond);
    assert!(
        result.is_err(),
        "INF result was not detected: {result:?} returned"
    );
    Ok(())
}

// Rust-only tests.

fn fixed_convertible(
    vars: &CommonVars,
    exercise: Exercise,
    callability: Vec<Callability>,
) -> Result<ConvertibleBond> {
    let mut terms = vars.terms(exercise, vars.schedule(Frequency::Annual)?);
    terms.callability = callability;
    ConvertibleBond::fixed_coupon(terms, &[0.05], vars.day_counter.clone(), None)
}

fn value(engine: &BinomialConvertibleEngine, bond: &ConvertibleBond) -> Result<Real> {
    Ok(engine.calculate(bond)?.value)
}

fn american(vars: &CommonVars) -> Result<Exercise> {
    Exercise::american(vars.issue_date, vars.maturity_date, false)
}

fn error_message<T: std::fmt::Debug>(result: Result<T>) -> String {
    result.expect_err("expected an error").to_string()
}

/// Calls cap the value, puts floor it; a soft call only binds above its
/// trigger; a clean call price is made dirty with the accrued amount.
#[test]
fn callability() -> Result<()> {
    let vars = CommonVars::new(fixture_date())?;
    let engine = vars.engine(401, 0.005)?;
    let call_date = vars.calendar.advance(
        vars.issue_date,
        30,
        TimeUnit::Months,
        BusinessDayConvention::Following,
        false,
    )?;
    let plain = value(
        &engine,
        &fixed_convertible(&vars, american(&vars)?, Vec::new())?,
    )?;
    let with = |c: Callability, exercise: Exercise| -> Result<Real> {
        value(&engine, &fixed_convertible(&vars, exercise, vec![c])?)
    };

    let call = Callability::new(BondPrice::dirty(101.0), CallabilityType::Call, call_date);
    let called = with(call, american(&vars)?)?;
    assert!(called < plain - 0.1, "{called} vs {plain}");
    let put = Callability::new(BondPrice::dirty(140.0), CallabilityType::Put, call_date);
    let put_value = with(put, american(&vars)?)?;
    assert!(put_value > plain + 0.1, "{put_value} vs {plain}");

    // a soft call never triggered changes nothing; one always triggered
    // binds like a call that may convert
    let never = Callability::soft(BondPrice::dirty(101.0), call_date, 1.0e6);
    assert_eq!(with(never, american(&vars)?)?, plain);
    let always = Callability::soft(BondPrice::dirty(101.0), call_date, 0.0);
    assert_eq!(with(always, american(&vars)?)?, called);
    assert_eq!(always.trigger(), Some(0.0));
    assert_eq!(always.callability_type(), CallabilityType::Call);
    assert_eq!(call.trigger(), None);

    // when conversion is not possible on the call date, the call pays its
    // price only
    let european = Exercise::european(vars.maturity_date);
    let soft_european = with(always, european.clone())?;
    let hard_european = with(call, european.clone())?;
    assert!(
        soft_european > hard_european + 0.1,
        "{soft_european} vs {hard_european}"
    );
    assert!(hard_european < value(&engine, &fixed_convertible(&vars, european, Vec::new())?)?);

    // clean and dirty prices
    let bond = fixed_convertible(&vars, american(&vars)?, Vec::new())?;
    let accrued = bond.bond().accrued_amount(Some(call_date), vars.today)?;
    assert!(accrued > 0.1);
    let clean = Callability::new(
        BondPrice::clean(101.0 - accrued),
        CallabilityType::Call,
        call_date,
    );
    assert!((with(clean, american(&vars)?)? - called).abs() < 1e-9);
    let arguments =
        fixed_convertible(&vars, american(&vars)?, vec![clean])?.arguments(vars.today)?;
    assert!((arguments.callabilities[0].price().amount - 101.0).abs() < 1e-12);
    assert_eq!(
        arguments.callabilities[0].price().price_type,
        BondPriceType::Dirty
    );
    Ok(())
}

#[test]
fn arguments_and_errors() -> Result<()> {
    let vars = CommonVars::new(fixture_date())?;
    let settlement = vars.calendar.advance(
        vars.today,
        3,
        TimeUnit::Days,
        BusinessDayConvention::Following,
        false,
    )?;
    let price = BondPrice::dirty(100.0);
    let calls = vec![
        Callability::new(price, CallabilityType::Call, settlement),
        Callability::new(price, CallabilityType::Put, settlement + 1),
    ];
    let bond = fixed_convertible(&vars, american(&vars)?, calls)?;
    let arguments = bond.arguments(vars.today)?;
    assert_eq!(arguments.settlement_date, settlement);
    // the call on the settlement date has occurred
    assert_eq!(arguments.callabilities.len(), 1);
    assert_eq!(arguments.callabilities[0].date(), settlement + 1);
    assert_eq!(arguments.redemption, 100.0);
    assert_eq!(arguments.issue_date, vars.issue_date);
    assert_eq!(arguments.settlement_days, 3);
    assert_eq!(arguments.cashflows.len(), 11);
    assert_eq!(bond.conversion_ratio(), vars.conversion_ratio);
    assert_eq!(bond.callability().len(), 2);
    assert_eq!(bond.redemption(), 100.0);
    assert_eq!(bond.exercise().dates().len(), 2);
    assert!(format!("{arguments:?}").contains("settlement_days: 3"));

    let late = Callability::new(price, CallabilityType::Call, vars.maturity_date + 1);
    assert!(
        error_message(fixed_convertible(&vars, american(&vars)?, vec![late]))
            .contains("later than maturity")
    );
    let on_maturity = Callability::new(price, CallabilityType::Call, vars.maturity_date);
    assert!(fixed_convertible(&vars, american(&vars)?, vec![on_maturity]).is_ok());
    let mut terms = vars.terms(american(&vars)?, vars.schedule(Frequency::Once)?);
    terms.conversion_ratio = 0.0;
    assert!(
        error_message(ConvertibleBond::zero_coupon(terms.clone()))
            .contains("positive conversion ratio required: 0 not allowed")
    );
    terms.conversion_ratio = 1.0;
    terms.redemption = -1.0;
    assert!(
        error_message(ConvertibleBond::zero_coupon(terms.clone()))
            .contains("positive redemption required: -1 not allowed")
    );
    terms.redemption = 0.0;
    assert!(ConvertibleBond::zero_coupon(terms).is_ok());

    assert!(
        error_message(vars.engine(0, 0.0)).contains("timeSteps must be positive, 0 not allowed")
    );
    let mut fixed = vars.terms(american(&vars)?, vars.schedule(Frequency::Annual)?);
    fixed.redemption = 105.0;
    let fixed = ConvertibleBond::fixed_coupon(fixed, &[0.05], vars.day_counter.clone(), None)?;
    assert_eq!(fixed.bond().redemptions()[0].amount(vars.today)?, 105.0);
    let no_calendar = rustingale_instruments::ExCoupon::new(Period::new(5, TimeUnit::Days));
    assert!(
        ConvertibleBond::fixed_coupon(
            vars.terms(american(&vars)?, vars.schedule(Frequency::Annual)?),
            &[0.05],
            vars.day_counter.clone(),
            Some(no_calendar),
        )
        .is_err()
    );
    Ok(())
}

/// Dividends lower the stock and so the conversion value; an expired bond
/// is worth nothing; the value is as of the settlement date.
#[test]
fn engine_dividends_and_dates() -> Result<()> {
    let vars = CommonVars::new(fixture_date())?;
    let engine = vars.engine(401, 0.005)?;
    let bond = fixed_convertible(&vars, american(&vars)?, Vec::new())?;
    let results = engine.calculate(&bond)?;
    assert_eq!(results.settlement_value, results.value);
    assert_eq!(
        results.valuation_date,
        bond.arguments(vars.today)?.settlement_date
    );
    let plain = results.value;

    let dividend_date = vars.today + Period::new(2, TimeUnit::Years);
    let fixed: Vec<Arc<dyn Dividend>> = vec![Arc::new(FixedDividend::new(5.0, dividend_date))];
    let with_fixed = vars.engine(401, 0.005)?.with_dividends(fixed);
    assert_eq!(with_fixed.dividends().len(), 1);
    assert_eq!(with_fixed.credit_spread().value()?, 0.005);
    let dividend_value = value(&with_fixed, &bond)?;
    assert!(dividend_value < plain - 0.1, "{dividend_value} vs {plain}");
    // a past dividend is ignored
    let past: Vec<Arc<dyn Dividend>> = vec![Arc::new(FixedDividend::new(
        5.0,
        vars.today - Period::new(1, TimeUnit::Days),
    ))];
    assert_eq!(
        value(&vars.engine(401, 0.005)?.with_dividends(past), &bond)?,
        plain
    );
    let fractional: Vec<Arc<dyn Dividend>> = vec![Arc::new(
        rustingale_cashflows::FractionalDividend::with_nominal(0.1, 50.0, dividend_date),
    )];
    let fractional_value = value(&vars.engine(401, 0.005)?.with_dividends(fractional), &bond)?;
    assert!(fractional_value < plain - 0.1 && (fractional_value - dividend_value).abs() > 1e-6);
    let too_much: Vec<Arc<dyn Dividend>> = vec![Arc::new(FixedDividend::new(60.0, dividend_date))];
    assert!(
        error_message(
            vars.engine(401, 0.005)?
                .with_dividends(too_much)
                .calculate(&bond)
        )
        .contains("negative value after subtracting dividends")
    );

    let bermudan = Exercise::bermudan(
        vec![
            vars.today + Period::new(3, TimeUnit::Years),
            vars.maturity_date,
        ],
        false,
    )?;
    let european = value(
        &engine,
        &fixed_convertible(&vars, Exercise::european(vars.maturity_date), Vec::new())?,
    )?;
    let bermudan = value(&engine, &fixed_convertible(&vars, bermudan, Vec::new())?)?;
    assert!(
        european < bermudan && bermudan < plain,
        "{european} {bermudan} {plain}"
    );

    let after = vars.maturity_date + Period::new(1, TimeUnit::Days);
    let expired = BinomialConvertibleEngine::new(
        Arc::clone(&vars.process),
        BinomialTreeType::CoxRossRubinstein,
        10,
        Arc::new(SimpleQuote::new(0.0)),
        after,
    )?
    .calculate(&bond)?;
    assert_eq!((expired.value, expired.settlement_value), (0.0, 0.0));

    let zero_stock = Arc::new(GeneralizedBlackScholesProcess::with_constant_vol(
        Arc::new(SimpleQuote::new(0.0)),
        Arc::clone(vars.process.dividend_yield()),
        Arc::clone(&vars.risk_free),
        Arc::new(BlackConstantVol::new(
            vars.today,
            vars.calendar.clone(),
            0.15,
            vars.day_counter.clone(),
        )),
    )?);
    let engine = BinomialConvertibleEngine::new(
        zero_stock,
        BinomialTreeType::CoxRossRubinstein,
        10,
        Arc::new(SimpleQuote::new(0.0)),
        vars.today,
    )?;
    assert!(error_message(engine.calculate(&bond)).contains("negative or null underlying"));
    // the other trees run too
    let jr = BinomialConvertibleEngine::new(
        Arc::clone(&vars.process),
        BinomialTreeType::JarrowRudd,
        401,
        Arc::new(SimpleQuote::new(0.005)),
        vars.today,
    )?;
    assert!((value(&jr, &bond)? - plain).abs() < 0.05);
    Ok(())
}

/// The lattice on its own: values rolled back part of the way and then
/// brought to time 0 through the state prices match a full rollback when
/// nothing happens in between.
#[test]
fn lattice_rollback() -> Result<()> {
    use rustingale_methods::lattices::CoxRossRubinstein;
    use rustingale_methods::stochastic_process::StochasticProcess1D;

    let mut vars = CommonVars::new(fixture_date())?;
    vars.conversion_ratio = 1.0e-16;
    let bond = ConvertibleBond::zero_coupon(vars.terms(
        Exercise::european(vars.maturity_date),
        vars.schedule(Frequency::Once)?,
    ))?;
    let arguments = bond.arguments(vars.today)?;
    let steps = 100;
    let maturity = vars
        .day_counter
        .year_fraction(arguments.settlement_date, vars.maturity_date);
    let grid = rustingale_time::TimeGrid::new(maturity, steps)?;
    let credit = Arc::new(SimpleQuote::new(0.0)) as Arc<dyn Quote>;
    let convertible = DiscretizedConvertible::new(
        arguments,
        Arc::clone(&vars.process),
        &[],
        credit,
        Some(&grid),
        vars.today,
    )?;
    assert_eq!(
        convertible.mandatory_times(),
        vec![grid.closest_time(maturity)]
    );
    let r = 0.05;
    let tree = CoxRossRubinstein::new(
        vars.process.as_ref() as &dyn StochasticProcess1D,
        maturity,
        steps,
        100.0,
    )?;
    let lattice = TsiveriotisFernandesLattice::new(tree, r, maturity, steps, 0.0)?;
    assert_eq!(lattice.credit_spread(), 0.0);

    let mut full = convertible.clone();
    lattice.initialize(&mut full, maturity)?;
    assert_eq!(full.values().len(), steps + 1);
    assert!(
        full.spread_adjusted_rate()
            .iter()
            .all(|&x| (x - r).abs() < 1e-12)
    );
    lattice.rollback(&mut full, 0.0)?;
    assert_eq!(full.time(), 0.0);
    assert_eq!(full.values().len(), 1);
    let whole = lattice.present_value(&full)?;

    let mut part = convertible;
    lattice.initialize(&mut part, maturity)?;
    lattice.partial_rollback(&mut part, grid[40])?;
    assert_eq!(part.values().len(), 41);
    assert!(part.conversion_probability().iter().all(|&p| p == 0.0));
    let through_states = lattice.present_value(&part)?;
    // the lattice discounts at exp(-r dt) where the convertible uses
    // 1 / (1 + r dt)
    assert!(
        (through_states - whole).abs() < 1e-3 * whole,
        "{through_states} vs {whole}"
    );
    assert!(
        error_message(lattice.partial_rollback(&mut part, grid[50]))
            .contains("cannot roll the asset back")
    );
    lattice.partial_rollback(&mut part, grid[40])?;
    assert_eq!(part.values().len(), 41);
    Ok(())
}

/// A four-step tree rolled back by hand: conversion (with the tie at the
/// money on maturity), calls and soft calls (with a trigger tie), puts, a
/// dividend added back to the stock prices, the blended discounting, and
/// every column's values, also before the last adjustment of a partial
/// rollback.
#[test]
#[expect(
    clippy::too_many_lines,
    reason = "an independent rollback, step by step"
)]
fn hand_rolled_tree() -> Result<()> {
    use rustingale_methods::lattices::{CoxRossRubinstein, Tree};
    use rustingale_methods::stochastic_process::StochasticProcess1D;

    struct Scenario {
        ratio: Real,
        callability: Callability,
        dividend: Option<Real>,
        american: bool,
    }

    let vars = CommonVars::new(fixture_date())?;
    let bond = ConvertibleBond::zero_coupon(
        vars.terms(american(&vars)?, vars.schedule(Frequency::Once)?),
    )?;
    let base = bond.arguments(vars.today)?;
    let settlement = base.settlement_date;
    let steps = 4;
    let maturity = vars
        .day_counter
        .year_fraction(settlement, vars.maturity_date);
    let grid = rustingale_time::TimeGrid::new(maturity, steps)?;
    // a date whose time snaps to the middle of the grid
    let half = settlement + i32::try_from((maturity / 2.0 * 360.0).round() as i64).unwrap();
    assert_eq!(
        grid.closest_time(vars.day_counter.year_fraction(settlement, half)),
        grid[2]
    );
    let (credit_spread, r) = (0.02, 0.05);
    let risk_free = &vars.risk_free;
    let redemption = vars.redemption;
    let call = |price, trigger| Callability::soft(BondPrice::dirty(price), half, trigger);
    let scenarios = [
        // the trigger (redemption / ratio * 0.5 = 50) is the stock at the
        // middle node
        Scenario {
            ratio: 1.0,
            callability: call(60.0, 0.5),
            dividend: None,
            american: false,
        },
        // triggered above 60, the dividend included
        Scenario {
            ratio: 1.0,
            callability: call(60.0, 0.6),
            dividend: Some(20.0),
            american: false,
        },
        Scenario {
            ratio: 1.0,
            callability: Callability::new(BondPrice::dirty(80.0), CallabilityType::Call, half),
            dividend: None,
            american: false,
        },
        Scenario {
            ratio: 2.0,
            callability: Callability::new(BondPrice::dirty(103.0), CallabilityType::Call, half),
            dividend: Some(20.0),
            american: true,
        },
        Scenario {
            ratio: 2.0,
            callability: Callability::new(BondPrice::dirty(120.0), CallabilityType::Put, half),
            dividend: None,
            american: true,
        },
    ];

    for Scenario {
        ratio,
        callability,
        dividend,
        american: is_american,
    } in scenarios
    {
        let arguments = ConvertibleBondArguments {
            callabilities: vec![callability],
            conversion_ratio: ratio,
            exercise: if is_american {
                american(&vars)?
            } else {
                Exercise::european(vars.maturity_date)
            },
            ..base.clone()
        };
        let dividends: Vec<Arc<dyn Dividend>> = dividend
            .map(|d| Arc::new(FixedDividend::new(d, half)) as Arc<dyn Dividend>)
            .into_iter()
            .collect();
        let asset = DiscretizedConvertible::new(
            arguments,
            Arc::clone(&vars.process),
            &dividends,
            Arc::new(SimpleQuote::new(credit_spread)) as Arc<dyn Quote>,
            Some(&grid),
            vars.today,
        )?;
        let tree = CoxRossRubinstein::new(
            vars.process.as_ref() as &dyn StochasticProcess1D,
            maturity,
            steps,
            50.0,
        )?;
        let (pd, pu) = (tree.probability(0, 0, 0), tree.probability(0, 0, 1));
        let dt = maturity / 4.0;

        // by hand
        let stock = |i: usize, j: usize| -> Result<Real> {
            let mut s = tree.underlying(i, j);
            if let Some(d) = dividend {
                if i <= 2 {
                    s += d * risk_free.discount_time(grid[2], false)?
                        / risk_free.discount_time(grid[i], false)?;
                }
            }
            Ok(s)
        };
        let adjust = |i: usize, v: &mut [Real], p: &mut [Real]| -> Result<()> {
            let convertible = is_american || i == 4;
            for j in 0..=i {
                let s = stock(i, j)?;
                if i == 2 {
                    let price = callability.price().amount;
                    match (callability.callability_type(), callability.trigger()) {
                        (CallabilityType::Call, Some(trigger)) => {
                            if s >= redemption / ratio * trigger {
                                v[j] = v[j].min(price.max(ratio * s));
                            }
                        }
                        (CallabilityType::Call, None) if convertible => {
                            v[j] = v[j].min(price.max(ratio * s));
                        }
                        (CallabilityType::Call, None) => v[j] = v[j].min(price),
                        (CallabilityType::Put, _) => v[j] = v[j].max(price),
                    }
                }
                if convertible && v[j] <= ratio * s {
                    v[j] = ratio * s;
                    p[j] = 1.0;
                }
            }
            Ok(())
        };
        let mut v = vec![redemption; 5];
        let mut p = vec![0.0; 5];
        adjust(4, &mut v, &mut p)?;
        let mut rate: Vec<Real> = p
            .iter()
            .map(|p| p * r + (1.0 - p) * (r + credit_spread))
            .collect();
        let mut columns = vec![Vec::new(); 5];
        let mut before_adjustment = Vec::new();
        for i in (0..4).rev() {
            let mut nv = vec![0.0; i + 1];
            let mut np = vec![0.0; i + 1];
            let mut nr = vec![0.0; i + 1];
            for j in 0..=i {
                np[j] = pd * p[j] + pu * p[j + 1];
                nr[j] = np[j] * r + (1.0 - np[j]) * (r + credit_spread);
                nv[j] = pd * v[j] / (1.0 + rate[j] * dt) + pu * v[j + 1] / (1.0 + rate[j + 1] * dt);
            }
            if i == 2 {
                before_adjustment = nv.clone();
            }
            adjust(i, &mut nv, &mut np)?;
            columns[i] = nv.clone();
            (v, p, rate) = (nv, np, nr);
        }

        let lattice = TsiveriotisFernandesLattice::new(tree, r, maturity, steps, credit_spread)?;
        let close_to = |a: &rustingale_math::Array, b: &[Real], what: &str| {
            assert_eq!(a.len(), b.len());
            for (x, y) in a.iter().zip(b) {
                assert!((x - y).abs() < 1e-12, "{what} {callability:?}: {x} vs {y}");
            }
        };
        for i in 0..4 {
            let mut rolled = asset.clone();
            lattice.initialize(&mut rolled, maturity)?;
            lattice.rollback(&mut rolled, grid[i])?;
            close_to(rolled.values(), &columns[i], &format!("column {i}"));
        }
        let mut full = asset.clone();
        lattice.initialize(&mut full, maturity)?;
        lattice.rollback(&mut full, 0.0)?;
        let value = lattice.present_value(&full)?;
        assert!(
            (value - v[0]).abs() < 1e-12,
            "{callability:?}: {value} vs {}",
            v[0]
        );

        let mut partial = asset;
        lattice.initialize(&mut partial, maturity)?;
        lattice.partial_rollback(&mut partial, grid[2])?;
        close_to(partial.values(), &before_adjustment, "before adjustment");
    }
    Ok(())
}

/// The redemption reaches the bond and the engine; payments follow the
/// schedule's convention; coupons and dividends are those after
/// settlement; adjusting twice at one time does nothing; a dividend paid
/// on the curve's reference date still lowers the stock.
#[test]
fn conventions_and_occurrence() -> Result<()> {
    use rustingale_methods::lattices::CoxRossRubinstein;
    use rustingale_methods::stochastic_process::StochasticProcess1D;

    let vars = CommonVars::new(fixture_date())?;
    let mut terms = vars.terms(american(&vars)?, vars.schedule(Frequency::Once)?);
    terms.redemption = 105.0;
    let zero = ConvertibleBond::zero_coupon(terms)?;
    assert_eq!(zero.bond().cashflows()[0].amount(vars.today)?, 105.0);
    assert_eq!(zero.arguments(vars.today)?.redemption, 105.0);

    // unadjusted payments on an unadjusted schedule
    let schedule = MakeSchedule::new()
        .from(vars.issue_date)
        .to(vars.maturity_date)
        .with_frequency(Frequency::Monthly)?
        .with_calendar(vars.calendar.clone())
        .with_convention(BusinessDayConvention::Unadjusted)
        .backwards()
        .build()?;
    let unadjusted = ConvertibleBond::fixed_coupon(
        vars.terms(american(&vars)?, schedule.clone()),
        &[0.05],
        vars.day_counter.clone(),
        None,
    )?;
    let dates: Vec<Date> = unadjusted
        .bond()
        .cashflows()
        .iter()
        .map(|cf| cf.date())
        .collect();
    assert!(schedule.dates()[1..].iter().all(|d| dates.contains(d)));
    assert!(
        schedule
            .dates()
            .iter()
            .any(|&d| !vars.calendar.is_business_day(d))
    );

    // a seasoned bond: the coupons and dividends before settlement go
    let bond = fixed_convertible(&vars, Exercise::european(vars.maturity_date), Vec::new())?;
    let mut arguments = bond.arguments(vars.today)?;
    let first_coupon = arguments.cashflows[0].date();
    arguments.settlement_date = first_coupon;
    let on_settlement: Vec<Arc<dyn Dividend>> = vec![
        Arc::new(FixedDividend::new(1.0, first_coupon)),
        Arc::new(FixedDividend::new(1.0, first_coupon + 1)),
    ];
    let credit = || Arc::new(SimpleQuote::new(0.005)) as Arc<dyn Quote>;
    let seasoned = DiscretizedConvertible::new(
        arguments.clone(),
        Arc::clone(&vars.process),
        &on_settlement,
        credit(),
        None,
        vars.today,
    )?;
    // the conversion date and the nine coupons left; the dividend on the
    // settlement date has occurred (C++'s `hasOccurred(settlement, false)`)
    assert_eq!(seasoned.mandatory_times().len(), 10);
    assert_eq!(seasoned.dividend_values().len(), 1);

    // adjusting again at maturity adds no second coupon
    let steps = 10;
    let maturity = vars
        .day_counter
        .year_fraction(first_coupon, vars.maturity_date);
    let grid = rustingale_time::TimeGrid::new(maturity, steps)?;
    let mut asset = DiscretizedConvertible::new(
        arguments,
        Arc::clone(&vars.process),
        &[],
        credit(),
        Some(&grid),
        vars.today,
    )?;
    let tree = CoxRossRubinstein::new(
        vars.process.as_ref() as &dyn StochasticProcess1D,
        maturity,
        steps,
        50.0,
    )?;
    let lattice = TsiveriotisFernandesLattice::new(tree, 0.05, maturity, steps, 0.005)?;
    lattice.initialize(&mut asset, maturity)?;
    let at_maturity = asset.values().clone();
    assert!(at_maturity.iter().all(|&v| v >= 105.0 - 1e-9));
    lattice.rollback(&mut asset, maturity)?;
    assert_eq!(asset.values(), &at_maturity);

    // a conversion window opening later is worth less
    let engine = vars.engine(401, 0.005)?;
    let late = Exercise::american(
        vars.today + Period::new(5, TimeUnit::Years),
        vars.maturity_date,
        false,
    )?;
    let late = value(&engine, &fixed_convertible(&vars, late, Vec::new())?)?;
    let full = value(
        &engine,
        &fixed_convertible(&vars, american(&vars)?, Vec::new())?,
    )?;
    assert!(late < full - 1e-4, "{late} vs {full}");

    // today's dividend lowers the stock, though the tree no longer sees it
    let today: Vec<Arc<dyn Dividend>> = vec![Arc::new(FixedDividend::new(5.0, vars.today))];
    let bond = fixed_convertible(&vars, american(&vars)?, Vec::new())?;
    let with_today = value(&vars.engine(401, 0.005)?.with_dividends(today), &bond)?;
    assert!(with_today < value(&engine, &bond)? - 0.1);
    Ok(())
}
