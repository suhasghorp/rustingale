//! Bootstraps default probabilities on quoted credit default swaps and
//! prices swaps on them, also under the ISDA standard model (QuantLib's
//! `CDS` example).
//!
//! The argument picks one of the three parts; all run without one.

use std::sync::Arc;

use rustingale::engines::{
    AccrualBias, CdsHelperTerms, DepositRateHelper, ForwardsInCouponPeriod, IsdaCdsEngine,
    MidPointCdsEngine, NumericalFix, SpreadCdsHelper, SwapRateHelper, SwapRateHelperTerms,
};
use rustingale::instruments::{CdsPricingModel, CreditDefaultSwap, PricingEngine, ProtectionSide};
use rustingale::math::interpolations::BackwardFlat;
use rustingale::termstructures::yields::YieldBootstrapTrait;
use rustingale::termstructures::{CreditBootstrapSolver, CreditBootstrapTrait};
use rustingale::time::calendars::{Target, WeekendsOnly};
use rustingale::time::daycounters::{Actual360, Actual365Fixed, Thirty360, Thirty360Convention};
use rustingale::{
    BootstrapHelper, BusinessDayConvention, Calendar, Compounding, Coupon, Date,
    DateGenerationRule, DayCounter, DefaultProbabilityTermStructure, EURCurrency, Euribor6M,
    Extrapolator, FlatForward, FlatHazardRate, Frequency, IborIndex, LogLinear, MakeSchedule,
    Month, Period, PiecewiseDefaultCurve, PiecewiseYieldCurve, QlError, Rate, Result, Schedule,
    SimpleQuote, TermStructure, TimeUnit, YieldTermStructure,
};
use rustingale_examples::{General, Percent};

use BusinessDayConvention::{Following, ModifiedFollowing, Unadjusted};
use TimeUnit::{Days, Months, Years};

type RateHelpers = Vec<Arc<dyn BootstrapHelper<dyn YieldTermStructure>>>;
type DefaultHelpers = Vec<Arc<dyn BootstrapHelper<dyn DefaultProbabilityTermStructure>>>;

fn actual_365() -> DayCounter {
    DayCounter::new(Actual365Fixed::new())
}

fn actual_360() -> DayCounter {
    DayCounter::new(Actual360::new())
}

/// Actual/360 counting the last day too.
fn actual_360_with_last_day() -> DayCounter {
    DayCounter::new(Actual360::with_include_last_day(true))
}

fn weekends_only() -> Calendar {
    Calendar::new(WeekendsOnly::new())
}

/// Calibrates hazard rates to flat spreads and reprices the swaps.
///
/// In Lehmans Brothers "guide to exotic credit derivatives" p. 32 there's a
/// simple case, zero flat curve with a flat CDS curve with constant market
/// spreads of 150 bp and RR = 50% corresponds to a flat 3% hazard rate. The
/// implied 1-year survival probability is 97.04% and the 2-years is 94.18%.
fn example_1() -> Result<()> {
    println!();
    let calendar = Calendar::new(Target::new());
    // must be a business day
    let today = calendar.adjust(Date::new(15, Month::May, 2007)?, Following);

    // dummy curve
    let discount_curve: Arc<dyn YieldTermStructure> =
        Arc::new(FlatForward::continuous(today, 0.01, actual_365())?);

    // market
    let settlement_days = 1;
    let recovery_rate = 0.5;
    let quoted_spread = 0.0150;
    let tenors = [(3, Months), (6, Months), (1, Years), (2, Years)]
        .map(|(length, unit)| Period::new(length, unit));

    let helpers = tenors
        .iter()
        .map(|&tenor| {
            let terms = CdsHelperTerms::new(
                tenor,
                settlement_days,
                calendar.clone(),
                Frequency::Quarterly,
                Following,
                DateGenerationRule::TwentiethIMM,
                actual_365(),
                recovery_rate,
                Arc::clone(&discount_curve),
            );
            let quote = Arc::new(SimpleQuote::new(quoted_spread));
            Ok(Arc::new(SpreadCdsHelper::new(quote, terms, today)?) as _)
        })
        .collect::<Result<DefaultHelpers>>()?;

    // Bootstrap hazard rates
    let hazard_rates = PiecewiseDefaultCurve::new(
        today,
        helpers,
        actual_365(),
        BackwardFlat,
        CreditBootstrapTrait::HazardRate,
    )?;
    println!("Calibrated hazard rate values: ");
    for (date, rate) in hazard_rates.nodes() {
        println!("hazard rate on {date} is {}", General(rate));
    }

    println!("\nSome survival probability values: ");
    for (years, expected) in [(1, 0.9704), (2, 0.9418)] {
        let date = today + Period::new(years, Years);
        println!(
            "{years}Y survival probability: {}",
            Percent(hazard_rates.survival_probability(date, false)?)
        );
        println!("               expected: {}", Percent(expected));
    }

    // reprice instruments
    let engine =
        MidPointCdsEngine::new(Arc::new(hazard_rates), recovery_rate, discount_curve, today);
    let settlement_date = calendar.advance(today, settlement_days, Days, Following, false)?;
    println!("\n\nRepricing of quoted CDSs employed for calibration: ");
    for tenor in tenors {
        let schedule = MakeSchedule::new()
            .from(settlement_date)
            .to(calendar.adjust(settlement_date + tenor, Following))
            .with_frequency(Frequency::Quarterly)?
            .with_calendar(calendar.clone())
            .with_termination_date_convention(Unadjusted)
            .with_rule(DateGenerationRule::TwentiethIMM)
            .build()?;
        let cds = CreditDefaultSwap::builder(
            ProtectionSide::Seller,
            1_000_000.0,
            quoted_spread,
            schedule,
            Following,
            actual_365(),
        )
        .build()?;
        let results = engine.calculate(&cds)?;
        println!("{tenor} fair spread: {}", Percent(results.fair_spread()?));
        println!("   NPV:         {}", General(results.value));
        println!("   default leg: {}", General(results.default_leg_npv));
        println!("   coupon leg:  {}\n", General(results.coupon_leg_npv));
    }
    println!("\n");
    Ok(())
}

/// The ISDA-compliant yield curve on `deposits` (months and rate) and
/// `swaps` (years and rate) against 6-month `index` fixings.
fn isda_rate_curve(
    today: Date,
    calendar: &Calendar,
    deposits: &[(i32, Rate)],
    swaps: &[(i32, Rate)],
    index: &Arc<IborIndex>,
) -> Result<(RateHelpers, Arc<dyn YieldTermStructure>)> {
    let quote = |rate| Arc::new(SimpleQuote::new(rate));
    let mut helpers = RateHelpers::new();
    for &(months, rate) in deposits {
        helpers.push(Arc::new(DepositRateHelper::new(
            quote(rate),
            Period::new(months, Months),
            2,
            calendar.clone(),
            ModifiedFollowing,
            false,
            actual_360(),
            today,
        )?));
    }
    for &(years, rate) in swaps {
        helpers.push(Arc::new(SwapRateHelper::new(
            quote(rate),
            Arc::clone(index),
            SwapRateHelperTerms::tenor(
                Period::new(years, Years),
                calendar.clone(),
                Frequency::Annual,
                ModifiedFollowing,
                DayCounter::new(Thirty360::new(Thirty360Convention::BondBasis)),
            ),
            today,
        )?));
    }
    let mut curve = PiecewiseYieldCurve::new(
        weekends_only().adjust(today, Following),
        helpers.clone(),
        actual_365(),
        LogLinear,
        YieldBootstrapTrait::Discount,
    )?;
    curve.enable_extrapolation();
    Ok((helpers, Arc::new(curve)))
}

/// The credit curve on quoted spreads, priced by the ISDA engine.
fn isda_credit_curve(
    today: Date,
    spreads: &[(Period, Rate)],
    rate_curve: &Arc<dyn YieldTermStructure>,
) -> Result<(DefaultHelpers, PiecewiseDefaultCurve)> {
    let helpers = spreads
        .iter()
        .map(|&(tenor, spread)| {
            let terms = CdsHelperTerms {
                last_period_day_counter: Some(actual_360_with_last_day()),
                model: CdsPricingModel::Isda,
                ..CdsHelperTerms::new(
                    tenor,
                    1,
                    weekends_only(),
                    Frequency::Quarterly,
                    Following,
                    DateGenerationRule::CDS,
                    actual_360(),
                    0.4,
                    Arc::clone(rate_curve),
                )
            };
            let quote = Arc::new(SimpleQuote::new(spread));
            Ok(Arc::new(SpreadCdsHelper::new(quote, terms, today)?) as _)
        })
        .collect::<Result<DefaultHelpers>>()?;
    let curve = PiecewiseDefaultCurve::from_settlement_days(
        today,
        0,
        weekends_only(),
        helpers.clone(),
        actual_365(),
        Vec::new(),
        Vec::new(),
        LogLinear,
        CreditBootstrapTrait::SurvivalProbability,
        CreditBootstrapSolver::default(),
    )?;
    Ok((helpers, curve))
}

fn zero_rate(curve: &dyn YieldTermStructure, date: Date) -> Result<Rate> {
    Ok(curve
        .zero_rate(
            date,
            &actual_365(),
            Compounding::Continuous,
            Frequency::Annual,
            false,
        )?
        .rate())
}

/// Prices a reference trade under the ISDA standard model.
fn example_2() -> Result<()> {
    let target = Calendar::new(Target::new());
    let today = Date::new(25, Month::September, 2014)?;
    let schedule = MakeSchedule::new()
        .from(today)
        .to(target.adjust(today + Period::new(2, Years), Following))
        .with_frequency(Frequency::Quarterly)?
        .with_calendar(weekends_only())
        .with_convention(ModifiedFollowing)
        .with_termination_date_convention(ModifiedFollowing)
        .with_rule(DateGenerationRule::CDS)
        .build()?;
    for date in schedule.dates() {
        println!("{date}");
    }

    // Intentionally we do not provide a fixing for the euribor index used
    // for bootstrapping in order to be compliant with the ISDA
    // specification.
    let today = Date::new(21, Month::October, 2014)?;
    let deposits = [
        (1, 0.000060),
        (2, 0.000450),
        (3, 0.000810),
        (6, 0.001840),
        (9, 0.002560),
        (12, 0.003370),
    ];
    let swaps = [
        (2, 0.002230),
        (3, 0.002760),
        (4, 0.003530),
        (5, 0.004520),
        (6, 0.005720),
        (7, 0.007050),
        (8, 0.008420),
        (9, 0.009720),
        (10, 0.010900),
        (12, 0.012870),
        (15, 0.014970),
        (20, 0.017000),
        (30, 0.018210),
    ];
    let euribor = Arc::new(Euribor6M::new().into_ibor());
    let (rate_helpers, rate_curve) = isda_rate_curve(today, &target, &deposits, &swaps, &euribor)?;

    println!("ISDA rate curve: ");
    for helper in &rate_helpers {
        let date = helper.latest_date();
        println!(
            "{date}\t{}\t{}",
            General(zero_rate(&*rate_curve, date)?),
            General(rate_curve.discount(date, false)?)
        );
    }

    // reference credit curve (flat)
    let flat_hazard_rate = FlatHazardRate::from_settlement_days(
        today,
        0,
        weekends_only(),
        0.016739207493630,
        actual_365(),
    )?;

    // reference CDS
    let schedule = Schedule::new(
        Date::new(22, Month::September, 2014)?,
        Date::new(20, Month::December, 2019)?,
        Period::new(3, Months),
        weekends_only(),
        Following,
        Unadjusted,
        DateGenerationRule::CDS,
        false,
        None,
        None,
    )?;
    let trade = CreditDefaultSwap::builder(
        ProtectionSide::Buyer,
        100_000_000.0,
        0.01,
        schedule,
        Following,
        actual_360(),
    )
    .with_protection_start(Date::new(22, Month::October, 2014)?)
    .with_last_period_day_counter(actual_360_with_last_day())
    .build()?;

    let coupon = &trade.coupons()[0];
    println!(
        "first period = {} to {} accrued amount = {}",
        coupon.accrual_start_date(),
        coupon.accrual_end_date(),
        General(coupon.accrued_amount(Date::new(24, Month::October, 2014)?, today)?)
    );

    // price with isda engine
    let engine = IsdaCdsEngine::new(
        Arc::new(flat_hazard_rate),
        0.4,
        Arc::clone(&rate_curve),
        today,
    )
    .with_include_settlement_date_flows(false)
    .with_numerical_fix(NumericalFix::Taylor)
    .with_accrual_bias(AccrualBias::NoBias)
    .with_forwards_in_coupon_period(ForwardsInCouponPeriod::Piecewise);
    println!(
        "reference trade NPV = {}",
        General(engine.calculate(&trade)?.value)
    );

    // build credit curve with one cds
    let (helpers, credit_curve) = isda_credit_curve(
        today,
        &[(Period::new(54, Months), 0.00672658551)],
        &rate_curve,
    )?;
    println!("ISDA credit curve: ");
    for helper in &helpers {
        let date = helper.latest_date();
        let probability = credit_curve.default_probability(date, false)?;
        let time = credit_curve.time_from_reference(date);
        println!(
            "{date};{};{};{}",
            General(probability),
            General(1.0 - probability),
            General(-(1.0 - probability).ln() / time)
        );
    }
    Ok(())
}

/// The example from Apdx E in pricing and risk management of CDS,
/// OpenGamma.
fn example_3() -> Result<()> {
    let trade_date = Date::new(13, Month::June, 2011)?;
    let deposits = [
        (1, 0.00445),
        (2, 0.00949),
        (3, 0.01234),
        (6, 0.01776),
        (9, 0.01935),
        (12, 0.02084),
    ];
    let swaps = [
        (2, 0.01652),
        (3, 0.02018),
        (4, 0.02303),
        (5, 0.02525),
        (6, 0.02696),
        (7, 0.02825),
        (8, 0.02931),
        (9, 0.03017),
        (10, 0.03092),
        (11, 0.03160),
        (12, 0.03231),
        (15, 0.03367),
        (20, 0.03419),
        (25, 0.03411),
        (30, 0.03412),
    ];
    // this index is probably not important since the coupons are at par -
    // define it "isda compliant" anyway
    let index = Arc::new(IborIndex::new(
        "IsdaIbor",
        Period::new(6, Months),
        2,
        EURCurrency::new(),
        weekends_only(),
        ModifiedFollowing,
        false,
        actual_360(),
    ));
    let (rate_helpers, rate_curve) =
        isda_rate_curve(trade_date, &weekends_only(), &deposits, &swaps, &index)?;

    let spreads = [
        (Period::new(6, Months), 0.007927),
        (Period::new(1, Years), 0.007927),
        (Period::new(3, Years), 0.012239),
        (Period::new(5, Years), 0.016979),
        (Period::new(7, Years), 0.019271),
        (Period::new(10, Years), 0.020860),
    ];
    let (cds_helpers, credit_curve) = isda_credit_curve(trade_date, &spreads, &rate_curve)?;

    // check the curves
    println!("ISDA yield curve:");
    println!("date;time;zeroyield");
    for helper in &rate_helpers {
        let date = helper.latest_date();
        println!(
            "{date};{};{}",
            General(rate_curve.time_from_reference(date)),
            General(zero_rate(&*rate_curve, date)?)
        );
    }
    println!("ISDA credit curve:");
    println!("date;time;survivalprob");
    for helper in &cds_helpers {
        let date = helper.latest_date();
        println!(
            "{date};{};{}",
            General(credit_curve.time_from_reference(date)),
            General(credit_curve.survival_probability(date, false)?)
        );
    }
    Ok(())
}

fn main() -> Result<()> {
    let examples = [example_1, example_2, example_3];
    let chosen: Option<usize> = match std::env::args().nth(1) {
        None => None,
        Some(number) => match number.parse() {
            Ok(n) if (1..=examples.len()).contains(&n) => Some(n),
            _ => {
                return Err(QlError::InvalidArgument(format!(
                    "{number} is not an example: 1, 2 or 3"
                )));
            }
        },
    };
    for (number, example) in (1..).zip(examples) {
        if chosen.is_none_or(|n| n == number) {
            println!("***** Running example #{number} *****");
            example()?;
        }
    }
    Ok(())
}
