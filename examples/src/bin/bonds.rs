//! Prices a zero-coupon, a fixed-rate and a floating-rate bond on a curve
//! bootstrapped on bond prices (QuantLib's `Bonds` example).

use std::sync::Arc;

use rustingale::engines::{
    DepositRateHelper, DiscountingBondEngine, SwapRateHelper, SwapRateHelperTerms,
    fixed_rate_bond_helper,
};
use rustingale::instruments::{
    Bond, BondFunctions, BondPrice, BondPriceType, BondResults, FixedRateBond, FixedRateBondTerms,
    FloatingRateBond, FloatingRateBondTerms, PricingEngine, YieldSolverOptions, ZeroCouponBond,
};
use rustingale::termstructures::yields::YieldBootstrapTrait;
use rustingale::time::calendars::Target;
use rustingale::time::daycounters::{
    Actual360, Actual365Fixed, ActualActual, ActualActualConvention, Thirty360, Thirty360Convention,
};
use rustingale::{
    BlackIborCouponPricer, BootstrapHelper, BusinessDayConvention, Calendar, Compounding,
    ConstantOptionletVolatility, Date, DateGenerationRule, DayCounter, Euribor6M, Frequency, Index,
    InterestRate, LogLinear, Month, Period, PiecewiseYieldCurve, Quote, Rate, Real, Result,
    Schedule, SimpleQuote, TimeUnit, VolatilityType, YieldTermStructure, set_coupon_pricer,
};
use rustingale_examples::Percent;

use BusinessDayConvention::{Following, ModifiedFollowing, Unadjusted};

type RateHelpers = Vec<Arc<dyn BootstrapHelper<dyn YieldTermStructure>>>;

const SETTLEMENT_DAYS: u32 = 3;

fn quote(value: Real) -> Arc<dyn Quote> {
    Arc::new(SimpleQuote::new(value))
}

fn semiannual(start: Date, end: Date, end_of_month: bool) -> Result<Schedule> {
    unadjusted(start, end, Frequency::Semiannual, end_of_month)
}

fn unadjusted(
    start: Date,
    end: Date,
    frequency: Frequency,
    end_of_month: bool,
) -> Result<Schedule> {
    Schedule::new(
        start,
        end,
        Period::from_frequency(frequency)?,
        Calendar::new(Target::new()),
        Unadjusted,
        Unadjusted,
        DateGenerationRule::Backward,
        end_of_month,
        None,
        None,
    )
}

/// The curve that reprices a set of bonds.
///
/// Note that bootstrapping might not be the optimal choice for bond curves,
/// since it requires to select a set of bonds with maturities that are not
/// too close. For alternatives, see the `fitted_bond_curve` example.
fn bond_curve(today: Date) -> Result<Arc<dyn YieldTermStructure>> {
    // issue date, maturity, coupon rate and market quote
    let bonds = [
        (
            Date::new(15, Month::March, 2005)?,
            Date::new(31, Month::August, 2010)?,
            0.02375,
            100.390_625,
        ),
        (
            Date::new(15, Month::June, 2005)?,
            Date::new(31, Month::August, 2011)?,
            0.04625,
            106.218_75,
        ),
        (
            Date::new(30, Month::June, 2006)?,
            Date::new(31, Month::August, 2013)?,
            0.03125,
            100.593_75,
        ),
        (
            Date::new(15, Month::November, 2002)?,
            Date::new(15, Month::August, 2018)?,
            0.04000,
            101.6875,
        ),
        (
            Date::new(15, Month::May, 1987)?,
            Date::new(15, Month::May, 2038)?,
            0.04500,
            102.140_625,
        ),
    ];
    let mut helpers = RateHelpers::new();
    for (issue_date, maturity, coupon, market_quote) in bonds {
        let terms = FixedRateBondTerms {
            payment_convention: Unadjusted,
            issue_date: Some(issue_date),
            ..FixedRateBondTerms::new(
                SETTLEMENT_DAYS,
                100.0,
                semiannual(issue_date, maturity, false)?,
                vec![coupon],
                DayCounter::new(ActualActual::new(ActualActualConvention::Bond)),
            )
        };
        // For bonds that don't have a specialized helper, such as
        // floating-rate bonds, there is `bond_helper`.
        helpers.push(Arc::new(fixed_rate_bond_helper(
            quote(market_quote),
            terms,
            BondPriceType::Clean,
            today,
        )?));
    }

    // The term structure uses its day counter internally to convert between
    // dates and times; it's not required to equal the day counter of the
    // bonds. In fact, a regular day counter is probably more appropriate.
    //
    // The reference date of the term structure can be the settlement date
    // of the bonds (since, during pricing, it won't be required to discount
    // behind that date) but it can also be today's date. This allows one to
    // calculate both the price of the bond (based on the settlement date)
    // and the NPV, that is, the value as of today's date of holding the bond
    // and receiving its payments.
    Ok(Arc::new(PiecewiseYieldCurve::new(
        today,
        helpers,
        DayCounter::new(Actual365Fixed::new()),
        LogLinear,
        YieldBootstrapTrait::Discount,
    )?))
}

/// The curve for forecasting 6-month Euribor.
fn euribor_curve(today: Date) -> Result<Arc<dyn YieldTermStructure>> {
    let calendar = Calendar::new(Target::new());
    let fixing_days = 2;
    let mut helpers: RateHelpers = vec![Arc::new(DepositRateHelper::new(
        quote(0.03385),
        Period::new(6, TimeUnit::Months),
        fixing_days,
        calendar.clone(),
        ModifiedFollowing,
        true,
        DayCounter::new(Actual360::new()),
        today,
    )?)];
    let euribor = Arc::new(Euribor6M::new().into_ibor());
    for (years, rate) in [
        (2, 0.0295),
        (3, 0.0323),
        (5, 0.0359),
        (10, 0.0412),
        (15, 0.0433),
    ] {
        helpers.push(Arc::new(SwapRateHelper::new(
            quote(rate),
            Arc::clone(&euribor),
            SwapRateHelperTerms::tenor(
                Period::new(years, TimeUnit::Years),
                calendar.clone(),
                Frequency::Annual,
                Unadjusted,
                DayCounter::new(Thirty360::new(Thirty360Convention::European)),
            ),
            today,
        )?));
    }

    // The start of the curve can be today's date or spot, depending on your
    // preferences. Here we're picking spot (mostly because we picked today's
    // date for the bond curve).
    let spot = calendar.advance(today, 2, TimeUnit::Days, Following, false)?;
    Ok(Arc::new(PiecewiseYieldCurve::new(
        spot,
        helpers,
        DayCounter::new(Actual365Fixed::new()),
        LogLinear,
        YieldBootstrapTrait::Discount,
    )?))
}

/// A 4.5% bond.
fn fixed_rate_bond() -> Result<FixedRateBond> {
    let issue_date = Date::new(15, Month::May, 2007)?;
    FixedRateBond::new(FixedRateBondTerms {
        payment_convention: ModifiedFollowing,
        issue_date: Some(issue_date),
        ..FixedRateBondTerms::new(
            SETTLEMENT_DAYS,
            100.0,
            unadjusted(
                issue_date,
                Date::new(15, Month::May, 2017)?,
                Frequency::Annual,
                false,
            )?,
            vec![0.045],
            DayCounter::new(ActualActual::new(ActualActualConvention::Bond)),
        )
    })
}

/// A bond paying 6-month Euribor + 0.1%.
fn floating_rate_bond(today: Date) -> Result<FloatingRateBond> {
    let euribor = Euribor6M::with_forwarding(Some(euribor_curve(today)?)).into_ibor();
    euribor.add_fixing(Date::new(18, Month::October, 2007)?, 0.026, false)?;
    euribor.add_fixing(Date::new(17, Month::April, 2008)?, 0.028, false)?;

    let issue_date = Date::new(21, Month::October, 2005)?;
    let bond = FloatingRateBond::new(FloatingRateBondTerms {
        payment_convention: ModifiedFollowing,
        fixing_days: Some(2),
        spreads: vec![0.001],
        issue_date: Some(issue_date),
        ..FloatingRateBondTerms::new(
            SETTLEMENT_DAYS,
            100.0,
            semiannual(issue_date, Date::new(21, Month::October, 2010)?, true)?,
            Arc::new(euribor),
            DayCounter::new(Actual360::new()),
        )
    })?;
    let volatility = ConstantOptionletVolatility::from_settlement_days(
        today,
        SETTLEMENT_DAYS,
        Calendar::new(Target::new()),
        ModifiedFollowing,
        0.0,
        DayCounter::new(Actual365Fixed::new()),
        VolatilityType::ShiftedLognormal,
        0.0,
    )?;
    let pricer = BlackIborCouponPricer::new(Some(Arc::new(volatility))).into_arc();
    set_coupon_pricer(bond.bond().cashflows(), pricer)?;
    Ok(bond)
}

fn main() -> Result<()> {
    let calendar = Calendar::new(Target::new());
    let settlement_date = Date::new(18, Month::September, 2008)?;
    let today = calendar.advance(settlement_date, -3, TimeUnit::Days, Following, false)?;
    println!("\nToday: {}, {today}", today.weekday());
    println!(
        "Settlement date: {}, {settlement_date}\n",
        settlement_date.weekday()
    );

    let zero_coupon = ZeroCouponBond::new(
        SETTLEMENT_DAYS,
        calendar,
        100.0,
        Date::new(15, Month::August, 2013)?,
        Following,
        116.92,
        Some(Date::new(15, Month::August, 2003)?),
    )?;
    let fixed = fixed_rate_bond()?;
    let floating = floating_rate_bond(today)?;

    let engine = DiscountingBondEngine::new(bond_curve(today)?, today);
    let priced = [zero_coupon.bond(), fixed.bond(), floating.bond()]
        .into_iter()
        .map(|bond| Ok((bond, engine.calculate(bond)?)))
        .collect::<Result<Vec<(&Bond, BondResults)>>>()?;

    let rule = "-".repeat(48);
    println!("{:>18}{:>10}{:>10}{:>10}", "", "ZC", "Fixed", "Floating");
    println!("{rule}");

    let price_row = |label: &str, price: &dyn Fn(&Bond, &BondResults) -> Result<Real>| {
        print!("{label:>18}");
        for (bond, results) in &priced {
            print!("{:>10.2}", price(bond, results)?);
        }
        println!();
        Ok::<_, rustingale::QlError>(())
    };
    price_row("Net present value", &|_, results| Ok(results.value))?;
    price_row("Clean price", &|bond, results| {
        bond.clean_price(results, today)
    })?;
    price_row("Dirty price", &|bond, results| {
        bond.dirty_price(results, today)
    })?;
    price_row("Accrued coupon", &|bond, _| {
        bond.accrued_amount(None, today)
    })?;

    let coupon_row = |label: &str, rate: &dyn Fn(&Bond) -> Result<Rate>| {
        print!("{label:>18}{:>10}", "N/A"); // the zero-coupon bond
        for (bond, _) in &priced[1..] {
            print!("{:>8.2}", Percent(rate(bond)?));
        }
        println!();
        Ok::<_, rustingale::QlError>(())
    };
    coupon_row("Previous coupon", &|bond| {
        BondFunctions::previous_coupon_rate(bond, None, today)
    })?;
    coupon_row("Next coupon", &|bond| {
        BondFunctions::next_coupon_rate(bond, None, today)
    })?;

    let day_counter = DayCounter::new(Actual360::new());
    let (compounding, frequency) = (Compounding::Compounded, Frequency::Annual);
    let yield_of = |bond: &Bond, results: &BondResults| {
        bond.yield_rate(
            results,
            &day_counter,
            compounding,
            frequency,
            BondPriceType::Clean,
            today,
        )
    };
    print!("{:>18}", "Yield");
    for (bond, results) in &priced {
        print!("{:>8.2}", Percent(yield_of(bond, results)?));
    }
    println!("\n");

    println!("Sample indirect computations (for the floating rate bond): ");
    println!("{rule}");
    let (bond, results) = &priced[2];
    let bond_yield = InterestRate::new(
        yield_of(bond, results)?,
        day_counter.clone(),
        compounding,
        frequency,
    )?;
    println!(
        "Yield to Clean Price: {:.2}",
        bond.clean_price_from_yield(&bond_yield, settlement_date, today)?
    );
    println!(
        "Clean Price to Yield: {:.2}\n",
        Percent(bond.yield_from_price(
            BondPrice::clean(bond.clean_price(results, today)?),
            &day_counter,
            compounding,
            frequency,
            settlement_date,
            today,
            YieldSolverOptions::default(),
        )?)
    );
    Ok(())
}
