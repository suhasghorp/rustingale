//! Port of QuantLib `test-suite/forwardrateagreement.cpp`.
//!
//! C++ builds the curve before the quotes have values (it bootstraps
//! lazily); here the quotes get their values first. The evaluation date is
//! the C++ test suite's, 16 September 2015.

use std::sync::Arc;

use rustingale_core::{Position, Quote, Real, SimpleQuote};
use rustingale_engines::{FraHelperOptions, FraRateHelper, FraStart};
use rustingale_indexes::ibor::USDLibor;
use rustingale_indexes::{IborIndex, Index, InterestRateIndex};
use rustingale_instruments::{ForwardRateAgreement, Instrument};
use rustingale_math::interpolations::Cubic;
use rustingale_termstructures::bootstrap::BootstrapHelper;
use rustingale_termstructures::yields::{
    PiecewiseYieldCurve, YieldBootstrapTrait, YieldTermStructure,
};
use rustingale_time::{BusinessDayConvention, Date, Month, Period, TimeUnit};

type Helper = Arc<dyn BootstrapHelper<dyn YieldTermStructure>>;

fn quote(value: Real) -> Arc<dyn Quote> {
    Arc::new(SimpleQuote::new(value))
}

fn months(n: i32) -> Period {
    Period::new(n, TimeUnit::Months)
}

#[test]
fn test_construction_without_a_curve() {
    let today = Date::new(16, Month::September, 2015).unwrap();
    let libor = USDLibor::new(months(3)).unwrap().into_ibor();
    let settlement_date = libor
        .fixing_calendar()
        .advance(
            today,
            libor.fixing_days().try_into().unwrap(),
            TimeUnit::Days,
            BusinessDayConvention::Following,
            false,
        )
        .unwrap();
    // a rough sketch of a curve
    let helpers: Vec<Helper> = [(1, 0.01), (2, 0.02), (3, 0.03)]
        .map(|(years, rate)| -> Helper {
            Arc::new(
                FraRateHelper::new(
                    quote(rate),
                    FraStart::Period(Period::new(years, TimeUnit::Years)),
                    &libor,
                    FraHelperOptions::default(),
                    today,
                )
                .unwrap(),
            )
        })
        .to_vec();
    let curve: Arc<dyn YieldTermStructure> = Arc::new(
        PiecewiseYieldCurve::new(
            today,
            helpers,
            libor.day_counter().clone(),
            Cubic::default(),
            YieldBootstrapTrait::ForwardRate,
        )
        .unwrap(),
    );
    let index: Arc<IborIndex> = Arc::new(libor.clone_with_forwarding(Some(curve)));

    // without a maturity date: the index's
    let fra = ForwardRateAgreement::new(
        Arc::clone(&index),
        settlement_date + months(12),
        Position::Long,
        0.0,
        1.0,
    )
    .unwrap();
    let rate = fra.forward_rate(today).unwrap().rate();
    assert!((rate - 0.01).abs() <= 1.0e-6, "without maturity: {rate}");

    // with an explicit maturity date
    let fra2 = ForwardRateAgreement::with_maturity(
        index,
        settlement_date + months(12),
        settlement_date + months(15),
        Position::Long,
        0.0,
        1.0,
    )
    .unwrap();
    let rate2 = fra2.forward_rate(today).unwrap().rate();
    assert!((rate2 - 0.01).abs() <= 1.0e-6, "with maturity: {rate2}");
}

// ---------------------------------------------------------------------------
// Rust-only checks of the FRA's values and the helper's dates.

use rustingale_termstructures::bootstrap::PillarChoice;
use rustingale_termstructures::yields::FlatForward;
use rustingale_time::DayCounter;
use rustingale_time::calendars::Target;
use rustingale_time::daycounters::{Actual360, Actual365Fixed};
use rustingale_time::{Calendar, Imm};

fn date(d: i32, m: Month, y: i32) -> Date {
    Date::new(d, m, y).unwrap()
}

struct Market {
    today: Date,
    curve: Arc<dyn YieldTermStructure>,
    index: Arc<IborIndex>,
}

/// USD Libor 3M on a flat 5% curve, on 16 September 2015.
fn market() -> Market {
    let today = date(16, Month::September, 2015);
    let curve: Arc<dyn YieldTermStructure> = Arc::new(
        FlatForward::continuous(today, 0.05, DayCounter::new(Actual365Fixed::new())).unwrap(),
    );
    let index = Arc::new(
        USDLibor::with_forwarding(months(3), Some(Arc::clone(&curve)))
            .unwrap()
            .into_ibor(),
    );
    Market {
        today,
        curve,
        index,
    }
}

/// The simple Actual/360 forward over `[d1, d2]` on `curve`.
fn par(curve: &dyn YieldTermStructure, d1: Date, d2: Date) -> Real {
    let t = f64::from(d2 - d1) / 360.0;
    (curve.discount(d1, false).unwrap() / curve.discount(d2, false).unwrap() - 1.0) / t
}

#[test]
fn test_fra_amount_and_npv() {
    let m = market();
    let value_date = date(18, Month::March, 2016);
    let strike = 0.04;
    let fra = ForwardRateAgreement::new(
        Arc::clone(&m.index),
        value_date,
        Position::Long,
        strike,
        1.0e6,
    )
    .unwrap();
    let maturity = m.index.maturity_date(value_date).unwrap();
    assert_eq!(fra.maturity_date(), maturity);
    let f = par(&*m.curve, value_date, maturity);
    let t = f64::from(maturity - value_date) / 360.0;
    let amount = 1.0e6 * (f - strike) * t / (1.0 + f * t);
    let calculated = fra.amount(m.today).unwrap();
    assert!(
        (calculated - amount).abs() < 1.0e-8,
        "{calculated} vs {amount}"
    );
    let npv = amount * m.curve.discount(value_date, false).unwrap();
    assert!((fra.npv(m.today).unwrap() - npv).abs() < 1.0e-8);
    // short: the opposite
    let short = ForwardRateAgreement::new(
        Arc::clone(&m.index),
        value_date,
        Position::Short,
        strike,
        1.0e6,
    )
    .unwrap();
    assert!((short.npv(m.today).unwrap() + npv).abs() < 1.0e-8);
    // discounted on another curve
    let other: Arc<dyn YieldTermStructure> = Arc::new(
        FlatForward::continuous(m.today, 0.02, DayCounter::new(Actual365Fixed::new())).unwrap(),
    );
    let discounted = fra.clone().with_discount_curve(Arc::clone(&other));
    let expected = amount * other.discount(value_date, false).unwrap();
    assert!((discounted.npv(m.today).unwrap() - expected).abs() < 1.0e-8);
    // the strike as a simple Actual/360 rate
    let k = fra.strike_forward_rate().unwrap();
    assert!((k.rate() - strike).abs() < 1.0e-16);
    assert_eq!(k.day_counter(), &DayCounter::new(Actual360::new()));
}

#[test]
fn test_fra_with_maturity_par_rate_and_checks() {
    let m = market();
    let value_date = date(18, Month::March, 2016);
    // Sunday 19 June 2016 rolls to Monday 20th
    let fra = ForwardRateAgreement::with_maturity(
        Arc::clone(&m.index),
        value_date,
        date(19, Month::June, 2016),
        Position::Long,
        0.0,
        1.0,
    )
    .unwrap();
    assert_eq!(fra.maturity_date(), date(20, Month::June, 2016));
    let expected = par(&*m.curve, value_date, date(20, Month::June, 2016));
    let rate = fra.forward_rate(m.today).unwrap().rate();
    assert!((rate - expected).abs() < 1.0e-14, "{rate} vs {expected}");
    // checks
    let err = ForwardRateAgreement::new(Arc::clone(&m.index), value_date, Position::Long, 0.0, 0.0)
        .unwrap_err()
        .to_string();
    assert!(err.contains("notionalAmount must be positive"), "{err}");
    let err = ForwardRateAgreement::with_maturity(
        Arc::clone(&m.index),
        value_date,
        value_date,
        Position::Long,
        0.0,
        1.0,
    )
    .unwrap_err()
    .to_string();
    assert!(
        err.contains("valueDate must be earlier than maturityDate"),
        "{err}"
    );
    // expired on the value date
    assert!(!fra.is_expired(value_date - 1).unwrap());
    assert!(fra.is_expired(value_date).unwrap());
}

#[test]
fn test_fra_reads_a_past_fixing() {
    let m = market();
    // valued after its fixing date: the stored fixing is the forward
    let value_date = date(17, Month::September, 2015);
    let fixing_date = m.index.fixing_date(value_date).unwrap();
    assert!(fixing_date < m.today);
    m.index.add_fixing(fixing_date, 0.0123, false).unwrap();
    let fra = ForwardRateAgreement::new(Arc::clone(&m.index), value_date, Position::Long, 0.0, 1.0)
        .unwrap();
    assert!((fra.forward_rate(m.today).unwrap().rate() - 0.0123).abs() < 1.0e-16);
}

fn helper(start: FraStart, options: FraHelperOptions) -> rustingale_core::Result<FraRateHelper> {
    let m = market();
    FraRateHelper::new(quote(0.0), start, &m.index, options, m.today)
}

#[test]
fn test_fra_helper_quotes() {
    let m = market();
    // indexed: the index fixing over the index's own period
    let indexed = helper(FraStart::Period(months(6)), FraHelperOptions::default()).unwrap();
    let start = indexed.earliest_date();
    let end = m.index.maturity_date(start).unwrap();
    assert_eq!(indexed.latest_relevant_date(), end);
    assert_eq!(indexed.pillar_date(), end);
    let implied = indexed.implied_quote(&*m.curve).unwrap();
    assert!((implied - par(&*m.curve, start, end)).abs() < 1.0e-14);
    // not indexed: the par rate between the given dates
    let (start, end) = (date(1, Month::December, 2015), date(15, Month::March, 2016));
    let options = FraHelperOptions {
        use_indexed_coupon: false,
        ..FraHelperOptions::default()
    };
    let dated = helper(FraStart::Dates { start, end }, options).unwrap();
    assert_eq!(dated.earliest_date(), start);
    assert_eq!(dated.latest_relevant_date(), end);
    let implied = dated.implied_quote(&*m.curve).unwrap();
    assert!((implied - par(&*m.curve, start, end)).abs() < 1.0e-14);
}

#[test]
fn test_fra_helper_dates() {
    let m = market();
    let spot = date(18, Month::September, 2015);
    // a 6x9 from the spot date
    let six_by_nine = helper(FraStart::Period(months(6)), FraHelperOptions::default()).unwrap();
    assert_eq!(six_by_nine.earliest_date(), date(18, Month::March, 2016));
    assert_eq!(six_by_nine.maturity_date(), date(20, Month::June, 2016));
    // the first to the third IMM dates after the spot date
    let imm = helper(
        FraStart::Imm { start: 1, end: 3 },
        FraHelperOptions::default(),
    )
    .unwrap();
    let first = Imm::next_date(spot, true).unwrap();
    let third = Imm::next_date(Imm::next_date(first, true).unwrap(), true).unwrap();
    let calendar = m.index.fixing_calendar();
    assert_eq!(
        imm.earliest_date(),
        calendar.adjust(first, BusinessDayConvention::Following)
    );
    assert_eq!(
        imm.maturity_date(),
        calendar.adjust(third, BusinessDayConvention::Following)
    );
    // the maturity pillar
    let options = FraHelperOptions {
        pillar: PillarChoice::MaturityDate,
        use_indexed_coupon: false,
        ..FraHelperOptions::default()
    };
    let at_maturity = helper(FraStart::Imm { start: 1, end: 3 }, options).unwrap();
    assert_eq!(at_maturity.pillar_date(), at_maturity.maturity_date());
    // a custom pillar outside the dates
    let options = FraHelperOptions {
        pillar: PillarChoice::CustomDate,
        custom_pillar_date: Some(spot),
        ..FraHelperOptions::default()
    };
    let err = helper(FraStart::Period(months(6)), options)
        .unwrap_err()
        .to_string();
    assert!(err.contains("must be later than or equal to"), "{err}");
    let options = FraHelperOptions {
        pillar: PillarChoice::CustomDate,
        custom_pillar_date: Some(date(1, Month::May, 2016)),
        ..FraHelperOptions::default()
    };
    assert_eq!(
        helper(FraStart::Period(months(6)), options)
            .unwrap()
            .pillar_date(),
        date(1, Month::May, 2016)
    );
}

#[test]
fn test_fra_helper_from_months() {
    let today = date(16, Month::September, 2015);
    let make = |start, end| {
        FraRateHelper::from_months(
            quote(0.0),
            start,
            end,
            2,
            Calendar::new(Target::new()),
            BusinessDayConvention::ModifiedFollowing,
            false,
            DayCounter::new(Actual360::new()),
            FraHelperOptions::default(),
            today,
        )
    };
    let h = make(3, 9).unwrap();
    assert_eq!(h.earliest_date(), date(18, Month::December, 2015));
    assert_eq!(h.maturity_date(), date(20, Month::June, 2016));
    let err = make(9, 9).unwrap_err().to_string();
    assert!(err.contains("must be grater than monthsToStart"), "{err}");
}

#[test]
fn test_fra_uses_todays_fixing_and_simple_rates() {
    let m = market();
    // the fixing date of an 18 September value date is today
    let value_date = date(18, Month::September, 2015);
    assert_eq!(m.index.fixing_date(value_date).unwrap(), m.today);
    m.index.add_fixing(m.today, 0.0321, false).unwrap();
    let fra = ForwardRateAgreement::new(Arc::clone(&m.index), value_date, Position::Long, 0.0, 1.0)
        .unwrap();
    let forward = fra.forward_rate(m.today).unwrap();
    assert!((forward.rate() - 0.0321).abs() < 1.0e-16);
    assert_eq!(forward.compounding(), rustingale_core::Compounding::Simple);
}

#[test]
fn test_fra_helper_end_of_month_and_imm_holidays() {
    // USD Libor rolls on month ends: from Wednesday 30 September 2015
    let today = date(28, Month::September, 2015);
    let libor = USDLibor::new(months(3)).unwrap().into_ibor();
    let h = FraRateHelper::new(
        quote(0.0),
        FraStart::Period(months(6)),
        &libor,
        FraHelperOptions::default(),
        today,
    )
    .unwrap();
    assert_eq!(h.earliest_date(), date(31, Month::March, 2016));
    // the first IMM date after 3 May 2024 is Juneteenth, a US holiday
    let us = IborIndex::new(
        "us-test",
        months(3),
        2,
        rustingale_currencies::Currency::default(),
        Calendar::new(rustingale_time::calendars::UnitedStates::new(
            rustingale_time::calendars::UnitedStatesMarket::Settlement,
        )),
        BusinessDayConvention::ModifiedFollowing,
        false,
        DayCounter::new(Actual360::new()),
    );
    let imm = FraRateHelper::new(
        quote(0.0),
        FraStart::Imm { start: 1, end: 2 },
        &us,
        FraHelperOptions::default(),
        date(1, Month::May, 2024),
    )
    .unwrap();
    assert_eq!(imm.earliest_date(), date(20, Month::June, 2024));
}

#[test]
fn test_fra_helper_indexed_on_given_dates() {
    let m = market();
    // indexed on dates that are not the index's: the fixing spans the
    // index's period from the value date of the start's fixing (a
    // Saturday start fixes on Thursday for Monday)
    let (start, end) = (date(5, Month::December, 2015), date(15, Month::April, 2016));
    let indexed = helper(FraStart::Dates { start, end }, FraHelperOptions::default()).unwrap();
    let value = date(7, Month::December, 2015);
    let index_end = m.index.maturity_date(value).unwrap();
    assert_eq!(
        indexed.latest_relevant_date(),
        m.index.maturity_date(start).unwrap()
    );
    let implied = indexed.implied_quote(&*m.curve).unwrap();
    assert!((implied - par(&*m.curve, value, index_end)).abs() < 1.0e-14);
    // the maturity pillar is the given end
    let options = FraHelperOptions {
        pillar: PillarChoice::MaturityDate,
        ..FraHelperOptions::default()
    };
    let at_end = helper(FraStart::Dates { start, end }, options).unwrap();
    assert_eq!(at_end.pillar_date(), end);
    // a custom pillar after the latest relevant date
    let options = FraHelperOptions {
        pillar: PillarChoice::CustomDate,
        custom_pillar_date: Some(date(1, Month::June, 2016)),
        ..FraHelperOptions::default()
    };
    let err = helper(FraStart::Dates { start, end }, options)
        .unwrap_err()
        .to_string();
    assert!(err.contains("must be before or equal to"), "{err}");
}
